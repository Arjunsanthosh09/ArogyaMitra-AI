"""Offline tests against synthetic report data; no real patient records or network."""
from datetime import timedelta
import importlib
import importlib.util
import io
import re
import unittest
from unittest.mock import Mock, patch

from test_prescription_uploads import Fixture, PKG, ROOT, NOW, HAS_FLASK, HAS_PIL, HAS_JINJA, HAS_PDF, png

repo=importlib.import_module(PKG+".models.lab_report")
svc=importlib.import_module(PKG+".services.lab_report_analysis_service")
worker=importlib.import_module(PKG+".services.prescription_ocr_worker")
upload=importlib.import_module(PKG+".services.prescription_upload_service")
ocr=importlib.import_module(PKG+".services.prescription_ocr_service")
parent=importlib.import_module(PKG+".models.family_profile")

HEAD="Test | Result | Unit | Reference range"
ROWS=["Demo analyte A | 5.0 | mg/dL | 6.0 - 10.0",
      "Demo analyte B | 8 | mg/dL | 6 - 10",
      "Demo analyte C | 12 | mg/dL | 6 - 10",
      "Demo analyte D | Negative | - | Negative"]
TEXT="SYNTHETIC DEMONSTRATION\n"+HEAD+"\n"+"\n".join(ROWS)


def page(text=TEXT):
    return worker.result(1,"pdf_text",text)


def init_lab_sql(f):
    f.sql("""CREATE TABLE lab_report_documents(
        document_id TEXT PRIMARY KEY,owner_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
        display_label TEXT NOT NULL,file_kind TEXT NOT NULL,size_bytes INTEGER NOT NULL,page_count INTEGER NOT NULL,
        content_sha256 TEXT NOT NULL,uploaded_at_utc TEXT NOT NULL,document_bytes BLOB NOT NULL,
        UNIQUE(owner_user_id,content_sha256))""")
    f.sql("""CREATE TABLE lab_report_ocr_results(
        document_id TEXT PRIMARY KEY REFERENCES lab_report_documents(document_id) ON DELETE CASCADE,
        source_sha256 TEXT NOT NULL,job_token TEXT NOT NULL,mode TEXT NOT NULL,status TEXT NOT NULL,
        started_at_utc TEXT NOT NULL,finished_at_utc TEXT,result_json TEXT)""")


class ComparisonTests(unittest.TestCase):
    def test_demo_rows(self):
        result=svc.analyze_pages([page()],1)
        self.assertEqual(result["counts"],{"below":1,"within":1,"above":1,"uncompared":1})
        self.assertEqual(result["rows"][0]["source"],ROWS[0])
        self.assertEqual(result["rows"][0]["line"],3)
        self.assertEqual(result["rows"][3]["value"],"Negative")

    def test_no_guessed_interval_or_conversion(self):
        for value,unit,interval in [
          ("<6","mg/dL","6-10"),("6","mg/dL","<10"),("6","mg/dL","10-6"),
          ("6","mg/dL","6-6"),("1,234","mg/dL","6-10"),("NaN","mg/dL","6-10"),
          ("6","-","6-10"),("6","N/A","6-10"),("6","mg/dL","6-10 mmol/L"),("6 H","mg/dL","6-10"),
          ("6","mg/dL","adult: 6-10"),("6","mg/dL","6-10 / 11-15")]:
            self.assertEqual(svc.compare_printed(value,unit,interval),"uncompared",(value,unit,interval))
        self.assertEqual(svc.compare_printed("6.0","mg/dL","6-10"),"within")
        self.assertEqual(svc.compare_printed("10","mg/dL","6-10"),"within")
        self.assertEqual(svc.compare_printed("-2.5","mmol/L","-3 – -1"),"within")

    def test_clear_whitespace_table(self):
        text="Test Result Unit Reference Interval\nDemo A 8 mg/dL 6 to 10\nDemo B 5 % 6 - 10"
        self.assertEqual([r["category"] for r in svc.analyze_pages([page(text)],1)["rows"]],["within","below"])
        text="Parameter  Value  Units  Reference Range\nDemo A  8  mg/dL  6-10"
        self.assertEqual(len(svc.analyze_pages([page(text)],1)["rows"]),1)

    def test_order_and_unsupported_layout_fail_closed(self):
        for text in ["Demo A 8 mg/dL 6-10","Test | Unit | Result | Reference range\nDemo A | mg/dL | 8 | 6-10",
                     HEAD+"\nDemo A | 8 | mg/dL | 6 | 10",HEAD+"\nDemo A 5 8 mg/dL 6-10",
                     HEAD+"\nNotes: 8 mg/dL 6-10\nDemo A 8 mg/dL 6-10"]:
            self.assertFalse(svc.analyze_pages([page(text)],1)["rows"],text)
        result=svc.analyze_pages([page(HEAD+"\n"+ROWS[0]+"\nUnstructured line\n"+ROWS[1])],1)
        self.assertEqual(len(result["rows"]),1)
        self.assertEqual(result["skipped"],1)

    def test_missing_truncated_and_row_limits(self):
        p=page(HEAD+"\n"+ROWS[0]+"\n"+ROWS[1])
        p["truncated"]=True
        partial=svc.analyze_pages([p],1)
        self.assertTrue(partial["incomplete"])
        self.assertEqual(len(partial["rows"]),1)
        missing=svc.analyze_pages([worker.failed(1,"timeout")],1)
        self.assertTrue(missing["incomplete"])
        self.assertEqual(missing["rows"],[])
        with patch.object(svc,"MAX_ROWS",2):
            limited=svc.analyze_pages([page()],1)
            self.assertTrue(limited["limited"])
            self.assertEqual(len(limited["rows"]),2)
        fake={**page(),"page":2}
        with self.assertRaises(ValueError):
            svc.analyze_pages([fake],1)

    def test_repeated_results_are_not_merged(self):
        result=svc.analyze_pages([page(HEAD+"\n"+ROWS[0]+"\n"+ROWS[0])],1)
        self.assertEqual(len(result["rows"]),2)
        self.assertNotEqual(result["rows"][0]["line"],result["rows"][1]["line"])


class StoreTests(Fixture):
    def setUp(self):
        super().setUp()
        init_lab_sql(self)
        self.lab=repo.LabReportOCRStore(self.factory)

    def new(self,owner=1,suffix=b"test"):
        return self.lab.create_document(owner,"",self.document(suffix),now=NOW)

    def test_private_storage_and_independent_history(self):
        key=self.new()
        self.assertEqual(self.lab.get_metadata(1,key)["display_label"],"Lab report")
        self.assertEqual(self.lab.get_document(1,key)[1],self.document().data)
        self.assertIsNone(self.lab.list_documents(1)[2][0]["extraction_status"])
        self.assertNotIn("document_bytes",self.lab.list_documents(1)[2][0])
        self.assertEqual(self.lab.list_documents(2),(0,0,[]))
        for method in [self.lab.get_metadata,self.lab.get_document,self.lab.get_result,
                       self.lab.delete_document,self.lab.delete_result]:
            with self.assertRaises(repo.LabReportNotFound): method(2,key)
        self.assertEqual(self.store.list_documents(1),(0,0,[]))

    def test_duplicates_quotas_and_corrupted_bytes(self):
        key=self.new()
        with self.assertRaises(repo.LabReportDuplicate): self.new()
        self.new(owner=2)
        with patch.object(repo,"MAX_DOCUMENTS",1):
            with self.assertRaises(repo.LabReportQuota): self.new(suffix=b"other")
        self.sql("UPDATE lab_report_documents SET document_bytes=? WHERE document_id=?",(b"x"*self.document().size_bytes,key))
        with self.assertRaises(parent.FamilyStorageError): self.lab.get_document(1,key)

    def test_extraction_generation_and_cascade(self):
        key=self.new()
        digest=self.document().sha256
        with self.assertRaises(repo.LabReportConflict): self.lab.claim(1,key,"0"*64,"auto",now=NOW)
        token=self.lab.claim(1,key,digest,"auto",now=NOW)
        with self.assertRaises(repo.LabReportConflict): self.lab.claim(1,key,digest,"auto",now=NOW)
        self.assertEqual(self.lab.finish(1,key,token,[page()],now=NOW+timedelta(seconds=1)),"draft")
        draft=self.lab.get_result(1,key)
        self.assertEqual(svc.analyze_pages(draft["pages"],1)["counts"]["above"],1)
        self.assertEqual(self.lab.list_documents(1)[2][0]["extraction_status"],"draft")
        second=self.lab.claim(1,key,digest,"scan",now=NOW+timedelta(seconds=2))
        self.assertNotEqual(token,second)
        with self.assertRaises(repo.LabReportConflict): self.lab.finish(1,key,token,[page()],now=NOW+timedelta(seconds=3))
        self.lab.delete_result(1,key)
        with self.assertRaises(repo.LabReportConflict): self.lab.finish(1,key,second,[page()],now=NOW+timedelta(seconds=3))
        self.assertIsNone(self.lab.get_result(1,key))
        self.assertEqual(self.lab.get_document(1,key)[1],self.document().data)
        final=self.lab.claim(1,key,digest,"auto",now=NOW+timedelta(seconds=4))
        self.lab.finish(1,key,final,[page()],now=NOW+timedelta(seconds=5))
        self.lab.delete_document(1,key)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM lab_report_ocr_results"),[(0,)])
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Unchanged sample fixture",)])

    def test_failed_generation_and_expired_job(self):
        key=self.new()
        token=self.lab.claim(1,key,self.document().sha256,"auto",now=NOW)
        self.assertFalse(self.lab.get_result(1,key,now=NOW+timedelta(seconds=181))["active"])
        with self.assertRaises(repo.LabReportConflict):
            self.lab.finish(1,key,token,[page()],now=NOW+timedelta(seconds=181))
        next_token=self.lab.claim(1,key,self.document().sha256,"auto",now=NOW+timedelta(seconds=181))
        self.lab.finish(1,key,next_token,[worker.failed(1,"timeout")],now=NOW+timedelta(seconds=182))
        self.assertEqual(self.lab.get_result(1,key)["status"],"failed")


@unittest.skipUnless(HAS_PDF,"PyMuPDF required")
class PdfFlowTests(unittest.TestCase):
    def test_actual_pdf_local_extraction(self):
        import pymupdf
        with pymupdf.open() as pdf:
            p=pdf.new_page()
            p.insert_text((40,40),TEXT,fontsize=10)
            raw=pdf.tobytes()
        doc=upload.validate_document("lab.pdf",io.BytesIO(raw))
        extracted=ocr.PrescriptionOCREngine().run(doc.data,doc.kind,doc.page_count,"auto")
        result=svc.analyze_pages(extracted,doc.page_count)
        self.assertEqual(result["counts"],{"below":1,"within":1,"above":1,"uncompared":1})
        self.assertEqual(extracted[0]["method"],"pdf_text")


@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_templates_render_empty_and_results(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block extra_css %}{% endblock %}{% block content %}{% endblock %}"}),FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        history=env.get_template("lab/lab_reports.html")
        s=history.render(documents=[],count=0,max_documents=25,max_account="50 MiB",used="0 KiB",used_pct=0,full=False)
        self.assertIn("No lab reports yet",s)
        self.assertIn('name="csrf_token"',s)
        doc={"document_id":"a"*32,"display_label":"<script>fixture</script>","file_type":"PDF","size":"4 KiB","page_count":1}
        detail=env.get_template("lab/lab_report_detail.html")
        p=page(TEXT+"\nNotes: <script>raw</script>")
        draft={"status":"draft","active":False,"pages":[p],"finished_at":"fixture time"}
        html=detail.render(doc=doc,draft=draft,analysis=svc.analyze_pages([p],1),status_label="Draft ready")
        self.assertIn("Above printed interval",html)
        self.assertIn("Demo analyte A",html)
        self.assertIn("&lt;script&gt;raw",html)
        self.assertNotIn("<script>fixture",html)
        self.assertIn("No extracted results yet",detail.render(doc=doc,draft=None,analysis=None,status_label="Stored"))


@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask, Flask-Login, Flask-WTF and Pillow required")
class RouteTests(Fixture):
    def setUp(self):
        super().setUp()
        init_lab_sql(self)
        import sys,types,functools
        from flask import Flask,abort
        from flask_login import LoginManager,UserMixin,current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader,DictLoader
        def role_required(role):
            def decorator(fn):
                @functools.wraps(fn)
                def wrapped(*args,**kwargs):
                    if not current_user.is_authenticated or current_user.role!=role: abort(403)
                    return fn(*args,**kwargs)
                return wrapped
            return decorator
        utils=types.ModuleType(PKG+".utils");utils.__path__=[]
        sys.modules[utils.__name__]=utils
        dec=types.ModuleType(PKG+".utils.decorators");dec.role_required=role_required
        sys.modules[dec.__name__]=dec
        routes=importlib.import_module(PKG+".routes.lab_report_routes")
        app=Flask(__name__,template_folder=str(ROOT/"app/templates"))
        app.config.update(TESTING=True,SECRET_KEY="fixture-key")
        routes.configure_lab_report_limits(app)
        CSRFProtect(app)
        lm=LoginManager(app);lm.session_protection=None
        class User(UserMixin):
            def __init__(self,uid): self.id=str(uid);self.role="doctor" if uid=="3" else "patient"
        @lm.user_loader
        def load(uid): return User(uid) if uid in {"1","2","3"} else None
        app.jinja_loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),app.jinja_loader])
        self.engine=Mock()
        self.engine.run.return_value=[page()]
        self.lab=routes.init_lab_reports(app,engine=self.engine,connection_factory=self.factory)
        self.app,self.client=app,app.test_client()
        self.url="/patient/lab-reports/"

    def login(self,uid=1):
        with self.client.session_transaction() as session:
            session.clear()
            session["_user_id"]=str(uid)
            session["_fresh"]=True

    def token(self):
        r=self.client.get(self.url)
        self.assertEqual(r.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',r.get_data(as_text=True)).group(1)

    def submit(self,**extra):
        values=dict(csrf_token=self.token(),label="Sample",consent="yes",document=(io.BytesIO(png()),"test.png"))
        values.update(extra)
        return self.client.post(self.url+"upload",data=values,content_type="multipart/form-data")

    def test_upload_extract_download_delete_and_owner_access(self):
        self.assertEqual(self.client.get(self.url).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code,403)
        self.login()
        self.assertEqual(self.submit(consent="no").status_code,400)
        self.assertEqual(self.submit(csrf_token="wrong").status_code,400)
        self.assertEqual(self.submit().status_code,303)
        self.assertEqual(self.submit().status_code,409)
        key=self.lab.list_documents(1)[2][0]["document_id"]
        path=self.url+key+"/"
        self.assertEqual(self.client.get(path).status_code,200)
        self.engine.run.assert_not_called()
        self.assertEqual(self.client.post(path+"extract",data=dict(csrf_token=self.token(),mode="auto",consent="yes")).status_code,303)
        self.assertIn("Demo analyte A",self.client.get(path).get_data(as_text=True))
        response=self.client.get(path+"download")
        self.assertEqual(response.data,png())
        self.assertIn("no-store",response.headers["Cache-Control"])
        self.login(2)
        self.assertEqual(self.client.get(path).status_code,404)
        self.assertEqual(self.client.post(path+"extract",data=dict(csrf_token=self.token(),mode="auto",consent="yes")).status_code,404)
        self.assertEqual(self.client.post(path+"delete",data=dict(csrf_token=self.token(),confirm_delete="yes")).status_code,404)
        self.engine.run.assert_called_once()
        self.login()
        self.assertEqual(self.client.post(path+"delete-extraction",data=dict(csrf_token=self.token(),confirm_delete="yes")).status_code,303)
        self.assertIsNone(self.lab.get_result(1,key))
        self.assertEqual(self.client.post(path+"delete",data=dict(csrf_token=self.token(),confirm_delete="yes")).status_code,303)
        self.assertEqual(self.lab.list_documents(1)[0],0)

    def test_body_limit_and_type(self):
        self.login()
        self.assertEqual(self.client.post(self.url+"upload",data=b"x"*(upload.MAX_UPLOAD_BODY_BYTES+1),content_type="multipart/form-data; boundary=x").status_code,413)
        self.assertEqual(self.client.post(self.url+"upload",data=b"x",content_type="application/json").status_code,415)
        self.engine.run.assert_not_called()


if __name__=="__main__":
    unittest.main()
