"""Synthetic OCR tests. No external API or production database."""
from contextlib import closing
from datetime import timedelta
import importlib
import io
import json
import shutil
import subprocess
import unittest
from unittest.mock import patch

from test_prescription_uploads import Fixture, RouteTests, NOW, ROOT, PKG, HAS_PIL, HAS_PDF, HAS_FLASK, HAS_JINJA, png
worker=importlib.import_module(PKG+".services.prescription_ocr_worker")
service=importlib.import_module(PKG+".services.prescription_ocr_service")
repo=importlib.import_module(PKG+".models.prescription_ocr")
# Avoid re-discovering all tests from the imported route base in this file.
BaseRoute=RouteTests
del RouteTests


def draft():
    return [worker.result(1,"tesseract","SAMPLE TEXT",[90,40])]


def init_sql(fixture):
    fixture.sql("""CREATE TABLE prescription_ocr_results(
        document_id TEXT PRIMARY KEY REFERENCES prescription_documents(document_id) ON DELETE CASCADE,
        source_sha256 TEXT NOT NULL,job_token TEXT NOT NULL,mode TEXT NOT NULL,status TEXT NOT NULL,
        started_at_utc TEXT NOT NULL,finished_at_utc TEXT,result_json TEXT)""")


class Validation(unittest.TestCase):
    def test_tsv_line_and_scores(self):
        raw=("level\tblock_num\tpar_num\tline_num\tconf\ttext\n"
             "1\t0\t0\t0\t-1\t\n"
             "5\t1\t1\t1\t96.5\tSAMPLE\n"
             "5\t1\t1\t1\t40\tTEXT\n"
             "5\t1\t1\t2\t80\tNEXT\n").encode()
        text,scores=worker.parse_tsv(raw)
        self.assertEqual(text,"SAMPLE TEXT\nNEXT")
        p=worker.result(1,"tesseract",text,scores)
        self.assertEqual(p["low_confidence_words"],1)
        self.assertEqual(p["mean_word_confidence"],72.2)
        self.assertEqual(service.encode_result([p],1)[0],"draft")

    def test_failed_partial_empty_and_truncation(self):
        self.assertEqual(service.status_for([worker.failed(1,"timeout")]),"failed")
        self.assertEqual(service.status_for([worker.result(1,"tesseract")]),"no_text")
        pages=draft()+[worker.failed(2,"timeout")]
        self.assertEqual(service.encode_result(pages,2)[0],"partial")
        p=worker.result(1,"pdf_text","x"*7000)
        self.assertTrue(p["truncated"])
        self.assertEqual(service.status_for([p]),"partial")

    def test_reject_malformed_payloads(self):
        for changes in ({"page":2},{"word_count":-1},{"mean_word_confidence":float("nan")},
                        {"text":"a\u202eb"},{"method":"pdf_text"},{"status":"empty"},{"extra":True}):
            pages=draft()
            pages[0].update(changes)
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                service.validate_pages(pages,1)
        with self.assertRaises(ValueError):
            service.decode_result(json.dumps(draft()),1,"failed")

    def test_worker_boundary_and_timeouts(self):
        engine=service.PrescriptionOCREngine()
        with patch.object(service.subprocess,"run",side_effect=subprocess.TimeoutExpired("worker",1)):
            self.assertEqual(engine.run(b"x","png",1,"auto")[0]["error"],"timeout")
        with patch.object(service.subprocess,"run",return_value=subprocess.CompletedProcess([],0,b'[]')):
            self.assertEqual(engine.run(b"x","png",1,"auto")[0]["error"],"worker_error")
        with self.assertRaises(ValueError): engine.run(b"x","png",2,"auto")
        with self.assertRaises(ValueError): service.PrescriptionOCREngine(language="eng --psm 1")


@unittest.skipUnless(HAS_PIL,"Pillow required")
class ImageTests(unittest.TestCase):
    def test_preprocess_alpha_and_size(self):
        from PIL import Image
        im=Image.new("RGBA",(600,400),(0,0,0,0))
        gray=worker.preprocess(im)
        self.assertEqual(gray.mode,"L")
        self.assertEqual(gray.getextrema(),(255,255))
        self.assertEqual(im.mode,"RGBA")
        with patch.object(worker,"MAX_PIXELS",10),self.assertRaises(ValueError):
            worker.preprocess(im)

    def test_missing_engine_is_explicit(self):
        p=service.PrescriptionOCREngine(command="missing-ocr-executable-fixture").run(png(),"png",1,"auto")[0]
        self.assertEqual(p["error"],"engine_unavailable")

    @unittest.skipUnless(shutil.which("tesseract"),"Tesseract not available on PATH")
    def test_real_ocr_image_and_scanned_pdf(self):
        from PIL import Image,ImageDraw,ImageFont
        im=Image.new("RGB",(1600,700),"white")
        # Use common Windows or Linux fonts without fetching anything.
        try:
            font=ImageFont.truetype("DejaVuSans.ttf",60)
        except OSError:
            try: font=ImageFont.truetype("arial.ttf",60)
            except OSError: self.skipTest("No suitable fixture font")
        draw=ImageDraw.Draw(im)
        draw.text((90,90),"SAMPLE DOCUMENT",font=font,fill="black")
        draw.text((90,220),"Reference 12345",font=font,fill="black")
        engine=service.PrescriptionOCREngine()
        for fmt in ("PNG","JPEG"):
            b=io.BytesIO();im.save(b,fmt)
            raw=b.getvalue()
            pages=engine.run(raw,fmt.lower(),1,"auto")
            self.assertEqual(pages[0]["status"],"text",pages[0])
            self.assertIn("12345",pages[0]["text"])
            self.assertIn("SAMPLE",pages[0]["text"].upper())
        if HAS_PDF:
            import pymupdf
            with pymupdf.open() as doc:
                page=doc.new_page(width=800,height=350)
                page.insert_image(page.rect,stream=raw)
                pages=engine.run(doc.tobytes(),"pdf",1,"auto")
                self.assertEqual(pages[0]["method"],"tesseract")
                self.assertIn("12345",pages[0]["text"])


@unittest.skipUnless(HAS_PDF and HAS_PIL,"PyMuPDF and Pillow required")
class PDFTests(unittest.TestCase):
    def test_native_pdf_and_blank_page(self):
        import pymupdf
        with pymupdf.open() as doc:
            doc.new_page().insert_text((30,50),"SAMPLE DOCUMENT FOR OCR TESTING")
            doc.new_page()
            engine=service.PrescriptionOCREngine(command="missing-ocr-executable-fixture")
            pages=engine.run(doc.tobytes(),"pdf",2,"auto")
            self.assertEqual(pages[0]["method"],"pdf_text")
            self.assertIsNone(pages[0]["mean_word_confidence"])
            self.assertEqual(pages[1]["error"],"engine_unavailable")
            self.assertEqual(service.status_for(pages),"partial")


class StoreTests(Fixture):
    def setUp(self):
        super().setUp()
        init_sql(self)
        self.ocr=repo.PrescriptionOCRStore(self.factory)
        doc=self.document()
        self.hash=doc.sha256
        self.key=self.store.create_document(1,"Sample",doc,now=NOW)

    def claim(self,when=NOW):
        return self.ocr.claim(1,self.key,self.hash,"auto",now=when)

    def test_claim_finish_and_owner_isolation(self):
        self.assertIsNone(self.ocr.get_result(1,self.key))
        token=self.claim()
        self.assertTrue(self.ocr.get_result(1,self.key,now=NOW)["active"])
        with self.assertRaises(repo.OCRConflict): self.claim()
        self.assertEqual(self.ocr.finish(1,self.key,token,draft(),now=NOW),"draft")
        record=self.ocr.get_result(1,self.key,now=NOW)
        self.assertEqual(record["pages"],draft())
        self.assertNotIn("source_sha256",record)
        self.assertNotIn("job_token",record)
        for method,args in ((self.ocr.get_result,()),(self.ocr.delete_result,()),
                            (self.ocr.claim,(self.hash,"auto")),(self.ocr.finish,(token,draft()))):
            with self.assertRaises(repo.PrescriptionNotFound): method(2,self.key,*args)
        self.assertEqual(self.store.get_document(1,self.key)[1],self.document().data)

    def test_retry_expired_and_delete_prevents_resurrection(self):
        token=self.claim()
        late=NOW+timedelta(seconds=181)
        self.assertFalse(self.ocr.get_result(1,self.key,now=late)["active"])
        with self.assertRaises(repo.OCRConflict):
            self.ocr.finish(1,self.key,token,draft(),now=late)
        another=self.claim(late)
        self.assertNotEqual(token,another)
        with self.assertRaises(repo.OCRConflict):
            self.ocr.finish(1,self.key,token,draft(),now=late)
        self.ocr.delete_result(1,self.key)
        with self.assertRaises(repo.OCRConflict):
            self.ocr.finish(1,self.key,another,draft(),now=late)
        self.assertIsNone(self.ocr.get_result(1,self.key))

    def test_cascade_and_rollback(self):
        token=self.claim()
        self.sql("CREATE TRIGGER fail_finish BEFORE UPDATE ON prescription_ocr_results BEGIN SELECT RAISE(ABORT,'fixture'); END")
        with self.assertRaises(repo.FamilyStorageError):
            self.ocr.finish(1,self.key,token,draft(),now=NOW)
        self.assertEqual(self.ocr.get_result(1,self.key,now=NOW)["status"],"running")
        self.store.delete_document(1,self.key)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM prescription_ocr_results"),[(0,)])
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Unchanged sample fixture",)])

    def test_source_identity(self):
        with self.assertRaises(repo.OCRConflict):
            self.ocr.claim(1,self.key,"0"*64,"auto",now=NOW)
        token=self.claim()
        self.ocr.finish(1,self.key,token,draft(),now=NOW)
        self.sql("UPDATE prescription_ocr_results SET source_sha256=?",("0"*64,))
        with self.assertRaises(repo.FamilyStorageError):
            self.ocr.get_result(1,self.key)


@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_draft_escaped_and_variants(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),
                    FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        template=env.get_template("prescription/prescription_ocr.html")
        doc=dict(document_id="a"*32,display_label="Example",file_type="PNG",size="2 KiB",page_count=1)
        self.assertIn("No text extracted yet",template.render(doc=doc,draft=None))
        self.assertIn("Unable to continue",template.render(error="Fixture"))
        for status,pages in (("draft",[worker.result(1,"pdf_text","<script>unsafe</script>")]),
                             ("running",[]),("no_text",[worker.result(1,"tesseract")]),
                             ("failed",[worker.failed(1,"timeout")]),("partial",draft())):
            html=template.render(doc=doc,draft=dict(status=status,active=status=="running",pages=pages,finished_at="fixture"))
            self.assertNotIn("<script>unsafe",html)
            if status=="draft": self.assertIn("&lt;script&gt;unsafe&lt;/script&gt;",html)


@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask dependencies and Pillow required")
class OCRRouteTests(BaseRoute):
    def setUp(self):
        # Reuse Phase 23.1's closed SQLite fixture and Flask auth/CSRF setup,
        # not its inherited test methods.
        super().setUp()
        init_sql(self)
        routes=importlib.import_module(PKG+".routes.prescription_ocr_routes")
        self.routes=routes
        class Engine:
            def run(self,*args): return draft()
        routes.init_prescription_ocr(self.app,engine=Engine())
        self.key=self.store.create_document(1,"Sample",self.document(),now=NOW)
        self.ocr=self.url+self.key+"/ocr/"
    test_auth_and_initialization=None
    test_csrf_consent_and_type_validation=None
    test_upload_duplicate_download_delete_and_ownership=None
    test_early_body_limit_and_wrong_content_type=None

    def test_workflow_auth_csrf_and_delete(self):
        self.assertEqual(self.client.get(self.ocr).status_code,401)
        self.login(3);self.assertEqual(self.client.get(self.ocr).status_code,403)
        self.login(2);self.assertEqual(self.client.get(self.ocr).status_code,404)
        self.assertEqual(self.client.post(self.ocr+"extract",data=dict(csrf_token=self.token(),mode="auto",consent="yes")).status_code,404)
        self.login()
        self.assertEqual(self.client.post(self.ocr+"extract",data=dict(mode="auto",consent="yes")).status_code,400)
        self.assertEqual(self.client.post(self.ocr+"extract",data=dict(csrf_token=self.token(),mode="auto",consent="no")).status_code,400)
        self.assertEqual(self.client.post(self.ocr+"extract",data=dict(csrf_token=self.token(),mode="auto",consent="yes")).status_code,303)
        response=self.client.get(self.ocr)
        self.assertIn("SAMPLE TEXT",response.get_data(as_text=True))
        self.assertIn("no-store",response.headers["Cache-Control"])
        self.assertEqual(self.client.post(self.ocr+"delete",data=dict(csrf_token=self.token(),confirm_delete="yes")).status_code,303)
        self.assertIn("No text extracted yet",self.client.get(self.ocr).get_data(as_text=True))
        self.assertEqual(self.store.list_documents(1)[0],1)

    def test_bounds_and_duplicate_init(self):
        self.login()
        self.assertEqual(self.client.post(self.ocr+"extract",data=b"x"*8193,content_type="application/x-www-form-urlencoded").status_code,413)
        self.assertEqual(self.client.post(self.ocr+"extract",data=b"{}",content_type="application/json").status_code,415)
        with self.assertRaises(RuntimeError): self.routes.init_prescription_ocr(self.app)


# Prevent unittest discovering the imported base classes as extra tests.
del BaseRoute
if __name__=="__main__":
    unittest.main()
