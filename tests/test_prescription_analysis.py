"""Phase 23.3: synthetic, offline tests. Never sends a real Groq request."""
from datetime import timedelta
import importlib
import json
import types
import unittest
from unittest.mock import Mock,patch
from test_prescription_uploads import Fixture, RouteTests as UploadRoute, NOW, ROOT, PKG, HAS_FLASK, HAS_PIL, HAS_JINJA
from test_prescription_ocr import init_sql as init_ocr_sql

worker=importlib.import_module(PKG+".services.prescription_ocr_worker")
svc=importlib.import_module(PKG+".services.prescription_analysis_service")
repo=importlib.import_module(PKG+".models.prescription_analysis")
ocr_repo=importlib.import_module(PKG+".models.prescription_ocr")
MODEL=svc.DEFAULT_MODEL


def pages():
    data="FICTIONAL DATA - NOT FOR USE\nDoctor: Dr Example\nHospital: Example Clinic\nDate: 23 Dec 2026\nDEMO-ALPHA 0.5 demo-units\nFrequency: DEMO TIME\nFollow-up: DEMO VISIT"
    return [worker.result(1,"pdf_text",data)]


def result():
    text="DEMO-ALPHA 0.5 demo-units\nFrequency: DEMO TIME"
    return {"details":{"doctor":{"page":1,"quote":"Doctor: Dr Example","value":"Dr Example"},
                       "hospital":{"page":1,"quote":"Hospital: Example Clinic","value":"Example Clinic"},
                       "date":{"page":1,"quote":"Date: 23 Dec 2026","value":"23 Dec 2026"}},
            "medicines":[{"page":1,"quote":text,"name":"DEMO-ALPHA","strength":"0.5 demo-units",
                          "dosage":None,"frequency":"DEMO TIME","duration":None,"food":None,"instructions":None}],
            "notes":[],"follow_up":{"page":1,"quote":"Follow-up: DEMO VISIT","value":"DEMO VISIT"}}


def multi_pages():
    return [worker.result(1,"pdf_text","\n".join([
        "PRESCRIPTION TRANSCRIPTION TEST",
        "Doctor: Dr Example",
        "Medicine: DEMO-ALPHA",
        "Strength: 0.5 demo-units",
        "Dosage: DEMO DOSE",
        "Frequency: DEMO TIME",
        "Duration: DEMO PERIOD",
        "Food: DEMO FOOD",
        "",
        "Medicine: DEMO-BETA",
        "Strength: unreadable",
        "Follow-up: DEMO VISIT",
    ]))]


def field(line, value):
    return {"start_line":line,"end_line":line,"value":value}


def numbered_result():
    first = dict.fromkeys(svc.MED_FIELDS)
    first.update(name=field(3,"DEMO-ALPHA"),strength=field(4,"0.5 demo-units"),
                 dosage=field(5,"DEMO DOSE"),frequency=field(6,"DEMO TIME"),
                 duration=field(7,"DEMO PERIOD"),food=field(8,"DEMO FOOD"))
    second = dict.fromkeys(svc.MED_FIELDS)
    second["name"]=field(10,"DEMO-BETA")
    return {"schema_version":2,"details":{"doctor":{"page":1,"quote":"Doctor: Dr Example",
            "value":"Dr Example"},"hospital":None,"date":None},"medicines":[
            {"page":1,"start_line":3,"end_line":8,"fields":first},
            {"page":1,"start_line":10,"end_line":11,"fields":second}],
            "notes":[],"follow_up":{"page":1,"quote":"Follow-up: DEMO VISIT","value":"DEMO VISIT"}}


def empty_result():
    return {"details":{"doctor":None,"hospital":None,"date":None},"medicines":[],"notes":[],"follow_up":None}


def init_analysis_sql(fixture):
    fixture.sql("""CREATE TABLE prescription_analysis_results(
        document_id TEXT PRIMARY KEY REFERENCES prescription_ocr_results(document_id) ON DELETE CASCADE,
        ocr_token TEXT NOT NULL,source_digest TEXT NOT NULL,job_token TEXT NOT NULL,model_name TEXT NOT NULL,
        consent_version TEXT NOT NULL,status TEXT NOT NULL,consented_at_utc TEXT NOT NULL,
        finished_at_utc TEXT,error_code TEXT,result_json TEXT)""")


class ValidationTests(unittest.TestCase):
    def test_source_exact_and_summary(self):
        self.assertEqual(svc.validate_analysis(result(),pages()),result())
        self.assertEqual(svc.summary_for(result(),pages())["missing_fields"],4)
        self.assertEqual(svc.summary_for(empty_result(),pages())["medicine_count"],0)
        self.assertTrue(svc.summary_for(result(),pages()+[worker.failed(2,"timeout")])["incomplete_source"])

    def test_no_hallucination_partial_numbers_or_invalid_quote(self):
        for changes in ({"strength":"5 demo-units"},{"strength":"50 mg"},{"name":"Invented"},
                        {"quote":"ALPHA 0.5 demo-units"},{"page":2},{"page":True},
                        {"name":None},{"frequency":"Morning"},{"extra":"bad"}):
            obj=result()
            obj["medicines"][0].update(changes)
            with self.subTest(changes=changes),self.assertRaises(svc.AnalysisError):
                svc.validate_analysis(obj,pages())
        x=result()
        x["medicines"].append(x["medicines"][0].copy())
        with self.assertRaises(svc.AnalysisError): svc.validate_analysis(x,pages())
        x=result()
        x["details"]["doctor"]["value"]="Example Clinic"
        with self.assertRaises(svc.AnalysisError): svc.validate_analysis(x,pages())

    def test_reject_unknown_fields_duplicate_json_and_non_json(self):
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', "not JSON","x"*80001):
            with self.assertRaises(svc.AnalysisError): svc.parse_json(raw)
        x=result();x["summary"]="Start a medicine"
        with self.assertRaises(svc.AnalysisError): svc.validate_analysis(x,pages())
        x=result();x["follow_up"]={"page":1,"quote":"Follow-up: DEMO VISIT","value":"Tomorrow"}
        with self.assertRaises(svc.AnalysisError): svc.validate_analysis(x,pages())

    def test_source_limits(self):
        p=pages()
        self.assertNotEqual(svc.source_digest("a"*32,p),svc.source_digest("b"*32,p))
        self.assertEqual(svc.source_preview([worker.result(1,"pdf_text")])[1],"no_text")
        long=[worker.result(i,"pdf_text","x"*6000) for i in range(1,4)]
        self.assertEqual(svc.source_preview(long)[1],"too_long")

    def test_groq_payload_validation_and_errors(self):
        client=Mock()
        create=client.chat.completions.create
        choice=types.SimpleNamespace(finish_reason="stop",message=types.SimpleNamespace(content=json.dumps(numbered_result()),tool_calls=None))
        create.return_value=types.SimpleNamespace(choices=[choice])
        engine=svc.PrescriptionAnalysisEngine(client)
        self.assertEqual(engine.analyze(multi_pages()),numbered_result())
        payload=create.call_args.kwargs
        self.assertEqual(json.loads(payload["messages"][1]["content"]),{"ocr_pages":[{"page":1,"lines":[[i,line] for i,line in enumerate(multi_pages()[0]["text"].split("\n"),1)]}]})
        self.assertEqual(payload["response_format"],{"type":"json_object"})
        self.assertNotIn("tools",payload)
        choice.finish_reason="length"
        with self.assertRaises(svc.AnalysisError): engine.analyze(multi_pages())
        class RateLimit(Exception): status_code=429
        create.side_effect=RateLimit("PRIVATE PROVIDER ERROR")
        with self.assertRaises(svc.AnalysisError) as cm: engine.analyze(multi_pages())
        self.assertEqual(str(cm.exception),"rate_limited")
        self.assertNotIn("PRIVATE",str(cm.exception))

    def test_disabled_engine_never_initializes_client(self):
        app=types.SimpleNamespace(config={"PRESCRIPTION_AI_ENABLED":False},logger=Mock())
        with patch.dict("os.environ",{"GROQ_API_KEY":"fake-key"}):
            self.assertIsNone(svc.make_engine(app))


class NumberedExtractionTests(unittest.TestCase):
    def test_multiline_and_unreadable(self):
        x=numbered_result()
        self.assertEqual(svc.validate_analysis(x,multi_pages()),x)
        projected=svc.presentation_for(x,multi_pages())
        self.assertEqual(projected["medicines"][0]["sources"]["duration"]["quote"],"Duration: DEMO PERIOD")
        self.assertEqual(projected["medicines"][0]["strength"],"0.5 demo-units")
        self.assertIsNone(projected["medicines"][1]["strength"])
        summary=svc.summary_for(x,multi_pages())
        self.assertEqual(summary["medicine_count"],2)
        self.assertEqual(summary["explicit_label_count"],2)
        self.assertEqual(summary["unmatched_labels"],[])

    def test_omitted_labeled_entry_is_flagged(self):
        x=numbered_result()
        x["medicines"].pop(0)
        self.assertEqual(svc.summary_for(x,multi_pages())["unmatched_labels"],[{"page":1,"line":3}])
        self.assertFalse(svc.summary_for(result(),pages())["coverage_available"])

    def test_reject_wrong_association_and_invalid_positions(self):
        for key,val in [("strength",field(4,"5 demo-units")),
                        ("strength",field(11,"unreadable")),
                        ("dosage",field(6,"DEMO TIME")),
                        ("name",field(3,"ALPHA")),
                        ("name",{"start_line":True,"end_line":3,"value":"DEMO-ALPHA"}),
                        ("name",{"start_line":3,"end_line":99,"value":"DEMO-ALPHA"}),
                        ("name",{}),("name",None),("strength",field(3,"DEMO-ALPHA"))]:
            x=numbered_result()
            x["medicines"][0]["fields"][key]=val
            with self.subTest(key=key,val=val),self.assertRaises(svc.AnalysisError):
                svc.validate_analysis(x,multi_pages())
        for edits in ({"page":True},{"end_line":10},{"start_line":2},{"start_line":8}):
            x=numbered_result()
            x["medicines"][0].update(edits)
            with self.subTest(edits=edits),self.assertRaises(svc.AnalysisError):
                svc.validate_analysis(x,multi_pages())
        x=numbered_result()
        x["medicines"].append(x["medicines"][0].copy())
        with self.assertRaises(svc.AnalysisError): svc.validate_analysis(x,multi_pages())
        x=numbered_result()
        x["medicines"][1]["fields"]["strength"]=field(11,"unreadable")
        with self.assertRaises(svc.AnalysisError): svc.validate_analysis(x,multi_pages())

    def test_engine_normalizes_only_source_matched_missing_values(self):
        x=numbered_result()
        x["medicines"][1]["fields"]["strength"]=field(11,"unreadable")
        client=Mock()
        client.chat.completions.create.return_value=types.SimpleNamespace(choices=[
          types.SimpleNamespace(finish_reason="stop",message=types.SimpleNamespace(content=json.dumps(x),tool_calls=None))])
        results=svc.PrescriptionAnalysisEngine(client).analyze(multi_pages())
        self.assertIsNone(results["medicines"][1]["fields"]["strength"])
        self.assertEqual(results["medicines"][0]["fields"]["strength"]["value"],"0.5 demo-units")
        self.assertEqual(x["medicines"][1]["fields"]["strength"]["value"],"unreadable")
        self.assertEqual(svc.summary_for(results,multi_pages())["medicine_count"],2)

    def test_missing_markers_do_not_bypass_wrong_label_or_source(self):
        for field_key, lo, value in [("dosage",11,"unreadable"),
                                     ("strength",4,"unreadable"),
                                     ("strength",11,"unknown"),
                                     ("name",11,"unreadable")]:
            x=numbered_result()
            x["medicines"][1]["fields"][field_key]=field(lo,value)
            with self.subTest(field_key=field_key,line=lo,value=value),self.assertRaises(svc.AnalysisError):
                svc.validate_analysis(svc.normalize_explicit_missing_fields(x,multi_pages()),multi_pages())

    def test_not_specified_is_null_only_when_exact(self):
        ps=[worker.result(1,"pdf_text","Medicine: TestName\nDosage: not specified\nFrequency: not specified")]
        fs=dict.fromkeys(svc.MED_FIELDS)
        fs.update(name=field(1,"TestName"),dosage=field(2,"not specified"),frequency=field(3,"not specified"))
        obj=dict(empty_result(),schema_version=2,medicines=[dict(page=1,start_line=1,end_line=3,fields=fs)])
        r=svc.validate_analysis(svc.normalize_explicit_missing_fields(obj,ps),ps)
        self.assertIsNone(r["medicines"][0]["fields"]["dosage"])
        self.assertIsNone(r["medicines"][0]["fields"]["frequency"])
        self.assertEqual(svc.summary_for(r,ps)["explicit_label_count"],1)

    def test_fresh_engine_rejects_legacy_output(self):
        client=Mock()
        client.chat.completions.create.return_value=types.SimpleNamespace(choices=[
          types.SimpleNamespace(finish_reason="stop",message=types.SimpleNamespace(content=json.dumps(result()),tool_calls=None))])
        with self.assertRaises(svc.AnalysisError):
            svc.PrescriptionAnalysisEngine(client).analyze(pages())

    def test_endpoint_config(self):
        import sys
        groq=types.SimpleNamespace(Groq=Mock())
        httpx=types.SimpleNamespace(Client=Mock())
        app=types.SimpleNamespace(config={"PRESCRIPTION_AI_ENABLED":True,"GROQ_API_KEY":"fake-key"},logger=Mock())
        with patch.dict(sys.modules,{"groq":groq,"httpx":httpx}):
            self.assertIsNotNone(svc.make_engine(app))
        self.assertEqual(groq.Groq.call_args.kwargs["base_url"],"https://api.groq.com")
        self.assertFalse(httpx.Client.call_args.kwargs["trust_env"])


class StoreTests(Fixture):
    def setUp(self):
        super().setUp()
        init_ocr_sql(self);init_analysis_sql(self)
        self.ocr=ocr_repo.PrescriptionOCRStore(self.factory)
        self.analysis=repo.PrescriptionAnalysisStore(self.factory)
        doc=self.document();self.sha=doc.sha256
        self.key=self.store.create_document(1,"Sample",doc,now=NOW)
        token=self.ocr.claim(1,self.key,self.sha,"auto",now=NOW)
        self.ocr.finish(1,self.key,token,pages(),now=NOW)
        self.digest=self.analysis.get_view(1,self.key,now=NOW)["digest"]

    def claim(self,when=NOW,consent=True,digest=None):
        return self.analysis.claim(1,self.key,digest or self.digest,MODEL,consent=consent,now=when)

    def test_consent_current_source_and_owner(self):
        with self.assertRaises(repo.AnalysisConflict): self.claim(consent=False)
        with self.assertRaises(repo.AnalysisConflict): self.claim(digest="0"*64)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM prescription_analysis_results"),[(0,)])
        for method,args in ((self.analysis.get_view,()),(self.analysis.claim,(self.digest,MODEL)),
                            (self.analysis.delete_analysis,("a"*32,))):
            with self.assertRaises(ocr_repo.PrescriptionNotFound):
                method(2,self.key,*args,**({"consent":True} if method.__name__=="claim" else {}))

    def test_draft_persistence_and_repeat(self):
        token,p=self.claim()
        self.assertEqual(p,pages())
        with self.assertRaises(repo.AnalysisConflict): self.claim()
        self.assertEqual(self.analysis.finish(1,self.key,token,result=result(),now=NOW),"draft")
        a=self.analysis.get_view(1,self.key,now=NOW)["analysis"]
        self.assertEqual(a["result"],result())
        self.assertEqual(a["summary"]["medicine_count"],1)
        newer,_=self.claim()
        self.assertNotEqual(token,newer)
        with self.assertRaises(repo.AnalysisConflict): self.analysis.delete_analysis(1,self.key,token)
        self.assertEqual(self.analysis.finish(1,self.key,newer,error="rate_limited",now=NOW),"failed")
        self.assertIsNone(self.analysis.get_view(1,self.key,now=NOW)["analysis"]["result"])

    def test_v2_roundtrip_and_projection(self):
        gen=self.ocr.claim(1,self.key,self.sha,"scan",now=NOW)
        self.ocr.finish(1,self.key,gen,multi_pages(),now=NOW)
        self.digest=self.analysis.get_view(1,self.key,now=NOW)["digest"]
        token,_=self.claim()
        self.assertEqual(self.analysis.finish(1,self.key,token,result=numbered_result(),now=NOW),"draft")
        a=self.analysis.get_view(1,self.key,now=NOW)["analysis"]
        self.assertEqual(a["result"],numbered_result())
        self.assertEqual(a["display_result"]["medicines"][0]["duration"],"DEMO PERIOD")
        self.assertEqual(a["summary"]["explicit_label_count"],2)
        self.assertEqual(a["summary"]["unmatched_labels"],[])

    def test_ocr_replacement_cascades_prevents_stale_completion(self):
        token,_=self.claim()
        gen=self.ocr.claim(1,self.key,self.sha,"scan",now=NOW)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM prescription_analysis_results"),[(0,)])
        self.ocr.finish(1,self.key,gen,pages(),now=NOW)
        with self.assertRaises(repo.AnalysisConflict):
            self.analysis.finish(1,self.key,token,result=result(),now=NOW)
        with self.assertRaises(repo.AnalysisConflict): self.claim()
        self.assertIsNone(self.analysis.get_view(1,self.key,now=NOW)["analysis"])

    def test_delete_analysis_ocr_document_and_expiration(self):
        token,_=self.claim()
        later=NOW+timedelta(seconds=181)
        self.assertFalse(self.analysis.get_view(1,self.key,now=later)["analysis"]["active"])
        with self.assertRaises(repo.AnalysisConflict):
            self.analysis.finish(1,self.key,token,result=result(),now=later)
        token,_=self.claim(later)
        self.analysis.delete_analysis(1,self.key,token)
        self.assertEqual(self.ocr.get_result(1,self.key)["status"],"draft")
        with self.assertRaises(repo.AnalysisConflict):
            self.analysis.finish(1,self.key,token,result=result(),now=later)
        token,_=self.claim(later)
        self.ocr.delete_result(1,self.key)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM prescription_analysis_results"),[(0,)])
        gen=self.ocr.claim(1,self.key,self.sha,"scan",now=later)
        self.ocr.finish(1,self.key,gen,pages(),now=later)
        self.digest=self.analysis.get_view(1,self.key,now=later)["digest"]
        self.claim(later)
        self.store.delete_document(1,self.key)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM prescription_analysis_results"),[(0,)])

    def test_unsupported_result_is_failed_and_no_raw_payload(self):
        token,_=self.claim()
        invalid=result();invalid["medicines"][0]["strength"]="5 demo-units"
        self.assertEqual(self.analysis.finish(1,self.key,token,result=invalid,now=NOW),"failed")
        a=self.analysis.get_view(1,self.key,now=NOW)["analysis"]
        self.assertEqual(a["error"],"invalid_response")
        self.assertIsNone(a["result"])


@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_review_consent_escaping_and_states(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),
            FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        t=env.get_template("prescription/prescription_analysis.html")
        doc=dict(document_id="a"*32,display_label="<script>unsafe</script>",file_type="PNG",page_count=1)
        v=dict(issue=None,preview=[{"page":1,"text":"<img src=x onerror=alert(1)>"}],digest="0"*64,analysis=None)
        html=t.render(doc=doc,view=v,model=MODEL)
        self.assertIn('name="cloud_consent"',html)
        self.assertIn('name="safe_sample"',html)
        self.assertNotIn("<script>unsafe",html)
        self.assertIn("&lt;img src=x",html)
        self.assertNotIn('name="cloud_consent"',t.render(doc=doc,view=v,model=None))
        self.assertNotIn('name="cloud_consent"',t.render(doc=doc,view=dict(v,issue="ocr_required"),model=MODEL))
        for status in ("draft","failed","running"):
            a=dict(status=status,active=status=="running",token="a"*32,model=MODEL,finished_at="now",
                   result=result(),summary=svc.summary_for(result(),pages()),error="invalid_response")
            html=t.render(doc=doc,view=dict(v,analysis=a),model=MODEL)
            self.assertIn("Delete analysis",html)
            if status=="draft":
                self.assertIn("DEMO-ALPHA",html)
                self.assertIn("Unverified draft",html)
            if status=="running":
                self.assertNotIn('name="cloud_consent"',html)

    def test_numbered_draft_render(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        x=numbered_result()
        x["medicines"].pop()
        a=dict(status="draft",active=False,token="a"*32,model=MODEL,finished_at="now",
               result=x,display_result=svc.presentation_for(x,multi_pages()),
               summary=svc.summary_for(x,multi_pages()),error=None)
        doc=dict(document_id="a"*32,display_label="Prescription",file_type="PDF",page_count=1)
        html=env.get_template("prescription/prescription_analysis.html").render(doc=doc,view=dict(issue=None,preview=svc.source_preview(multi_pages())[0],digest="0"*64,analysis=a),model=MODEL)
        for phrase in ("DEMO-ALPHA","Review unmatched source lines","Page 1, line 10","Duration: DEMO PERIOD","pa-lines"):
            self.assertIn(phrase,html)


@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask dependencies required")
class RouteTests(UploadRoute):
    test_auth_and_initialization=None
    test_csrf_consent_and_type_validation=None
    test_upload_duplicate_download_delete_and_ownership=None
    test_early_body_limit_and_wrong_content_type=None

    def setUp(self):
        super().setUp()
        init_ocr_sql(self);init_analysis_sql(self)
        ocr_routes=importlib.import_module(PKG+".routes.prescription_ocr_routes")
        ocr=ocr_routes.init_prescription_ocr(self.app,engine=Mock())
        routes=importlib.import_module(PKG+".routes.prescription_analysis_routes")
        self.engine=Mock(model=MODEL);self.engine.analyze.return_value=result()
        self.store_ai=routes.init_prescription_analysis(self.app,engine=self.engine)
        doc=self.document();self.key=self.store.create_document(1,"Sample",doc,now=NOW)
        gen=ocr.claim(1,self.key,doc.sha256,"auto",now=NOW)
        ocr.finish(1,self.key,gen,pages(),now=NOW)
        self.digest=self.store_ai.get_view(1,self.key)["digest"]
        self.path=self.url+self.key+"/analysis/"

    def post(self,**extra):
        data=dict(csrf_token=self.token(),source_digest=self.digest,cloud_consent="yes",safe_sample="yes")
        data.update(extra)
        return self.client.post(self.path+"analyze",data=data)

    def test_auth_consent_csrf_and_workflow(self):
        self.assertEqual(self.client.get(self.path).status_code,401)
        self.login(3);self.assertEqual(self.client.get(self.path).status_code,403)
        self.login(2);self.assertEqual(self.client.get(self.path).status_code,404)
        self.assertEqual(self.post().status_code,404)
        self.login()
        response=self.client.get(self.path)
        self.assertEqual(response.status_code,200)
        self.assertIn("no-store",response.headers["Cache-Control"])
        self.engine.analyze.assert_not_called()
        self.assertEqual(self.post(safe_sample="no").status_code,400)
        self.assertEqual(self.post(cloud_consent="no").status_code,400)
        self.assertEqual(self.post(csrf_token="bad").status_code,400)
        self.assertEqual(self.post(source_digest="0"*64).status_code,409)
        self.engine.analyze.assert_not_called()
        self.assertEqual(self.post().status_code,303)
        self.engine.analyze.assert_called_once_with(pages())
        response=self.client.get(self.path)
        self.assertIn("DEMO-ALPHA",response.get_data(as_text=True))
        a=self.store_ai.get_view(1,self.key)["analysis"]
        self.assertEqual(self.client.post(self.path+"delete",data=dict(csrf_token=self.token(),analysis_token=a["token"],confirm_delete="yes")).status_code,303)
        self.assertIsNone(self.store_ai.get_view(1,self.key)["analysis"])

    def test_early_body_limit_and_cloud_disabled(self):
        self.login()
        self.assertEqual(self.client.post(self.path+"analyze",data=b"x"*8193,content_type="application/x-www-form-urlencoded").status_code,413)
        self.assertEqual(self.client.post(self.path+"analyze",data=b"{}",content_type="application/json").status_code,415)
        self.app.extensions["arogya_prescription_analysis"]["engine"]=None
        self.assertEqual(self.post().status_code,503)
        self.engine.analyze.assert_not_called()


del UploadRoute
if __name__=="__main__":
    unittest.main()
