"""Synthetic tests; public APIs and prescription entries are not queried live."""
from datetime import timedelta
import importlib
import re
import unittest
from unittest.mock import Mock, patch

from test_prescription_uploads import Fixture, RouteTests as UploadRoute, PKG, NOW, HAS_FLASK, HAS_PIL
from test_prescription_analysis import init_ocr_sql, init_analysis_sql, pages, result, MODEL
svc=importlib.import_module(PKG+".services.medication_reference_service")
repo=importlib.import_module(PKG+".models.medication_review")
parent=importlib.import_module(PKG+".models.prescription_upload")

SETID="01234567-89ab-4def-8123-456789abcdef"
CONCEPT={"rxcui":"12345","name":"Demo Drug","tty":"IN","type_label":"Ingredient","synonym":""}


def entry(**changes):
    data={k:"" for k in svc.FIELDS}
    data.update(name="DEMO ALPHA",page=1)
    data.update(changes)
    return data


def label(**changes):
    data={"set_id":SETID,"version":"2","effective_time":"20260101",
          "openfda":{"rxcui":["12345"],"generic_name":["DEMO DRUG"],
                     "brand_name":["DEMO BRAND"],"product_type":["HUMAN PRESCRIPTION DRUG"],
                     "route":["ORAL"],"manufacturer_name":["Example"]},
          "indications_and_usage":["Fictional label fixture."],"boxed_warning":["Fixture warning."],
          "dosage_and_administration":["Excluded section"],"adverse_reactions":["Fixture reactions."]}
    data.update(changes)
    return data


def init_review_sql(f):
    f.sql("""CREATE TABLE prescription_medication_reviews(
        document_id TEXT NOT NULL REFERENCES prescription_documents(document_id) ON DELETE CASCADE,
        entry_id TEXT NOT NULL,revision TEXT NOT NULL,page_number INTEGER NOT NULL,
        medicine_name TEXT NOT NULL,strength TEXT NOT NULL,dosage TEXT NOT NULL,
        frequency TEXT NOT NULL,duration TEXT NOT NULL,food TEXT NOT NULL,instructions TEXT NOT NULL,
        created_at_utc TEXT NOT NULL,updated_at_utc TEXT NOT NULL,PRIMARY KEY(document_id,entry_id))""")


class ValidationTests(unittest.TestCase):
    def test_manual_entry_and_page(self):
        self.assertEqual(svc.validate_entry(entry(name="  DEMO A ",page="1"),1)["name"],"DEMO A")
        for bad in (entry(name=""),entry(name="x"*121),entry(page="0"),entry(page=True),entry(page=2),
                    entry(name="A\u202eB"),entry(extra="x"),entry(strength=None)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                svc.validate_entry(bad,1)

    def test_query_validation(self):
        self.assertEqual(svc.query_name("Demo Drug 100 mg oral tablet"),"Demo Drug 100 mg oral tablet")
        for query in ('x" OR *','http://example.com','A\nB','123','x'*121,'[unreadable]'):
            with self.subTest(query=query),self.assertRaises(ValueError):svc.query_name(query)

    def test_exact_only_and_active_concept(self):
        fetch=Mock(side_effect=[{"idGroup":{"rxnormId":["12345"]}},
             {"properties":{"rxcui":"12345","name":"Demo Drug","tty":"IN","suppress":"N","synonym":""}}])
        c=svc.PublicReferenceClient(fetch)
        self.assertEqual(c.search("Demo Drug"),[CONCEPT])
        fetch.assert_any_call(svc.RXNAV+"/rxcui.json",{"name":"Demo Drug","search":0,"allsrc":0})
        fetch.assert_any_call(svc.RXNAV+"/rxcui/12345/properties.json",{})

    def test_no_match_no_fuzzy_and_maximum(self):
        fetch=Mock(return_value={"idGroup":{}})
        c=svc.PublicReferenceClient(fetch)
        self.assertEqual(c.search("Demo Drug"),[])
        self.assertEqual(fetch.call_count,1)
        fetch.return_value={"idGroup":{"rxnormId":["1","2","3","4","5"]}}
        with self.assertRaisesRegex(svc.ReferenceError,"too_many"):c.search("Demo Drug")

    def test_unexpected_concept_id_rejected(self):
        f=Mock(side_effect=[{"idGroup":{"rxnormId":["12345"]}},
            {"properties":{"rxcui":"999","name":"Demo Drug","tty":"IN","suppress":"N"}}])
        with self.assertRaises(svc.ReferenceError):svc.PublicReferenceClient(f).search("Demo Drug")

    def test_label_filter_and_detail_sections(self):
        wrong=label(openfda={"rxcui":["9999"],"generic_name":["Different"],"product_type":["HUMAN OTC DRUG"]})
        animal=label(openfda={"rxcui":["12345"],"product_type":["ANIMAL DRUG"]})
        f=Mock(side_effect=[{"results":[wrong,animal,label()]},{"results":[label()]}])
        c=svc.PublicReferenceClient(f)
        results=c.labels(CONCEPT)
        self.assertEqual(len(results),1)
        self.assertEqual(results[0]["set_id"],SETID)
        self.assertNotIn("sections",results[0])
        d=c.detail(CONCEPT,SETID,"2")
        self.assertEqual(d["sections"][0]["key"],"boxed_warning")
        self.assertNotIn("dosage_and_administration",[s["key"] for s in d["sections"]])
        self.assertTrue(d["source_url"].startswith("https://dailymed.nlm.nih.gov/"))
        self.assertIn("set_id",d["api_url"])

    def test_ingredient_match_without_product_rxcui(self):
        data=label(openfda={"rxcui":["999"],"generic_name":["DEMO DRUG"],"product_type":["HUMAN OTC DRUG"]})
        c=svc.PublicReferenceClient(Mock(return_value={"results":[data]}))
        self.assertEqual(len(c.labels(CONCEPT)),1)
        self.assertEqual(c.labels(dict(CONCEPT,tty="SCD")),[])

    def test_specific_label_version_and_match_required(self):
        c=svc.PublicReferenceClient(Mock(return_value={"results":[label(version="3")]}))
        with self.assertRaisesRegex(svc.ReferenceError,"label_changed"): c.detail(CONCEPT,SETID,"2")
        with self.assertRaises(svc.ReferenceError): c.detail(CONCEPT,"https://evil.test","2")
        self.assertTrue(svc.label_detail(label(description=["x"*13000]))["sections"][
            next(i for i,s in enumerate(svc.label_detail(label(description=["x"*13000]))["sections"]) if s["key"]=="description")]["truncated"])

    def test_malformed_provider(self):
        for bad in ({"results":[label(set_id="bad")]},{"results":[label(openfda=[]) ]},{"results":"bad"}):
            with self.subTest(bad=bad),self.assertRaises(svc.ReferenceError):
                svc.PublicReferenceClient(Mock(return_value=bad)).labels(CONCEPT)


class StoreTests(Fixture):
    def setUp(self):
        super().setUp()
        init_ocr_sql(self);init_analysis_sql(self);init_review_sql(self)
        self.review=repo.MedicationReviewStore(self.factory)
        self.key=self.store.create_document(1,"Sample",self.document(),now=NOW)

    def test_crud_and_revision(self):
        i=self.review.save_entry(1,self.key,entry(),reviewed=True,now=NOW)
        first=self.review.get_entry(1,self.key,i)
        self.review.save_entry(1,self.key,entry(name="CORRECTED"),reviewed=True,entry_id=i,
                               revision=first["revision"],now=NOW+timedelta(seconds=1))
        second=self.review.get_entry(1,self.key,i)
        self.assertEqual(second["name"],"CORRECTED")
        self.assertNotEqual(first["revision"],second["revision"])
        with self.assertRaises(repo.MedicationConflict):
            self.review.delete_entry(1,self.key,i,first["revision"])
        with self.assertRaises(repo.MedicationConflict):
            self.review.save_entry(1,self.key,entry(),reviewed=True,entry_id=i,revision=first["revision"],now=NOW)
        self.review.delete_entry(1,self.key,i,second["revision"])
        self.assertEqual(self.review.list_entries(1,self.key),[])

    def test_ownership_confirmation_and_cascade(self):
        with self.assertRaises(repo.MedicationConflict):
            self.review.save_entry(1,self.key,entry(),reviewed=False,now=NOW)
        i=self.review.save_entry(1,self.key,entry(),reviewed=True,now=NOW)
        row=self.review.get_entry(1,self.key,i)
        for fn in (lambda:self.review.list_entries(2,self.key),lambda:self.review.get_entry(2,self.key,i),
                   lambda:self.review.delete_entry(2,self.key,i,row["revision"]),
                   lambda:self.review.save_entry(2,self.key,entry(),reviewed=True,now=NOW)):
            with self.assertRaises(parent.PrescriptionNotFound):fn()
        self.review.delete_document(1,self.key)
        self.assertEqual(self.sql("SELECT * FROM prescription_medication_reviews"),[])

    def test_limit_source_page_and_original_unchanged(self):
        with self.assertRaises(repo.MedicationConflict):
            self.review.save_entry(1,self.key,entry(page=2),reviewed=True,now=NOW)
        with patch.object(repo,"MAX_ENTRIES",1):
            self.review.save_entry(1,self.key,entry(),reviewed=True,now=NOW)
            with self.assertRaises(repo.MedicationLimit):
                self.review.save_entry(1,self.key,entry(),reviewed=True,now=NOW)
        self.assertEqual(self.store.get_document(1,self.key)[1],self.document().data)
        self.assertIsNone(self.review.get_view(1,self.key)["analysis"])


@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask dependencies and Pillow required")
class RouteTests(UploadRoute):
    test_auth_and_initialization=None
    test_csrf_consent_and_type_validation=None
    test_upload_duplicate_download_delete_and_ownership=None
    test_early_body_limit_and_wrong_content_type=None

    def setUp(self):
        super().setUp()
        init_ocr_sql(self);init_analysis_sql(self);init_review_sql(self)
        ocr=importlib.import_module(PKG+".routes.prescription_ocr_routes").init_prescription_ocr(self.app,engine=Mock())
        engine=Mock(model=MODEL)
        analysis=importlib.import_module(PKG+".routes.prescription_analysis_routes").init_prescription_analysis(self.app,engine=engine)
        self.reference=Mock()
        self.reference.search.return_value=[CONCEPT]
        self.reference.labels.return_value=[svc.label_summary(label())]
        self.reference.detail.return_value=svc.label_detail(label())
        routes=importlib.import_module(PKG+".routes.medication_review_routes")
        self.review=routes.init_medication_review(self.app,reference_client=self.reference)
        doc=self.document()
        self.key=self.store.create_document(1,"Sample",doc,now=NOW)
        gen=ocr.claim(1,self.key,doc.sha256,"auto",now=NOW)
        ocr.finish(1,self.key,gen,pages(),now=NOW)
        view=analysis.get_view(1,self.key)
        token,_=analysis.claim(1,self.key,view["digest"],MODEL,consent=True,now=NOW)
        analysis.finish(1,self.key,token,result=result(),now=NOW)
        self.path=self.url+self.key+"/medications/"

    def test_prefill_save_and_consent_flow(self):
        self.login()
        page=self.client.get(self.path+"from-draft/1")
        self.assertEqual(page.status_code,200)
        self.assertIn('value="DEMO-ALPHA"',page.get_data(as_text=True))
        fields=dict(entry(),page="1",csrf_token=self.token(),reviewed="yes")
        self.assertEqual(self.client.post(self.path+"add",data=dict(fields,reviewed="no")).status_code,400)
        self.assertEqual(self.client.post(self.path+"add",data=fields).status_code,303)
        row=self.review.list_entries(1,self.key)[0]
        path=self.path+row["entry_id"]+"/"
        f=dict(csrf_token=self.token(),revision=row["revision"],medicine="Demo Drug",consent="yes")
        self.assertEqual(self.client.post(path+"lookup",data=dict(f,consent="no")).status_code,400)
        self.reference.search.assert_not_called()
        r=self.client.post(path+"lookup",data=f)
        self.assertEqual(r.status_code,200)
        self.reference.search.assert_called_once_with("Demo Drug")
        t=re.search(r'name="ticket" value="([^"]+)"',r.get_data(as_text=True)).group(1)
        self.assertEqual(self.client.post(path+"labels",data=dict(csrf_token=self.token(),ticket="bad")).status_code,409)
        r=self.client.post(path+"labels",data=dict(csrf_token=self.token(),ticket=t))
        self.assertEqual(r.status_code,200)
        t2=re.search(r'name="ticket" value="([^"]+)"',r.get_data(as_text=True)).group(1)
        r=self.client.post(path+"label",data=dict(csrf_token=self.token(),ticket=t2))
        self.assertEqual(r.status_code,200)
        self.assertIn("Fixture warning.",r.get_data(as_text=True))
        self.assertNotIn("Excluded section",r.get_data(as_text=True))
        self.review.save_entry(1,self.key,entry(name="New"),reviewed=True,entry_id=row["entry_id"],revision=row["revision"])
        self.assertEqual(self.client.post(path+"label",data=dict(csrf_token=self.token(),ticket=t2)).status_code,409)

    def test_access_and_early_request_bounds(self):
        self.assertEqual(self.client.get(self.path).status_code,401)
        self.login(2)
        self.assertEqual(self.client.get(self.path).status_code,404)
        self.login(3)
        self.assertEqual(self.client.get(self.path).status_code,403)
        self.login()
        self.assertEqual(self.client.post(self.path+"add",data=b"x"*8193,content_type="application/x-www-form-urlencoded").status_code,413)
        self.reference.search.assert_not_called()


del UploadRoute
if __name__=="__main__":
    unittest.main()
