"""Synthetic regression tests — never sends a real prescription or public API request."""
import importlib
import re
import unittest
from unittest.mock import Mock, patch

from test_prescription_uploads import Fixture, PKG, NOW, ROOT, HAS_JINJA, HAS_FLASK, HAS_PIL
from test_medication_review import init_review_sql, entry, label, CONCEPT, SETID
from test_prescription_analysis import init_ocr_sql, init_analysis_sql, multi_pages, numbered_result, MODEL

svc=importlib.import_module(PKG+".services.medication_automation_service")
ref=importlib.import_module(PKG+".services.medication_reference_service")
repo=importlib.import_module(PKG+".models.medication_review")
base=importlib.import_module(PKG+".models.prescription_upload")
ocr_repo=importlib.import_module(PKG+".models.prescription_ocr")


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.client=Mock()
        self.client.search.return_value=[CONCEPT]
        self.client.labels.return_value=[ref.label_summary(label())]
        self.client.detail.return_value=ref.label_detail(label(mechanism_of_action=["Fixture mechanism."]))

    def test_exact_single_candidate_opens_details(self):
        result=svc.automatic_reference(self.client,"DEMO-ALPHA")
        self.assertEqual(result["stage"],"detail")
        self.assertTrue(result["automatic_candidate"])
        self.client.search.assert_called_once_with("DEMO-ALPHA")
        self.client.detail.assert_called_once_with(CONCEPT,SETID,"2")
        self.assertIn("mechanism_of_action",[s["key"] for s in result["label"]["sections"]])

    def test_no_match_or_multiple_concepts_never_guesses(self):
        for concepts in ([],[CONCEPT,{**CONCEPT,"rxcui":"222"}]):
            self.client.reset_mock()
            self.client.search.return_value=concepts
            result=svc.automatic_reference(self.client,"DEMO-ALPHA")
            self.assertEqual(result["stage"],"concepts")
            self.assertEqual(result["concepts"],concepts)
            self.client.labels.assert_not_called()
            self.client.detail.assert_not_called()

    def test_multiple_labels_require_choice(self):
        for labels in ([],[ref.label_summary(label()),ref.label_summary(label(set_id="12345678-89ab-4def-8123-456789abcdef"))]):
            self.client.reset_mock()
            self.client.labels.return_value=labels
            self.assertEqual(svc.automatic_reference(self.client,None,concept=CONCEPT)["stage"],"labels")
            self.client.search.assert_not_called()
            self.client.detail.assert_not_called()

    def test_invalid_name_and_no_llm_fallback(self):
        for name in ("A\nB","https://example.com",""):
            self.assertIsNone(svc.reference_name({"name":name}))
            with self.assertRaises(ValueError):
                svc.automatic_reference(self.client,name)
        self.client.search.assert_not_called()
        self.client.search.side_effect=ref.ReferenceError("timeout")
        with self.assertRaises(ref.ReferenceError):
            svc.automatic_reference(self.client,"DEMO-ALPHA")
        self.client.labels.assert_not_called()

    def test_import_preserves_conflicting_instructions_and_blanks(self):
        a=entry(name="DEMO-ALPHA",dosage="DEMO A")
        b=entry(name="DEMO-ALPHA",dosage="DEMO B")
        invalid=entry(name="X"*121)
        pending,dupes,unfit=svc.import_plan([a,b,b,invalid],[a],1)
        self.assertEqual(pending,[b])
        self.assertEqual((dupes,unfit),(2,1))
        self.assertEqual(pending[0]["strength"],"")


class StoreTests(Fixture):
    def setUp(self):
        super().setUp()
        init_ocr_sql(self);init_analysis_sql(self);init_review_sql(self)
        self.review=repo.MedicationReviewStore(self.factory)
        doc=self.document()
        self.key=self.store.create_document(1,"Sample",doc,now=NOW)
        ocr=ocr_repo.PrescriptionOCRStore(self.factory)
        self.ocr=ocr
        gen=ocr.claim(1,self.key,doc.sha256,"auto",now=NOW)
        ocr.finish(1,self.key,gen,multi_pages(),now=NOW)
        view=self.review.get_view(1,self.key)
        self.rev,_=self.review.claim(1,self.key,view["digest"],MODEL,consent=True,now=NOW)
        self.review.finish(1,self.key,self.rev,result=numbered_result(),now=NOW)

    def test_automatic_projection_no_writes_and_exact_source(self):
        cards=svc.draft_cards(self.review.get_view(1,self.key)["analysis"])
        self.assertEqual([c["name"] for c in cards],["DEMO-ALPHA","DEMO-BETA"])
        self.assertEqual(cards[0]["start_line"],3)
        self.assertEqual(cards[1]["strength"],"")
        self.assertIn("Strength: unreadable",cards[1]["quote"])
        self.assertEqual(self.review.get_reference_entry(1,self.key,"draft-2",revision=self.rev),cards[1])
        self.assertEqual(self.review.list_entries(1,self.key),[])
        with self.assertRaises(base.PrescriptionNotFound):
            self.review.get_reference_entry(2,self.key,"draft-1")

    def test_import_requires_review_and_is_idempotent(self):
        with self.assertRaises(repo.MedicationConflict):
            self.review.import_draft(1,self.key,self.rev,reviewed=False)
        self.assertEqual(self.review.list_entries(1,self.key),[])
        self.assertEqual(self.review.import_draft(1,self.key,self.rev,reviewed=True,now=NOW),
                         {"saved":2,"duplicates":0,"requires_correction":0})
        self.assertEqual(self.review.import_draft(1,self.key,self.rev,reviewed=True,now=NOW),
                         {"saved":0,"duplicates":2,"requires_correction":0})
        self.assertEqual(len(self.review.list_entries(1,self.key)),2)

    def test_capacity_and_stale_draft_prevent_import(self):
        with patch.object(repo,"MAX_ENTRIES",1):
            with self.assertRaises(repo.MedicationLimit):
                self.review.import_draft(1,self.key,self.rev,reviewed=True)
        self.assertEqual(self.review.list_entries(1,self.key),[])
        # Replace analysis generation, keeping the same OCR source.
        view=self.review.get_view(1,self.key)
        token,_=self.review.claim(1,self.key,view["digest"],MODEL,consent=True,now=NOW)
        self.review.finish(1,self.key,token,result=numbered_result(),now=NOW)
        with self.assertRaises(repo.MedicationConflict):
            self.review.get_reference_entry(1,self.key,"draft-1",revision=self.rev)
        with self.assertRaises(repo.MedicationConflict):
            self.review.import_draft(1,self.key,self.rev,reviewed=True)
        self.assertEqual(self.review.list_entries(1,self.key),[])

    def test_import_other_owner_blocked(self):
        with self.assertRaises(base.PrescriptionNotFound):
            self.review.import_draft(2,self.key,self.rev,reviewed=True)
        self.assertEqual(self.review.list_entries(1,self.key),[])

    def test_sql_failure_rolls_back_complete_import(self):
        self.sql("""CREATE TRIGGER fail_second BEFORE INSERT ON prescription_medication_reviews
                    WHEN NEW.medicine_name='DEMO-BETA' BEGIN SELECT RAISE(ABORT,'fixture'); END""")
        with self.assertRaises(repo.FamilyStorageError):
            self.review.import_draft(1,self.key,self.rev,reviewed=True,now=NOW)
        self.assertEqual(self.review.list_entries(1,self.key),[])


@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_cards_and_reference_escape_and_no_manual_required(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":
            "{% block extra_css %}{% endblock %}{% block content %}{% endblock %}"}),
            FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        t=env.get_template("prescription/medication_review.html")
        med={**entry(name="<script>fixture</script>"),"entry_id":"draft-1","revision":"a"*32,
             "candidate_index":1,"auto_ticket":"signed-ticket","quote":"<script>source</script>","start_line":1,"end_line":3}
        common=dict(doc={"document_id":"a"*32,"page_count":1,"display_label":"Fixture"},
                    suggestions=[med],entries=[],fields=ref.FIELDS,max_entries=ref.MAX_ENTRIES,
                    lookup_ready=True,entry=None,prefill=entry(),notice=None,reference=None,
                    draft_revision="a"*32,correction_open=False,analysis_status="draft")
        s=t.render(**common)
        self.assertIn("1 detected",s)
        self.assertIn('form="auto-reference-form"',s)
        self.assertIn('name="ticket" value="signed-ticket"',s)
        self.assertIn("Save all compared entries",s)
        self.assertIn("&lt;script&gt;fixture",s)
        self.assertNotIn("<script>fixture",s)
        self.assertNotIn("<script>source",s)
        detail=ref.label_detail(label(mechanism_of_action=["Fixture mechanism."]))
        s=t.render(**dict(common,reference=dict(stage="detail",entry=med,label=detail,automatic_candidate=True)))
        self.assertIn("Fixture mechanism.",s)
        self.assertIn("How it works",s)
        self.assertIn("not proof",s)
        s=t.render(**dict(common,suggestions=[],analysis_status=None))
        self.assertIn("Open prescription analysis",s)
        self.assertNotIn("signed-ticket",s)


# Reuse the original Flask fixture without discovering its unrelated inherited tests.
routes_fixture=importlib.import_module("test_medication_review").RouteTests

@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask dependencies and Pillow required")
class RouteTests(routes_fixture):
    test_prefill_save_and_consent_flow=None
    test_access_and_early_request_bounds=None

    def ticket(self,html):
        return re.search(r'name="ticket" value="([^"]+)"',html).group(1)

    def test_click_without_saved_transcription_and_consent(self):
        self.login()
        response=self.client.get(self.path)
        self.assertEqual(response.status_code,200)
        self.assertIn("DEMO-ALPHA",response.get_data(as_text=True))
        self.assertEqual(self.review.list_entries(1,self.key),[])
        self.reference.search.assert_not_called()
        ticket=self.ticket(response.get_data(as_text=True))
        payload=dict(csrf_token=self.token(),ticket=ticket,consent="yes")
        self.assertEqual(self.client.post(self.path+"auto-reference",data=dict(payload,consent="no")).status_code,400)
        self.reference.search.assert_not_called()
        r=self.client.post(self.path+"auto-reference",data=payload)
        self.assertEqual(r.status_code,200)
        self.reference.search.assert_called_once_with("DEMO-ALPHA")
        self.assertIn("Fixture warning.",r.get_data(as_text=True))
        self.assertEqual(self.review.list_entries(1,self.key),[])

    def test_tampered_and_cross_owner_no_reference_request(self):
        self.login()
        ticket=self.ticket(self.client.get(self.path).get_data(as_text=True))
        self.assertEqual(self.client.post(self.path+"auto-reference",data=dict(csrf_token=self.token(),ticket=ticket+"x",consent="yes")).status_code,409)
        self.login(2)
        self.assertEqual(self.client.post(self.path+"auto-reference",data=dict(csrf_token=self.token(),ticket=ticket,consent="yes")).status_code,404)
        self.reference.search.assert_not_called()

del routes_fixture

if __name__=="__main__":
    unittest.main()
