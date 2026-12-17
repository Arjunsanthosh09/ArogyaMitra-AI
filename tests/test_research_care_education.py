"""Synthetic tests using real Phase 19.2/19.2.1 service contracts."""
from __future__ import annotations
import importlib
import json
import sys
import tempfile
import types
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import test_unified_assessment as previous

PACKAGE = "_phase1922_test_services"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PACKAGE] = pkg
try:
    education = importlib.import_module(PACKAGE + ".research_care_education")
    urgency = importlib.import_module(PACKAGE + ".research_urgency")
    report = importlib.import_module(PACKAGE + ".research_assessment_report")
finally:
    for key in list(sys.modules):
        if key == PACKAGE or key.startswith(PACKAGE + "."):
            sys.modules.pop(key, None)

LOW = dict(severity="mild", duration="under_day", progression="improving", risk="no")


class EducationTests(unittest.TestCase):
    def setUp(self):
        self.fixture = previous.UnifiedTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.path = self.fixture.path.with_name("education.json")
        self.library = json.loads(education.LIBRARY.read_text(encoding="utf-8"))
        example = self.library["entries"]["GERD"]
        self.library["entries"] = {n: deepcopy(example) for n in previous.LABELS[:3]}
        self.write()

    def write(self):
        self.path.write_text(json.dumps(self.library), encoding="utf-8")

    def case(self, context=LOW):
        state = self.fixture.advance()
        state = urgency.finalize_transition({"urgency_context": context}, state,
                                             confirmed_simulated_input=True)
        result = self.fixture.record(state)
        result.update(case_id="fixture123456", created_at="2026-12-17")
        return result, self.fixture.view(result)

    def build(self, record, projection, consent=True):
        return education.build_research_education(record, projection, labels=previous.LABELS,
                        library_path=self.path, confirmed_simulated_input=consent)

    def test_ready_read_only(self):
        r, p = self.case()
        before = deepcopy((r,p))
        result = self.build(r,p)
        self.assertEqual(result["status"], "research_education_ready")
        self.assertEqual(len(result["cards"]),3)
        self.assertTrue(result["comfort_examples_visible"])
        self.assertTrue(all(c["comfort"] for c in result["cards"]))
        self.assertEqual((r,p),before)
        self.assertFalse(result["clinical_use_permitted"])
        self.assertEqual(result["treatment_recommendations"], [])

    def test_doctor_and_unknown_withhold_comfort(self):
        for context in (dict(LOW,severity="severe"),dict(LOW,risk="unknown")):
            r,p=self.case(context)
            view=self.build(r,p)
            self.assertEqual(view["status"],"research_education_ready")
            self.assertTrue(all(not c["comfort"] and c["comfort_withheld"] for c in view["cards"]))

    def test_legacy_urgency_withholds_comfort(self):
        r,p=self.case()
        r["state"].pop("urgency_summary")
        view=self.build(r,p)
        self.assertEqual(view["urgency_category"],"insufficient_information")
        self.assertFalse(view["comfort_examples_visible"])

    def test_missing_curated_reference_fallback(self):
        self.library["entries"]={previous.LABELS[0]:self.library["entries"][previous.LABELS[0]]}
        self.write()
        r,p=self.case()
        view=self.build(r,p)
        self.assertEqual([c["status"] for c in view["cards"]],
                         ["curated_education","reference_only","not_covered"])
        self.assertFalse(view["cards"][0]["comfort"])
        self.assertIn("context",view["cards"][1]["references"][0]["scope"])

    def test_emergency_topic_suppresses_comfort_everywhere(self):
        real=json.loads(education.LIBRARY.read_text(encoding="utf-8"))
        self.library["entries"][previous.LABELS[1]]=real["entries"]["Anaphylaxis"]
        self.write()
        r,p=self.case()
        view=self.build(r,p)
        self.assertEqual(view["cards"][1]["mode"],"emergency_reference")
        self.assertFalse(view["comfort_examples_visible"])
        self.assertFalse(view["cards"][0]["comfort"])

    def test_blocked_stage_even_with_ready_projection(self):
        r,p=self.case()
        for stage in ("blocked","abstained","question","unavailable"):
            invalid=deepcopy(r)
            invalid["state"]["stage"]=invalid["stage"]=stage
            self.assertEqual(self.build(invalid,p)["cards"],[])

    def test_warning_label(self):
        r,p=self.case()
        r["state"]["result"]["warning_labels"]=["warning"]
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_consent(self):
        r,p=self.case()
        self.assertEqual(self.build(r,p,False)["status"],"simulated_confirmation_required")

    def test_changed_record(self):
        r,p=self.case()
        r["state"]["result"]["prediction"]["candidates"][0]["score"]=.9
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_stale_projection(self):
        r,p=self.case()
        p["catalog_build_id"]="different"
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_wrong_scores(self):
        r,p=self.case()
        p["condition_information"][0]["model_score"]=0.01
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_swapped_candidates(self):
        r,p=self.case()
        p["condition_information"].reverse()
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_unsafe_catalog_link_no_partial_data(self):
        r,p=self.case()
        p["condition_information"][1]["information"][0]["groups"][0]["sources"][0]["url"]="javascript:alert(1)"
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_unsafe_library_link(self):
        self.library["entries"][previous.LABELS[0]]["sources"][0]["url"]="https://medlineplus.gov.evil.example/"
        self.write()
        r,p=self.case()
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_unknown_library_label(self):
        self.library["entries"]["unrecognized"]=self.library["entries"][previous.LABELS[0]]
        self.write()
        r,p=self.case()
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_missing_library(self):
        self.path.unlink()
        r,p=self.case()
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_broader_context_cannot_contain_comfort(self):
        self.library["entries"][previous.LABELS[0]]["scope"]="broader_background"
        self.write()
        r,p=self.case()
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_clinical_flag_rejected(self):
        r,p=self.case()
        p["clinical_care_content_approved"]=True
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_duplicate_json_key_rejected(self):
        self.path.write_text('{"phase":"19.2.2","phase":"19.2.2"}',encoding="utf-8")
        r,p=self.case()
        self.assertEqual(self.build(r,p)["cards"],[])

    def test_pdf_and_stale_pdf_guard(self):
        r,p=self.case()
        view=self.build(r,p)
        self.assertTrue(education.education_matches_record(r,view))
        pdf=report.create_research_pdf(r,education=view).getvalue()
        self.assertTrue(pdf.startswith(b"%PDF"))
        r["state"]["result"]["message"]="changed"
        self.assertFalse(education.education_matches_record(r,view))
        try:
            import pymupdf
        except ImportError:
            return
        with pymupdf.open(stream=pdf,filetype="pdf") as doc:
            text=" ".join(page.get_text() for page in doc)
        self.assertIn("Condition information and care education",text)
        self.assertIn("medlineplus.gov/gerd.html",text)

if __name__=="__main__":
    unittest.main()
