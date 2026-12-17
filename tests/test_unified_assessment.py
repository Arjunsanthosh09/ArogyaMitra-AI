"""Phase 19.2 contract tests; synthetic data, real Phase 17/19.1 validation helpers.

Run: python -m unittest discover -s tests -p test_unified_assessment.py
No MySQL, Flask app factory, Torch, FAISS, or model files required.
"""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.offline_catalog import FLAGS, INTENTS, SCOPES, CatalogError

# Isolate the real relative service imports from the student's app factory.
PACKAGE = "_phase192_test_services"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PACKAGE] = pkg
try:
    flow = importlib.import_module(PACKAGE + ".research_assessment_flow")
    unified = importlib.import_module(PACKAGE + ".unified_assessment_service")
finally:
    for key in list(sys.modules):
        if key == PACKAGE or key.startswith(PACKAGE + "."):
            sys.modules.pop(key, None)

LABELS = ["Fixture condition A", "Fixture condition B", "Fixture condition C"] + [
    f"Fixture {i}" for i in range(46)]
H = "a" * 64
URL = "https://medlineplus.gov/anemia.html"


def empty_group():
    return dict(retrieval_status="insufficient_information", reason="no_pending_candidate_mapping",
                scoped_chunks=0, retrieved_chunks=0, sources=[])


def sample_source(name, scope):
    tier, decision = SCOPES[scope]
    core = dict(document_id="medlineplus:101", title="Fixture reference", url=URL,
                source_attribution="Source: MedlinePlus, National Library of Medicine",
                terms_url="https://medlineplus.gov/about/using/usingcontent/",
                document_text_sha256=H)
    citation = dict(core, source="medlineplus", chunk_id="chunk_fixture",
                    section_heading_at_start=None, char_start=0, char_end=12, text_sha256=H)
    return dict(core, snapshot_date="2026-01-01", source_file_sha256=H, mapping_scope=scope,
                best_cosine_similarity=0.8, approved_for_patient_use=False,
                clinical_equivalence_verified=False, mapping_links=[
                    dict(condition=name, candidate_id="fixture", tier=tier, decision=decision,
                         approved_for_patient_use=False, clinical_equivalence_verified=False)],
                retrieval_citations=[citation], matching_source_sections=[],
                section_status="no_matching_explicit_heading_in_retrieved_passages")


class FakeCatalog:
    def __init__(self):
        self.calls = []
        self.build_id = "fixture_catalog"
        self.labels = LABELS[:]
        self.fail_after = None
        self.mutate = None
        self.identity = {"fixture": "local"}
        self.describe_calls = 0

    def describe(self):
        self.describe_calls += 1
        return dict(phase="19.1", status="offline_research_catalog_ready", catalog_build_id=self.build_id,
                    conditions=self.labels[:], intents=list(INTENTS), identity=self.identity.copy(),
                    research_only=True, clinical_use_permitted=False, approved_for_patient_use=False)

    def build_packet(self, condition, *, intent, research_only, previews):
        self.calls.append((condition, intent, research_only, previews))
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise CatalogError("Fixture catalog became stale")
        groups = {scope: empty_group() for scope in SCOPES}
        scope = ("specific-candidates" if condition == LABELS[0]
                 else "context-candidates" if condition == LABELS[1] else None)
        if scope:
            groups[scope] = dict(retrieval_status="results_found_research_only", reason=None,
                scoped_chunks=1, retrieved_chunks=1, sources=[sample_source(condition, scope)])
        p = dict(phase="19.1", condition=condition, intent=intent, identity=self.identity.copy(),
                 status=("pending_specific_sources_for_review" if scope == "specific-candidates" else
                         "broader_context_sources_only" if scope else "insufficient_research_sources"),
                 source_groups=groups, treatment_recommendations=[],
                 score_type="cosine_similarity_not_clinical_confidence", **FLAGS)
        if self.mutate:
            self.mutate(p)
        return p


def ready():
    return dict(research_only=True, clinical_use_permitted=False,
                screening=dict(status="no_configured_warning_reported",
                               research_prediction_allowed=True, triggered_rules=[],
                               checklist_complete=True, research_only=True, clinical_use_permitted=False),
                status="research_assessment_ready", model_invoked=True,
                prediction=dict(status="research_rule_satisfied", research_only=True,
                    clinical_use_permitted=False, model_confidence=0.8, agreement_votes=6,
                    research_candidates=[dict(condition=n, model_score=s) for n,s in
                                         zip(LABELS, (0.8, 0.15, 0.05))]))


class FakeAdaptive:
    available = True

    def __init__(self):
        self.out = ready()
        self.calls = 0
        self.prediction = SimpleNamespace(loader=SimpleNamespace(
            ensure_loaded=lambda: SimpleNamespace(disease_names=LABELS[:])))

    def next_step(self, **kwargs):
        self.calls += 1
        if kwargs["simulated_input"] is not True or kwargs["confirmed"] is not True:
            raise AssertionError("Research flags missing")
        return deepcopy(self.out)


class UnifiedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "prediction_manifest.json"
        self.path.write_text(json.dumps(dict(schema_version=1, research_only=True,
            clinical_use_permitted=False, disease_names=LABELS)), encoding="utf-8")
        self.adapt = FakeAdaptive()
        self.catalog = FakeCatalog()
        self.service = unified.UnifiedAssessmentService(self.adapt, self.catalog, manifest_path=self.path)

    def advance(self):
        s = flow.start_state(35, "F", "fictional input")
        s.update(stage="question", text_reviewed=True, evidence_answers={"E_1":"yes"})
        before = deepcopy(s)
        result = self.service.advance(s, confirmed_simulated_input=True, finish=True)
        self.assertEqual(s, before)
        return result

    def record(self, state=None):
        s = self.advance() if state is None else state
        return dict(stage=s["stage"], state=s)

    def view(self, record=None):
        return self.service.result_for(record or self.record(), confirmed_simulated_input=True)

    def test_complete_source_navigation(self):
        r = self.record()
        self.assertEqual(r["stage"], "result")
        self.assertIn("unified_gate", r["state"])
        self.assertNotIn("text", r["state"])
        self.assertNotIn("evidence_answers", r["state"])
        before = deepcopy(r)
        calls = self.adapt.calls
        result = self.view(r)
        self.assertEqual(r, before)
        self.assertEqual(self.adapt.calls, calls)
        self.assertEqual(result["status"], "research_source_navigation_ready")
        self.assertEqual(result["packet_count"], 15)
        self.assertEqual(result["source_available_packets"], 10)
        self.assertEqual(len(self.catalog.calls), 15)
        self.assertTrue(all(c[2:] == (True, False) for c in self.catalog.calls))
        self.assertFalse(result["clinical_use_permitted"])
        self.assertEqual(result["treatment_recommendations"], [])
        self.assertEqual([c["condition"] for c in result["condition_information"]], LABELS[:3])
        self.assertEqual(result["condition_information"][1]["information"][0]["groups"][0]["scope"],
                         "context-candidates")
        self.assertEqual(result["condition_information"][2]["information"][0]["groups"], [])
        self.assertEqual(result["condition_information"][0]["information"][0]["groups"][0]["sources"][0]["url"], URL)

    def test_explicit_simulated_input_required(self):
        with self.assertRaises(ValueError):
            self.service.advance(flow.start_state(35, "F", ""), confirmed_simulated_input=False)
        self.assertEqual(self.adapt.calls, 0)
        self.assertEqual(self.service.result_for({}, confirmed_simulated_input=False)["status"],
                         "simulated_confirmation_required")

    def test_positive_warning_no_catalog(self):
        self.adapt.out.update(status="emergency_warning_reported", screening=dict(
            status="emergency_warning_reported", research_prediction_allowed=False,
            triggered_rules=[{"label":"Fixture warning"}]))
        r = self.record()
        self.assertEqual(r["stage"], "blocked")
        self.assertFalse(self.view(r)["condition_information"])
        self.assertEqual(self.catalog.calls, [])

    def test_incomplete_and_abstained_no_catalog(self):
        for status, stage, allowed in (("screening_incomplete", "screening", False),
                                       ("research_abstained", "abstained", True)):
            self.adapt.out = dict(ready(), status=status, prediction=None,
                                  screening=dict(status=status, research_prediction_allowed=allowed))
            r = self.record()
            self.assertEqual(r["stage"], stage)
            self.assertFalse(self.view(r)["condition_information"])
        self.assertEqual(self.catalog.calls, [])

    def test_inconsistent_screen(self):
        self.adapt.out["screening"]["status"] = "screening_incomplete"
        self.assertEqual(self.record()["stage"], "unavailable")

    def test_warning_overrides_contradictory_ready_status(self):
        self.adapt.out["screening"]["triggered_rules"] = [{"label":"Fixture warning"}]
        r = self.record()
        self.assertEqual(r["stage"], "blocked")
        self.assertFalse(self.view(r)["condition_information"])

    def test_reject_duplicate_candidates(self):
        self.adapt.out["prediction"]["research_candidates"][1]["condition"] = LABELS[0]
        self.assertEqual(self.record()["stage"], "unavailable")

    def test_reject_unknown_candidate(self):
        self.adapt.out["prediction"]["research_candidates"][1]["condition"] = "Unrecognized condition"
        self.assertEqual(self.record()["stage"], "unavailable")

    def test_legacy_results(self):
        r = self.record()
        r["state"].pop("unified_gate")
        self.assertEqual(self.view(r)["status"], "legacy_result_not_linked")
        self.assertEqual(self.catalog.calls, [])

    def test_changed_result_has_no_sources(self):
        r = self.record()
        r["state"]["result"]["prediction"]["candidates"][0]["score"] = 0.9
        self.assertEqual(self.view(r)["status"], "result_provenance_mismatch")
        self.assertEqual(self.catalog.calls, [])

    def test_stale_manifest_blocks(self):
        r = self.record()
        self.path.write_bytes(self.path.read_bytes() + b" ")
        self.assertEqual(self.record()["stage"], "unavailable")
        self.assertEqual(self.view(r)["status"], "result_provenance_mismatch")
        self.assertEqual(self.catalog.calls, [])

    def test_changed_catalog_build_no_sources(self):
        r = self.record()
        self.catalog.build_id = "changed"
        self.assertEqual(self.view(r)["status"], "catalog_scope_mismatch")
        self.assertEqual(self.catalog.calls, [])

    def test_atomic_failure_no_partial_sources(self):
        self.catalog.fail_after = 8
        out = self.view()
        self.assertEqual(out["status"], "source_catalog_unavailable")
        self.assertEqual(out["condition_information"], [])
        self.assertEqual(out["packet_count"], 0)

    def test_unsafe_url_no_sources(self):
        def mutate(packet):
            sources = packet["source_groups"]["specific-candidates"]["sources"]
            if sources:
                sources[0]["url"] = "javascript:alert(1)"
        self.catalog.mutate = mutate
        self.assertEqual(self.view()["status"], "source_catalog_unavailable")

    def test_terminal_state_cannot_advance(self):
        with self.assertRaises(ValueError):
            self.service.advance(self.advance(), confirmed_simulated_input=True)

    def test_initialization_flags_and_order(self):
        app = SimpleNamespace(config={}, extensions={}, logger=None)
        self.assertIsNone(unified.init_unified_assessment(app, manifest_path=self.path))
        app.config["RESEARCH_MEDICAL_CATALOG_ENABLED"] = True
        with self.assertRaises(RuntimeError):
            unified.init_unified_assessment(app, manifest_path=self.path)
        app.extensions.update(arogya_adaptive_questioning=self.adapt,
                              arogya_offline_medical_catalog=self.catalog)
        service = unified.init_unified_assessment(app, manifest_path=self.path)
        self.assertIs(app.extensions[unified.EXTENSION_KEY], service)
        with self.assertRaises(RuntimeError):
            unified.init_unified_assessment(app, manifest_path=self.path)
        self.catalog.labels.reverse()
        with self.assertRaises(RuntimeError):
            unified.UnifiedAssessmentService(self.adapt, self.catalog, manifest_path=self.path)


if __name__ == "__main__":
    unittest.main()
