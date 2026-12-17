"""Synthetic integration tests using the real parser, context and packet validator.

No Flask, MySQL, ML runtime, embeddings, real patient input or network.
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
import tempfile
import types
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.offline_catalog import FLAGS, INTENTS, SCOPES, CatalogError

PACKAGE = "_phase1933_test_services"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PACKAGE] = pkg
try:
    service = importlib.import_module(PACKAGE + ".chatbot_answer_service")
    query = importlib.import_module(PACKAGE + ".chatbot_query_service")
    context = importlib.import_module(PACKAGE + ".chatbot_context_service")
finally:
    for key in list(sys.modules):
        if key == PACKAGE or key.startswith(PACKAGE + "."):
            del sys.modules[key]

H = "a" * 64
URL = "https://medlineplus.gov/anemia.html"


def empty_group():
    return dict(retrieval_status="insufficient_information",
                reason="no_pending_candidate_mapping", scoped_chunks=0,
                retrieved_chunks=0, sources=[])


def sample_source(name, scope):
    tier, decision = SCOPES[scope]
    core = dict(document_id="medlineplus:101", title="Fixture research reference",
                url=URL, source_attribution="Source: MedlinePlus, National Library of Medicine",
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
    def __init__(self, labels):
        self.calls = []
        self.meta = dict(phase="19.1", status="offline_research_catalog_ready",
            catalog_build_id="fixture_catalog", conditions=list(labels), intents=list(INTENTS),
            packet_count=245, backend="offline_json", identity={"fixture":"v1"},
            research_only=True, **{k: False for k in service.CATALOG_FALSE})
        self.fail_after = None
        self.mutate = None

    def describe(self):
        return deepcopy(self.meta)

    def build_packet(self, condition, *, intent, research_only, previews):
        self.calls.append((condition, intent, research_only, previews))
        if self.fail_after is not None and len(self.calls) >= self.fail_after:
            raise CatalogError("PRIVATE ERROR path")
        groups = {scope: empty_group() for scope in SCOPES}
        scope = ("specific-candidates" if condition in ("Anemia", "Pneumonia")
                 else "context-candidates" if condition in ("Bronchitis", "Cluster headache")
                 else None)
        if scope:
            groups[scope] = dict(retrieval_status="results_found_research_only", reason=None,
                scoped_chunks=1, retrieved_chunks=1, sources=[sample_source(condition, scope)])
        out = dict(phase="19.1", condition=condition, intent=intent,
                   identity=deepcopy(self.meta["identity"]),
                   status=("pending_specific_sources_for_review" if scope == "specific-candidates"
                           else "broader_context_sources_only" if scope else "insufficient_research_sources"),
                   source_groups=groups, treatment_recommendations=[],
                   score_type="cosine_similarity_not_clinical_confidence", **FLAGS)
        if self.mutate:
            self.mutate(out)
        return out


class AnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.terms = json.loads((ROOT / "datasets/custom/medical_terminology.json").read_text(encoding="utf-8-sig"))
        cls.rules = json.loads((ROOT / "datasets/custom/chatbot_query_rules.json").read_text(encoding="utf-8-sig"))
        cls.labels = list(cls.terms["condition_rules"])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.library = Path(self.temp.name) / "research_care_education.json"
        shutil.copyfile(ROOT / "datasets/custom/research_care_education.json", self.library)
        self.parser = query.ChatbotQueryService(self.labels, self.terms, self.rules,
                                               identity={"fixture": "v1"})
        self.ctx = context.ChatbotContextService(self.parser)
        self.catalog = FakeCatalog(self.labels)
        self.engine = service.ChatbotAnswerService(self.ctx, self.catalog, library_path=self.library)
        self.state = self.engine.new_context()
        self.identifier = self.state.conversation_id

    def turn(self, question, consent=True):
        out, updated = self.engine.process_turn(question, self.state,
                                conversation_id=self.identifier, confirmed_simulated_input=consent)
        self.state = updated
        for flag in ("clinical_use_permitted", "approved_for_patient_use",
                     "clinical_care_content_approved", "clinical_accuracy_measured",
                     "clinical_triage_performed", "diagnosis_performed", "emergency_clearance",
                     "medical_advice_generated", "model_invoked", "raw_query_saved"):
            self.assertIs(out[flag], False, flag)
        self.assertEqual(out["treatment_recommendations"], [])
        self.assertNotIn(self.identifier, json.dumps(out))
        return out

    def test_overview(self):
        out = self.turn("What is anemia?")
        self.assertEqual(out["status"], "educational_answer_ready")
        self.assertTrue(out["answer_available"])
        self.assertEqual(out["condition"], "Anemia")
        section = out["sections"][0]
        self.assertEqual(section["education_scope"], "specific")
        self.assertTrue(section["paragraphs"])
        self.assertTrue(section["education_sources"])
        self.assertEqual(section["reference_groups"][0]["scope"], "specific-candidates")
        self.assertEqual(self.catalog.calls, [("Anemia", "overview", True, False)])

    def test_followup(self):
        self.turn("Anemia")
        out = self.turn("How is it treated?")
        self.assertTrue(out["context_used"])
        self.assertEqual(out["sections"][0]["intent"], "care")
        self.assertEqual(out["sections"][0]["paragraphs"], [self.engine._library["entries"]["Anemia"]["care"]])

    def test_symptom_reference_only(self):
        self.turn("Anemia")
        out = self.turn("Symptoms?")
        self.assertEqual(out["status"], "research_references_ready")
        self.assertFalse(out["answer_available"])
        self.assertEqual(out["sections"][0]["paragraphs"], [])

    def test_causes_not_invented(self):
        out = self.turn("Causes of anemia")
        self.assertEqual(out["sections"][0]["status"], "reference_only")
        self.assertEqual(out["sections"][0]["education_sources"], [])

    def test_prevention_available(self):
        out = self.turn("Prevention of pneumonia")
        self.assertEqual(out["status"], "educational_answer_ready")
        self.assertEqual(out["sections"][0]["paragraphs"], self.engine._library["entries"]["Pneumonia"]["prevention"])

    def test_empty_prevention_not_invented(self):
        out = self.turn("Prevention of anemia")
        self.assertEqual(out["sections"][0]["status"], "reference_only")

    def test_broader_background(self):
        out = self.turn("Bronchitis")
        self.assertEqual(out["sections"][0]["education_scope"], "broader_background")
        self.assertEqual(out["sections"][0]["reference_groups"][0]["scope"], "context-candidates")

    def test_no_card_broader_reference(self):
        out = self.turn("Cluster headache")
        self.assertEqual(out["status"], "research_references_ready")
        self.assertEqual(out["sections"][0]["education_scope"], None)

    def test_missing_sources_and_card(self):
        out = self.turn("Myocarditis")
        self.assertEqual(out["status"], "insufficient_information")
        self.assertTrue(out["retrieval_performed"])
        self.assertFalse(out["answer_available"])

    def test_curated_text_independent_of_catalog_links(self):
        out = self.turn("Influenza")
        self.assertEqual(out["status"], "educational_answer_ready")
        self.assertEqual(out["sections"][0]["catalog_status"], "insufficient_research_sources")
        self.assertTrue(out["sections"][0]["education_sources"])

    def test_two_intents_partial(self):
        self.turn("Anemia")
        out = self.turn("What are its overview and symptoms?")
        self.assertEqual(out["status"], "partial_educational_answer")
        self.assertEqual([s["intent"] for s in out["sections"]], ["overview", "symptoms"])

    def test_warning_blocks_retrieval(self):
        self.turn("Anemia")
        n = len(self.catalog.calls)
        out = self.turn("I cannot breathe")
        self.assertEqual(out["status"], "safety_sensitive_phrase")
        self.assertEqual(out["sections"], [])
        self.assertFalse(out["retrieval_performed"])
        self.assertEqual(len(self.catalog.calls), n)
        self.assertIsNone(self.state.active_condition)

    def test_no_consent(self):
        out = self.turn("Anemia", consent=False)
        self.assertEqual(out["status"], "simulated_confirmation_required")
        self.assertEqual(self.catalog.calls, [])

    def test_medication_and_personal_request(self):
        for question in ("Which medicine should I take for anemia?", "Do I have anemia?"):
            with self.subTest(question=question):
                out = self.turn(question)
                self.assertFalse(out["retrieval_performed"])
                self.assertEqual(out["sections"], [])
        self.assertEqual(self.catalog.calls, [])

    def test_greetings_do_not_retrieve(self):
        out = self.turn("Hello")
        self.assertEqual(out["status"], "greeting")
        self.assertEqual(self.catalog.calls, [])

    def test_ambiguous_clears_topic(self):
        self.turn("Anemia")
        n = len(self.catalog.calls)
        self.assertEqual(self.turn("What is sinusitis?")["status"], "ambiguous_topic")
        self.assertEqual(self.turn("Symptoms?")["status"], "context_required")
        self.assertEqual(len(self.catalog.calls), n)

    def test_unknown_topic(self):
        out = self.turn("What is shingles?")
        self.assertEqual(out["status"], "unknown_topic")
        self.assertEqual(self.catalog.calls, [])

    def test_atomic_failure_second_packet(self):
        self.catalog.fail_after = 2
        out = self.turn("Overview and symptoms of anemia")
        self.assertEqual(out["status"], "knowledge_unavailable")
        self.assertEqual(out["sections"], [])
        self.assertIsNone(self.state.active_condition)
        self.assertNotIn("PRIVATE ERROR", json.dumps(out))
        self.assertEqual(len(self.catalog.calls), 2)

    def test_unsafe_catalog_url(self):
        self.catalog.mutate = lambda p: p["source_groups"]["specific-candidates"]["sources"][0].update(
            url="https://evil.example/")
        self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")

    def test_wrong_packet_intent(self):
        self.catalog.mutate = lambda p: p.update(intent="care")
        self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")

    def test_unapproved_flag(self):
        self.catalog.mutate = lambda p: p.update(approved_for_patient_use=True)
        self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")

    def test_stale_catalog(self):
        self.catalog.meta["catalog_build_id"] = "different"
        self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")
        self.assertEqual(self.catalog.calls, [])

    def test_changed_card_file(self):
        self.library.write_bytes(self.library.read_bytes() + b" ")
        self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")
        self.assertEqual(self.catalog.calls, [])

    def test_missing_library(self):
        self.library.unlink()
        self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")

    def test_tampered_plan_warning(self):
        original = self.ctx.process_turn
        def tampered(*args, **kwargs):
            out, state = original(*args, **kwargs)
            out["query_plan"]["warning_phrase_rule_ids"] = ["fixture"]
            return out, state
        with patch.object(self.ctx, "process_turn", side_effect=tampered):
            self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")
        self.assertEqual(self.catalog.calls, [])

    def test_tampered_plan_condition(self):
        original = self.ctx.process_turn
        def tampered(*args, **kwargs):
            out, state = original(*args, **kwargs)
            out["query_plan"]["requests"][0]["condition"] = "Pneumonia"
            return out, state
        with patch.object(self.ctx, "process_turn", side_effect=tampered):
            self.assertEqual(self.turn("Anemia")["status"], "knowledge_unavailable")
        self.assertEqual(self.catalog.calls, [])

    def test_cross_conversation(self):
        self.turn("Anemia")
        other = self.engine.new_context()
        n = len(self.catalog.calls)
        out, next_state = self.engine.process_turn("Symptoms?", self.state,
            conversation_id=other.conversation_id, confirmed_simulated_input=True)
        self.assertEqual(out["status"], "context_invalid")
        self.assertIsNone(next_state.active_condition)
        self.assertEqual(len(self.catalog.calls), n)

    def test_comfort_not_exposed(self):
        out = self.turn("General care for viral pharyngitis")
        self.assertTrue(out["answer_available"])
        self.assertNotIn(self.engine._library["entries"]["Viral pharyngitis"]["comfort"][0], json.dumps(out))

    def test_bootstrap_rejects_wrong_order(self):
        self.catalog.meta["conditions"].reverse()
        with self.assertRaises(service.AnswerConfigurationError):
            service.ChatbotAnswerService(self.ctx, self.catalog, library_path=self.library)

    def test_init_once(self):
        app = types.SimpleNamespace(extensions={
            "arogya_chatbot_context": self.ctx, "arogya_offline_medical_catalog": self.catalog})
        with patch.object(service, "create_chatbot_answer_service", return_value=self.engine):
            self.assertIs(service.init_chatbot_answer_service(app), self.engine)
            with self.assertRaises(service.AnswerConfigurationError):
                service.init_chatbot_answer_service(app)

    def test_no_raw_query_reflected(self):
        marker = "PRIVATE_FIXTURE_123"
        out = self.turn(marker)
        self.assertNotIn(marker, json.dumps(out))


if __name__ == "__main__":
    unittest.main()
