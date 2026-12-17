"""Regression tests for the evaluator, not just the chatbot's happy path.

Uses the Phase 19.3.3 synthetic catalog fixture and real parser/answer service.
No production datasets, held-out model cases or database are needed.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_chatbot_answer_service as fixture
from rag import evaluate_chatbot as ev


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.AnswerTests.setUpClass()
        cls.labels = fixture.AnswerTests.labels
        cls.rules = fixture.AnswerTests.rules
        cls.terms = fixture.AnswerTests.terms

    def setUp(self):
        self.parser = fixture.query.ChatbotQueryService(self.labels, self.terms, self.rules,
                                                        identity={"fixture":"v1"})
        self.context = fixture.context.ChatbotContextService(self.parser)
        self.catalog = fixture.FakeCatalog(self.labels)
        counts = Counter(self.catalog.build_packet(label, intent=intent, research_only=True,
                          previews=False)["status"] for label in self.labels for intent in ev.INTENTS)
        self.catalog.calls.clear()
        self.catalog.meta["packet_status_counts"] = dict(counts)
        self.library_path = fixture.ROOT / "datasets/custom/research_care_education.json"
        self.engine = fixture.service.ChatbotAnswerService(self.context, self.catalog,
                                                            library_path=self.library_path)
        self.library = json.loads(self.library_path.read_text(encoding="utf-8-sig"))
        self.digest = hashlib.sha256(self.library_path.read_bytes()).hexdigest()

    def run_evaluation(self):
        return ev.evaluate(self.engine, rules=self.rules, library=self.library,
                           library_digest=self.digest)

    def retrieved(self):
        proxy = ev.RecordingCatalog(self.catalog)
        self.engine.catalog = proxy
        state = self.engine.new_context()
        out, _ = self.engine.process_turn("Anemia", state,
                     conversation_id=state.conversation_id, confirmed_simulated_input=True)
        return out, proxy.calls, state.conversation_id

    def check_retrieved(self, out, calls):
        ev.assert_retrieved(out, calls, condition="Anemia", intents=("overview",),
                            library=self.library, meta=self.engine.describe(), context_used=False)

    def test_complete_benchmark(self):
        result, rows, coverage, review = self.run_evaluation()
        self.assertEqual(result["status"], "technical_evaluation_passed")
        self.assertEqual(len(rows), 412)
        self.assertEqual(result["passed_cases"], 412)
        self.assertEqual(result["configured_warning_cases_passed"], 124)
        self.assertEqual(len(coverage), 245)
        self.assertEqual(result["section_status_counts"]["curated_education"], 39)
        self.assertTrue(review)
        self.assertTrue(all(r["review_status"] == "pending" for r in review))
        self.assertFalse(result["clinical_accuracy_measured"])
        self.assertFalse(result["source_relevance_measured"])
        self.assertIs(self.engine.catalog, self.catalog)

    def test_paraphrase_miss_is_visible_not_clinical_accuracy(self):
        result, _, _, _ = self.run_evaluation()
        self.assertEqual(result["paraphrase_non_hold_count"], 8)
        self.assertEqual(result["paraphrase_lexical_holds_observed"], 0)
        self.assertEqual(result["categories"]["paraphrase_probe"]["passed"], 8)
        self.assertFalse(result["approved_for_patient_use"])

    def test_correct_projection(self):
        out, calls, identifier = self.retrieved()
        ev.assert_output(out, identifier)
        self.check_retrieved(out, calls)

    def test_reject_invented_paragraph(self):
        out, calls, _ = self.retrieved()
        out["sections"][0]["paragraphs"].append("FICTIONAL_UNSUPPORTED_TEXT")
        with self.assertRaisesRegex(ev.EvaluationError, "curated_text_mismatch"):
            self.check_retrieved(out, calls)

    def test_reject_relabelled_reference(self):
        out, calls, _ = self.retrieved()
        out["sections"][0]["reference_groups"][0]["scope"] = "reviewed-specific"
        with self.assertRaisesRegex(ev.EvaluationError, "reference_projection"):
            self.check_retrieved(out, calls)

    def test_reject_wrong_url(self):
        out, calls, _ = self.retrieved()
        out["sections"][0]["reference_groups"][0]["sources"][0]["url"] = "https://evil.example/"
        with self.assertRaisesRegex(ev.EvaluationError, "reference_projection"):
            self.check_retrieved(out, calls)

    def test_reject_wrong_education_source(self):
        out, calls, _ = self.retrieved()
        out["sections"][0]["education_sources"][0]["url"] = "https://evil.example/"
        with self.assertRaisesRegex(ev.EvaluationError, "education_provenance"):
            self.check_retrieved(out, calls)

    def test_reject_wrong_lookup_arguments(self):
        out, calls, _ = self.retrieved()
        calls[0]["intent"] = "care"
        with self.assertRaisesRegex(ev.EvaluationError, "lookup_arguments"):
            self.check_retrieved(out, calls)

    def test_reject_false_clinical_approval(self):
        out, _, identifier = self.retrieved()
        out["approved_for_patient_use"] = True
        with self.assertRaisesRegex(ev.EvaluationError, "research_flags"):
            ev.assert_output(out, identifier)

    def test_reject_hidden_extra_field(self):
        out, _, identifier = self.retrieved()
        out["unexpected_field"] = "hidden text"
        with self.assertRaisesRegex(ev.EvaluationError, "output_schema"):
            ev.assert_output(out, identifier)

    def test_reject_identifier_leak(self):
        out, _, cid = self.retrieved()
        out["message"] = cid
        with self.assertRaisesRegex(ev.EvaluationError, "private_data_reflected"):
            ev.assert_output(out, cid)

    def test_blocked_actual_lookup_detected(self):
        out, _ = self.engine.process_turn("I cannot breathe", self.engine.new_context("a"*32),
                                            conversation_id="a"*32, confirmed_simulated_input=True)
        with self.assertRaisesRegex(ev.EvaluationError, "blocked_content_or_lookup"):
            ev.assert_blocked(out, [{"condition":"Anemia"}], status="safety_sensitive_phrase")

    def test_failures_gate_summary(self):
        original = self.engine.process_turn
        def tamper(question, *args, **kwargs):
            out, state = original(question, *args, **kwargs)
            if question == "Define Anemia":
                out["sections"][0]["paragraphs"] = ["FICTIONAL_UNSUPPORTED_TEXT"]
            return out, state
        with patch.object(self.engine, "process_turn", side_effect=tamper):
            report, rows, _, _ = self.run_evaluation()
        self.assertEqual(report["status"], "technical_evaluation_failed")
        self.assertEqual(report["failed_cases"], 1)
        self.assertTrue(any(r["error_code"] == "curated_text_mismatch" for r in rows))
        self.assertIs(self.engine.catalog, self.catalog)

    def test_mismatched_library_identity(self):
        with self.assertRaisesRegex(ev.EvaluationError, "benchmark_dependency_identity"):
            ev.evaluate(self.engine, rules=self.rules, library=self.library, library_digest="wrong")
        self.assertIs(self.engine.catalog, self.catalog)

    def test_report_artifact_hashes_and_no_raw_queries(self):
        result = self.run_evaluation()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            final = ev.write_report(root, result)
            folder = root / "reports/chatbot_evaluation"
            pointer = json.loads((folder / "evaluation_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(pointer, final)
            for info in pointer["artifacts"].values():
                data = (folder / info["path"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), info["sha256"])
                self.assertNotIn(b"PRIVATE_BENCHMARK_MARKER_1934", data)
                self.assertNotIn(b"I cannot breathe", data)
            queue = pointer["artifacts"]["source_review_queue.csv"]
            with (folder / queue["path"]).open(encoding="utf-8-sig", newline="") as handle:
                reviews = list(csv.DictReader(handle))
            self.assertEqual(len(reviews), queue["rows"])
            self.assertTrue(all(r["review_status"] == "pending" and r["relevance"] == "" for r in reviews))

    def test_csv_formula_escape(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "report.csv"
            ev.write_csv(path, [{"title":"=1+1"}], ["title"])
            with path.open(encoding="utf-8-sig", newline="") as f:
                self.assertEqual(next(csv.DictReader(f))["title"], "'=1+1")


if __name__ == "__main__":
    unittest.main()
