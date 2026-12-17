"""Offline tests: python -m unittest discover -s tests -p test_triage.py

Load the service package without executing app/__init__.py or connecting to MySQL.
"""
from __future__ import annotations

import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_arogya_triage_tests"
for name, path in ((PACKAGE, ROOT / "app"), (PACKAGE + ".services", ROOT / "app" / "services")):
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package
engine = importlib.import_module(PACKAGE + ".services.red_flag_engine")
triage = importlib.import_module(PACKAGE + ".services.triage_service")


class FakePrediction:
    def __init__(self, status="research_rule_satisfied"):
        self.calls = []
        self.status = status

    def predict(self, **kwargs):
        self.calls.append(kwargs)
        return {
            "status": self.status,
            "clinical_use_permitted": False,
            "research_only": True,
            "emergency_screening_performed": False,
            "research_candidates": [{"condition": "Synthetic example", "model_score": 0.99}],
        }


class BrokenPrediction:
    def predict(self, **kwargs):
        raise RuntimeError("Simulated model failure")


class DuplicateForm(dict):
    """Minimal MultiDict-like test double (no Werkzeug dependency)."""
    def getlist(self, key):
        return self[key] if isinstance(self[key], list) else [self[key]]


class TriageTests(unittest.TestCase):
    def setUp(self):
        self.service = triage.TriageService()
        self.assertTrue(self.service.available)
        self.no = {key: "no" for key in engine.EXPECTED_IDS}
        self.model = FakePrediction()

    def assess(self, answers, *, model=None, **overrides):
        kwargs = dict(age=40, sex="F", evidences=["E_1"], answers=answers,
                      simulated_input=True, explain=False)
        kwargs.update(overrides)
        return self.service.assess_simulated_case(
            self.model if model is None else model, **kwargs
        )

    def blocked(self, out, status):
        self.assertEqual(out["status"], status)
        self.assertIsNone(out["prediction"])
        self.assertFalse(out["prediction_invoked"])
        self.assertFalse(out["clinical_use_permitted"])
        self.assertEqual(self.model.calls, [])

    def test_catalog_and_sources(self):
        self.assertEqual([q["id"] for q in self.service.questions()], list(engine.EXPECTED_IDS))
        self.assertEqual(len(self.service.questions()), 13)
        for key in engine.EXPECTED_IDS:
            out = self.service.screen({key: "yes"})
            self.assertTrue(out["triggered_rules"][0]["sources"][0]["url"].startswith("https://"))

    def test_each_positive_overrides_missing_answers(self):
        for key in engine.EXPECTED_IDS:
            with self.subTest(key=key):
                out = self.assess({key: "yes"})
                self.blocked(out, "emergency_warning_reported")
                self.assertEqual(out["screening"]["triggered_rules"][0]["id"], key)
                self.assertFalse(out["screening"]["checklist_complete"])
                self.assertIn("112", out["action"])

    def test_multiple_flags(self):
        out = self.assess({"choking": "yes", "poisoning": "yes"})
        self.blocked(out, "emergency_warning_reported")
        self.assertEqual(len(out["screening"]["triggered_rules"]), 2)

    def test_positive_overrides_invalid_and_unknown(self):
        out = self.assess({**self.no, "choking": "yes", "chest_warning": "unknown",
                           "poisoning": False, "unexpected": "no"})
        self.blocked(out, "emergency_warning_reported")

    def test_emergency_detected_even_outside_scope(self):
        out = self.assess({"choking": "yes"}, simulated_input=False, age=7)
        self.blocked(out, "emergency_warning_reported")

    def test_missing(self):
        for key in engine.EXPECTED_IDS:
            with self.subTest(key=key):
                answers = dict(self.no)
                del answers[key]
                self.blocked(self.assess(answers), "screening_incomplete")

    def test_unknown(self):
        for key in engine.EXPECTED_IDS:
            with self.subTest(key=key):
                self.blocked(self.assess({**self.no, key: "unknown"}), "screening_incomplete")

    def test_malformed_payloads(self):
        for answers in (None, [], "no", False, 1, {}, {"bad_field": "yes"}):
            with self.subTest(answers=answers):
                self.blocked(self.assess(answers), "screening_incomplete")

    def test_invalid_answer_values_not_coerced(self):
        for value in (None, False, True, 0, 1, "NO", "", " no ", [], ["no"], {}):
            with self.subTest(value=value):
                self.blocked(self.assess({**self.no, "choking": value}), "screening_incomplete")

    def test_unexpected_extra_key(self):
        self.blocked(self.assess({**self.no, "unexpected": "no"}), "screening_incomplete")

    def test_duplicate_form_no_blocks(self):
        form = DuplicateForm({**self.no, "choking": ["no", "no"]})
        self.blocked(self.assess(form), "screening_incomplete")

    def test_duplicate_form_positive_overrides(self):
        form = DuplicateForm({**self.no, "choking": ["no", "yes"]})
        self.blocked(self.assess(form), "emergency_warning_reported")

    def test_all_no_does_not_mean_safe(self):
        out = self.service.screen(self.no)
        self.assertEqual(out["status"], "no_configured_warning_reported")
        self.assertTrue(out["checklist_complete"])
        self.assertFalse(out["clinical_use_permitted"])
        self.assertIn("does not exclude emergencies", out["message"])

    def test_real_input_blocked(self):
        for flag in (False, None, 1, "true"):
            with self.subTest(flag=flag):
                self.blocked(self.assess(self.no, simulated_input=flag), "research_input_required")

    def test_age_scope(self):
        for age in (17, 110, True, "40", 40.0, None):
            with self.subTest(age=age):
                self.blocked(self.assess(self.no, age=age), "unsupported_age_scope")

    def test_invalid_explain(self):
        self.blocked(self.assess(self.no, explain="yes"), "unsupported_input")

    def test_valid_calls_model_once(self):
        out = self.assess(self.no, explain=True)
        self.assertEqual(out["status"], "research_rule_satisfied")
        self.assertEqual(len(self.model.calls), 1)
        self.assertTrue(out["prediction_invoked"])
        self.assertEqual(self.model.calls[0], {
            "age": 40, "sex": "F", "evidences": ["E_1"], "simulated_input": True, "explain": True,
        })
        self.assertFalse(out["clinical_use_permitted"])
        self.assertEqual(out["screening"]["status"], "no_configured_warning_reported")

    def test_abstentions_never_leak_candidates(self):
        for status in ("abstained", "insufficient_evidence", "unsupported_input", "model_unavailable"):
            with self.subTest(status=status):
                out = self.assess(self.no, model=FakePrediction(status))
                self.assertEqual(out["status"], status)
                self.assertNotIn("research_candidates", out["prediction"])

    def test_model_failure(self):
        out = self.assess(self.no, model=BrokenPrediction())
        self.assertEqual(out["status"], "prediction_unavailable")
        self.assertIsNone(out["prediction"])

    def test_missing_model(self):
        self.blocked(self.assess(self.no, model=object()), "prediction_unavailable")

    def test_missing_catalog_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            service = triage.TriageService(Path(folder) / "missing.json")
            self.assertFalse(service.available)
            result = service.assess_simulated_case(
                self.model, age=40, sex="F", evidences=[], answers=self.no, simulated_input=True)
            self.blocked(result, "screening_unavailable")

    def test_corrupt_or_incomplete_catalog(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rules.json"
            config = engine.load_rules()
            config["rules"].pop()
            for raw in (json.dumps(config), "{", '{"schema_version":1,"schema_version":1}'):
                path.write_text(raw, encoding="utf-8")
                self.assertFalse(triage.TriageService(path).available)

    def test_registration(self):
        app = types.SimpleNamespace(config={}, extensions={})
        first = triage.init_triage_service(app)
        self.assertIs(first, triage.init_triage_service(app))
        self.assertTrue(first.available)


if __name__ == "__main__":
    unittest.main()
