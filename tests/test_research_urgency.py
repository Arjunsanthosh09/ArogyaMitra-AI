"""Phase 19.2.1 synthetic policy and integration tests.

Run: python -m unittest discover -s tests -p test_research_urgency.py -v
No live database, model files, real patients or external API.
"""
from __future__ import annotations

import importlib
import itertools
import json
import sys
import types
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import test_unified_assessment as previous

# Avoid executing the actual app factory.
PACKAGE = "_phase1921_test_services"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PACKAGE] = pkg
try:
    urgency = importlib.import_module(PACKAGE + ".research_urgency")
    report = importlib.import_module(PACKAGE + ".research_assessment_report")
finally:
    for key in list(sys.modules):
        if key == PACKAGE or key.startswith(PACKAGE + "."):
            sys.modules.pop(key, None)

LOW = dict(severity="mild", duration="under_day", progression="improving", risk="no")
CLEAR = "no_configured_warning_reported"


class FormFixture:
    def __init__(self, data):
        self.data = data

    def getlist(self, key):
        return self.data.get(key, [])


def classify(ctx=LOW, warning=CLEAR, accepted=True):
    return urgency.classify(ctx, warning_status=warning, accepted_result=accepted,
                            confirmed_simulated_input=True)


def screen():
    return dict(status=CLEAR, research_prediction_allowed=True, checklist_complete=True,
                triggered_rules=[], clinical_use_permitted=False, research_only=True)


def locked():
    result = dict(status="research_assessment_ready", warning_labels=[],
                  prediction=dict(candidates=[dict(condition="Fixture", score=.82)],
                                  source_model="fixture_model", agreement_votes=6, effects=[]))
    gate = dict(phase="19.2", warning_status=CLEAR, research_only=True,
                clinical_use_permitted=False, model_invoked=True,
                result_sha256=urgency._digest(result))
    return dict(stage="result", result=result, unified_gate=gate, progress={})


def finish(state=None, context=LOW, screen_data=None):
    previous_state = dict(stage="question", urgency_context=context,
                          screening=screen() if screen_data is None else screen_data)
    return urgency.finalize_transition(previous_state, locked() if state is None else state,
                                       confirmed_simulated_input=True)


def read(state):
    return urgency.terminal_urgency(state, confirmed_simulated_input=True)


class ResearchUrgencyTests(unittest.TestCase):
    def test_emergency_has_absolute_precedence(self):
        for ctx in (None, LOW, dict(LOW, severity="severe"), {"risk": "unknown"}):
            out = classify(ctx, "emergency_warning_reported", accepted=False)
            self.assertEqual(out["category"], "emergency")
            self.assertEqual(out["reason_codes"], ["WARNING_REPORTED"])

    def test_incomplete_checklist_cannot_classify_as_lower(self):
        for warning in (None, "", "screening_incomplete", "screening_unavailable"):
            self.assertEqual(classify(warning=warning)["category"], "insufficient_information")

    def test_simulated_consent_required(self):
        with self.assertRaises(ValueError):
            urgency.classify(LOW, warning_status=CLEAR, accepted_result=True)
        with self.assertRaises(ValueError):
            urgency.finalize_transition({}, locked())
        with self.assertRaises(ValueError):
            urgency.terminal_urgency(locked())

    def test_explicit_mild_demonstration_pattern(self):
        out = classify()
        self.assertEqual(out["category"], "lower_urgency")
        self.assertFalse(out["clinical_clearance"])
        self.assertFalse(out["clinical_use_permitted"])
        self.assertFalse(out["clinical_validation_performed"])
        self.assertEqual(out["treatment_recommendations"], [])
        self.assertIn("not clinically validated", out["limitation"])

    def test_severity(self):
        for value in ("moderate", "severe"):
            out = classify(dict(LOW, severity=value))
            self.assertEqual(out["category"], "doctor_consultation")
            self.assertIn("SEVERITY_ESCALATION", out["reason_codes"])

    def test_duration(self):
        for value in ("one_to_seven_days", "over_seven_days", "recurrent"):
            out = classify(dict(LOW, duration=value))
            self.assertEqual(out["category"], "doctor_consultation")
            self.assertIn("DURATION_ESCALATION", out["reason_codes"])

    def test_progression(self):
        for value in ("unchanged", "worsening"):
            out = classify(dict(LOW, progression=value))
            self.assertEqual(out["category"], "doctor_consultation")
            self.assertIn("PROGRESSION_ESCALATION", out["reason_codes"])

    def test_risk(self):
        out = classify(dict(LOW, risk="yes"))
        self.assertEqual(out["category"], "doctor_consultation")
        self.assertIn("RISK_ESCALATION", out["reason_codes"])

    def test_explains_all_escalation_factors(self):
        out = classify(dict(severity="severe", duration="recurrent", progression="worsening", risk="yes"))
        self.assertEqual(set(out["reason_codes"]), urgency.ESCALATION)

    def test_missing_unknown_invalid_never_low(self):
        for field in LOW:
            for val in (None, "", "unknown", "fake value", True, ["mild"]):
                out = classify(dict(LOW, **{field: val}))
                self.assertEqual(out["category"], "insufficient_information")
                self.assertIn("MISSING_" + field.upper(), out["reason_codes"])
            ctx = dict(LOW)
            del ctx[field]
            self.assertEqual(classify(ctx)["category"], "insufficient_information")

    def test_form_singletons_only_no_surprise_fields(self):
        data = {"urgency__" + k:[v] for k,v in LOW.items()}
        data["urgency__severity"] = ["mild", "severe"]
        data["category"] = ["lower_urgency"]
        data["urgency__progression"] = ["script"]
        ctx = urgency.parse_context(FormFixture(data))
        self.assertEqual(ctx["severity"], "unknown")
        self.assertEqual(ctx["progression"], "unknown")
        self.assertEqual(set(ctx), set(LOW))
        self.assertEqual(classify(ctx)["category"], "insufficient_information")

    def test_blank_form_all_unknown(self):
        self.assertEqual(urgency.parse_context(FormFixture({})),
                         {k:"unknown" for k in LOW})

    def test_abstention_never_lower(self):
        self.assertEqual(classify(accepted=False)["category"], "insufficient_information")
        self.assertEqual(classify(dict(LOW, risk="yes"), accepted=False)["category"],
                         "doctor_consultation")

    def test_all_enum_combinations(self):
        # Exhaustively enumerate the complete input space (240 synthetic cases).
        keys = list(urgency.OPTIONS)
        count = 0
        for values in itertools.product(*(sorted(urgency.OPTIONS[k]) for k in keys)):
            context = dict(zip(keys, values))
            out = classify(context)
            if "unknown" in values:
                self.assertEqual(out["category"], "insufficient_information")
            elif context == LOW:
                self.assertEqual(out["category"], "lower_urgency")
            else:
                self.assertEqual(out["category"], "doctor_consultation")
            self.assertFalse(out["clinical_use_permitted"])
            count += 1
        self.assertEqual(count, 4 * 5 * 4 * 3)

    def test_finalization_preserves_model_result_and_removes_context(self):
        state = locked()
        before = deepcopy(state)
        out = finish(state)
        self.assertEqual(state, before)
        self.assertEqual(out["result"], state["result"])
        self.assertEqual(out["unified_gate"], state["unified_gate"])
        self.assertNotIn("urgency_context", out)
        self.assertNotIn("urgency_context", out["urgency_summary"])
        self.assertEqual(read(out)["category"], "lower_urgency")

    def test_active_case_not_terminal(self):
        state = dict(stage="question", urgency_context=LOW)
        out = urgency.finalize_transition(state, state, confirmed_simulated_input=True)
        self.assertNotIn("urgency_summary", out)
        self.assertEqual(out["urgency_context"], LOW)
        self.assertIsNone(read(out))

    def test_legacy_result_is_not_upgraded(self):
        state = locked()
        del state["unified_gate"]
        self.assertEqual(read(state)["category"], "insufficient_information")
        self.assertEqual(read(finish(state))["category"], "insufficient_information")

    def test_legacy_warning_is_still_emergency(self):
        state = dict(stage="blocked", result=dict(status="emergency_warning_reported", prediction=None))
        self.assertEqual(read(state)["category"], "emergency")
        self.assertEqual(read(finish(state))["category"], "emergency")

    def test_summary_tamper_fails_closed(self):
        state = finish(context=dict(LOW, risk="yes"))
        state["urgency_summary"]["category"] = "lower_urgency"
        self.assertEqual(read(state)["category"], "insufficient_information")

    def test_result_change_fails_closed(self):
        state = finish()
        state["result"]["prediction"]["candidates"][0]["score"] = .99
        self.assertEqual(read(state)["category"], "insufficient_information")

    def test_policy_version_change_fails_closed(self):
        state = finish()
        state["urgency_summary"]["policy_version"] = "old"
        self.assertEqual(read(state)["category"], "insufficient_information")

    def test_unavailable_and_unverified_abstention(self):
        for s, status in (("unavailable", "model_unavailable"), ("abstained", "research_abstained")):
            state = dict(stage=s, result=dict(status=status, prediction=None))
            self.assertEqual(read(finish(state, screen_data={}))["category"], "insufficient_information")

    def test_abstention_supported_escalation(self):
        state = dict(stage="abstained", result=dict(status="research_abstained", prediction=None))
        self.assertEqual(read(finish(state, context=dict(LOW, risk="yes")))["category"],
                         "doctor_consultation")
        self.assertEqual(read(finish(state))["category"], "insufficient_information")

    def test_model_score_not_used_for_classification(self):
        state = locked()
        state["result"]["prediction"]["candidates"][0]["score"] = .01
        state["unified_gate"]["result_sha256"] = urgency._digest(state["result"])
        self.assertEqual(read(finish(state))["category"], read(finish())["category"])

    def test_pdf_generation(self):
        state = finish()
        pdf = report.create_research_pdf(dict(state=state, case_id="test-urgency", created_at="Demo"))
        self.assertTrue(pdf.getvalue().startswith(b"%PDF"))

    def test_phase_19_2_real_adapter_unchanged(self):
        # Run the existing real service against its synthetic offline catalog
        # and predictor; verify the new sidecar doesn't break result provenance.
        case = previous.UnifiedTests("test_complete_source_navigation")
        case.setUp()
        try:
            accepted = case.advance()
            out = urgency.finalize_transition(dict(urgency_context=LOW, screening=screen()),
                                              accepted, confirmed_simulated_input=True)
            self.assertEqual(read(out)["category"], "lower_urgency")
            response = case.service.result_for(dict(stage=out["stage"], state=out),
                                               confirmed_simulated_input=True)
            self.assertEqual(response["status"], "research_source_navigation_ready")
            self.assertEqual(response["packet_count"], 15)
            self.assertEqual(response["treatment_recommendations"], [])
            # Round trip through the same JSON representation as the case store.
            self.assertEqual(read(json.loads(json.dumps(out)))["category"], "lower_urgency")
        finally:
            case.doCleanups()


if __name__ == "__main__":
    unittest.main()
