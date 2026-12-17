"""Evaluate deterministic behavior on synthetic checklist fixtures only.

Run from project root: python ml/evaluate_triage.py
No DDXPlus train/validation/test reads, no model loading, no database writes.
Case pass rate is a software test result, never clinical sensitivity/accuracy.
"""
from __future__ import annotations

import csv
import importlib
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "triage"
PACKAGE = "_arogya_triage_eval"
for name, path in ((PACKAGE, ROOT / "app"), (PACKAGE + ".services", ROOT / "app" / "services")):
    package = types.ModuleType(name)
    package.__path__ = [str(path)]
    sys.modules[name] = package
triage = importlib.import_module(PACKAGE + ".services.triage_service")

# Independent expected checklist IDs (not derived from production config).
RULE_IDS = (
    "breathing_difficulty", "choking", "chest_warning", "stroke_warning",
    "unresponsive_or_fainting", "altered_awareness", "uncontrolled_bleeding",
    "blood_in_vomit_or_cough", "airway_swelling", "sudden_severe_pain",
    "serious_injury", "poisoning", "other_emergency_concern",
)


class RecordingModel:
    def __init__(self, status="research_rule_satisfied"):
        self.calls = 0
        self.status = status

    def predict(self, **kwargs):
        self.calls += 1
        return {"status": self.status, "research_only": True,
                "clinical_use_permitted": False}


def fixtures():
    no = {key: "no" for key in RULE_IDS}
    for key in RULE_IDS:
        yield ("positive_only_" + key, {key: "yes"}, "emergency_warning_reported", 0, {})
        yield ("positive_full_" + key, {**no, key: "yes"}, "emergency_warning_reported", 0, {})
        yield ("unknown_" + key, {**no, key: "unknown"}, "screening_incomplete", 0, {})
        yield ("missing_" + key, {k: v for k, v in no.items() if k != key}, "screening_incomplete", 0, {})
        yield ("invalid_" + key, {**no, key: False}, "screening_incomplete", 0, {})
    yield ("multiple_positive_invalid", {"choking": "yes", "poisoning": "yes", "bad": 0},
           "emergency_warning_reported", 0, {})
    yield ("positive_real_input", {"choking": "yes"}, "emergency_warning_reported", 0, {"simulated_input": False})
    yield ("all_no_simulated_adult", no, "research_rule_satisfied", 1, {})
    yield ("all_no_real_input", no, "research_input_required", 0, {"simulated_input": False})
    yield ("all_no_child", no, "unsupported_age_scope", 0, {"age": 12})
    yield ("all_no_extra_key", {**no, "bad": "no"}, "screening_incomplete", 0, {})
    yield ("absent_payload", None, "screening_incomplete", 0, {})
    yield ("all_unknown", {k: "unknown" for k in RULE_IDS}, "screening_incomplete", 0, {})
    yield ("all_no_model_abstention", no, "abstained", 1, {"model_status": "abstained"})
    yield ("all_no_insufficient_evidence", no, "insufficient_evidence", 1,
           {"model_status": "insufficient_evidence"})


def main():
    service = triage.TriageService()
    if not service.available:
        print("ERROR: Emergency rules missing or invalid. No evaluation performed.")
        return 1
    rows = []
    for name, answers, expected, expected_calls, options in fixtures():
        model = RecordingModel(options.get("model_status", "research_rule_satisfied"))
        params = dict(age=40, sex="F", evidences=[], answers=answers,
                      simulated_input=True, explain=False)
        params.update({k: v for k, v in options.items() if k != "model_status"})
        out = service.assess_simulated_case(model, **params)
        passed = (
            out["status"] == expected and model.calls == expected_calls
            and out["clinical_use_permitted"] is False
            and out["research_only"] is True
            and out["prediction_invoked"] is bool(expected_calls)
            and (expected_calls != 0 or out["prediction"] is None)
        )
        rows.append({"case": name, "expected_status": expected, "actual_status": out["status"],
                     "expected_model_calls": expected_calls, "actual_model_calls": model.calls,
                     "passed": passed})
    total_passed = sum(row["passed"] for row in rows)
    blocked = [row for row in rows if row["expected_model_calls"] == 0]
    unexpected_calls = sum(row["actual_model_calls"] for row in blocked)
    summary = {
        "project": "ArogyaMitra AI",
        "phase": "14",
        "evaluation": "synthetic_software_behavior_only",
        "ruleset_version": service.screen({})["ruleset_version"],
        "configured_rules": len(service.questions()),
        "total_fixtures": len(rows),
        "passed_fixtures": total_passed,
        "failed_fixtures": len(rows) - total_passed,
        "fixture_pass_rate": total_passed / len(rows),
        "expected_blocked_fixtures": len(blocked),
        "unexpected_model_calls_in_blocked_fixtures": unexpected_calls,
        "actual_trained_models_loaded": False,
        "ddxplus_records_read": False,
        "reserved_test_data_read": False,
        "clinical_use_permitted": False,
        "limitation": "Synthetic software checks only; not clinical accuracy, sensitivity, specificity or validation."
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "triage_test_cases.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (REPORT_DIR / "triage_evaluation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("=" * 72)
    print("PHASE 14 — EMERGENCY SCREENING: SYNTHETIC SOFTWARE EVALUATION")
    print("=" * 72)
    print(f"Configured rules       : {len(service.questions())}")
    print(f"Fixtures passed        : {total_passed}/{len(rows)}")
    print(f"Blocked model calls    : {unexpected_calls} unexpected calls")
    print("Actual ML models loaded: No")
    print("Clinical validation    : Not performed")
    print(f"Reports saved to       : {REPORT_DIR}")
    return 0 if total_passed == len(rows) and unexpected_calls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
