"""Verify the actual local Flask runtime using only simulated validation cases.

No test split, patient records, history writes or model changes.
Run from the project root in env1: python ml/smoke_unified_assessment.py
"""
from __future__ import annotations

import ast
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import create_app
from app.services.research_assessment_flow import start_state


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def compatible_rows(adapt):
    questions = {q["id"]: q for q in adapt.extractor.catalog()}
    with (ROOT / "datasets/ddxplus/release_validate_patients.csv").open(
            encoding="utf-8-sig", newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= 200:
                break
            age, sex = int(row["AGE"]), row["SEX"]
            if not 18 <= age <= 109 or sex not in ("M", "F"):
                continue
            tokens = set(ast.literal_eval(row["EVIDENCES"]))
            groups = defaultdict(list)
            for t in sorted(tokens):
                eid, sep, value = t.partition("_@_")
                groups[eid].append(value if sep else "yes")
            if not 5 <= len(groups) <= 25:
                continue
            answers = {}
            for eid, values in groups.items():
                q = questions.get(eid)
                if q is None:
                    break
                if q["type"] in ("B", "C") and len(values) == 1:
                    answers[eid] = values[0]
                elif q["type"] == "M":
                    answers[eid] = values
                else:
                    break
            if len(answers) != len(groups):
                continue
            verified = adapt.extractor.confirm_evidence(answers, simulated_input=True, confirmed=True)
            if (verified["status"] == "confirmed_research_evidence" and
                    set(verified["evidence_tokens"]) == tokens):
                yield i, age, sex, answers


def draft(age, sex, checklist, answers):
    state = start_state(age, sex, "")
    state.update(stage="question", emergency_answers=dict(checklist),
                 evidence_answers=dict(answers), text_reviewed=True)
    return state


def record(state):
    return dict(stage=state["stage"], state=state)


def main():
    app = create_app()
    with app.app_context():
        service = app.extensions["arogya_unified_assessment"]
        adapt = service.adaptive
        # Fictional checklist, not inferred from absence in dataset rows.
        checklist = {q["id"]: "no" for q in adapt.triage.questions()}
        check(bool(checklist), "No configured checklist")
        positive = dict(checklist)
        positive[next(iter(positive))] = "yes"
        warned = service.advance(draft(35, "F", positive, {}), confirmed_simulated_input=True, finish=True)
        check(warned["stage"] == "blocked", "Positive warning did not block")
        incomplete = service.advance(draft(35, "F", {}, {}), confirmed_simulated_input=True, finish=True)
        check(incomplete["stage"] == "screening", "Incomplete checklist did not block")
        sparse = service.advance(draft(35, "F", checklist, {}), confirmed_simulated_input=True, finish=True)
        check(sparse["stage"] == "abstained", "Insufficient evidence did not abstain")
        for state in (warned, incomplete, sparse):
            view = service.result_for(record(state), confirmed_simulated_input=True)
            check(not view["condition_information"], "Unaccepted case exposed sources")
        attempts = 0
        result_view, selected_index = None, None
        for i, age, sex, answers in compatible_rows(adapt):
            if attempts >= 12:
                break
            attempts += 1
            state = service.advance(draft(age, sex, checklist, answers),
                                    confirmed_simulated_input=True, finish=True)
            check(state["stage"] in ("result", "abstained"), "Unexpected validation workflow status")
            if state["stage"] == "result":
                result_view = service.result_for(record(state), confirmed_simulated_input=True)
                check(result_view["status"] == "research_source_navigation_ready", result_view["status"])
                check(result_view["packet_count"] == len(state["result"]["prediction"]["candidates"]) * 5,
                      "Wrong source-packet count")
                check("text" not in state and "evidence_answers" not in state, "Raw answers retained")
                check(result_view["clinical_use_permitted"] is False
                      and result_view["treatment_recommendations"] == [], "Research safety flags failed")
                selected_index = i
                break
        check(attempts > 0, "No compatible simulated validation rows found")
        summary = dict(project="ArogyaMitra AI", phase="19.2",
            status="technical_smoke_passed" if result_view is not None else "accepted_path_not_exercised",
            validation_cases_attempted=attempts, accepted_path_exercised=result_view is not None,
            selected_validation_row_index=selected_index,
            catalog_build_id=service.catalog_build_id, class_count=len(service.labels),
            warning_block_check="passed", incomplete_checklist_check="passed",
            insufficient_evidence_check="passed", blocked_source_check="passed",
            reference_packet_count=result_view["packet_count"] if result_view else 0,
            source_available_packets=result_view["source_available_packets"] if result_view else 0,
            fictional_checklist=True, clinical_use_permitted=False, clinical_accuracy_measured=False,
            reserved_test_rows_read=False, model_retraining_performed=False, history_written=False,
            limitation="Smoke test of simulated validation cases only, not a diagnostic accuracy benchmark.")
        report = ROOT / "reports/unified_assessment/smoke_summary.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved:", report)


if __name__ == "__main__":
    main()
