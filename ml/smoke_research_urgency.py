"""Phase 19.2.1 technical smoke check using the actual Phase 19.2 runtime.

Run in env1 from the ArogyaMitra project root. Only fictional checklist
answers and compatible validation rows; no reserved test rows/history writes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app import create_app
from app.services.research_urgency import (
    POLICY_VERSION, finalize_transition, terminal_urgency
)
from app.services.research_assessment_report import create_research_pdf
from ml.smoke_unified_assessment import compatible_rows, check, draft, record


LOW = dict(severity="mild", duration="under_day", progression="improving", risk="no")
ELEVATED = dict(LOW, severity="moderate", progression="worsening", risk="yes")


def main():
    app = create_app()
    with app.app_context():
        # Compile the installed Jinja template and verify existing route methods.
        app.jinja_env.get_template("assessment/research_assessment.html")
        for endpoint in ("research_assessment.case", "research_assessment.screen",
                         "research_assessment.report"):
            check(endpoint in app.view_functions, "Missing route: " + endpoint)
        service = app.extensions["arogya_unified_assessment"]
        adapt = service.adaptive
        checklist = {q["id"]: "no" for q in adapt.triage.questions()}
        check(bool(checklist), "No configured warning questions")
        no_warning = adapt.triage.screen(checklist)

        def make_draft(age, sex, flags, answers, context):
            s = draft(age, sex, flags, answers)
            s["urgency_context"] = dict(context)
            s["screening"] = adapt.triage.screen(flags)
            return s

        def finalize(s, terminal, category):
            before = json.dumps(terminal, sort_keys=True, ensure_ascii=False)
            finished = finalize_transition(s, terminal, confirmed_simulated_input=True)
            output = terminal_urgency(finished, confirmed_simulated_input=True)
            check(output["category"] == category, "Unexpected category: " + output["category"])
            check(output["clinical_use_permitted"] is False and not output["clinical_clearance"]
                  and not output["treatment_recommendations"], "Safety flags incorrect")
            check("urgency_context" not in finished, "Temporary context was retained")
            check(json.dumps(terminal, sort_keys=True, ensure_ascii=False) == before, "Terminal mutated")
            return finished

        # Warning overrides even a mild, improving fictional context.
        positive = dict(checklist)
        positive[next(iter(positive))] = "yes"
        s = make_draft(35, "F", positive, {}, LOW)
        blocked = service.advance(s, confirmed_simulated_input=True, finish=True)
        check(blocked["stage"] == "blocked" and blocked["result"]["prediction"] is None,
              "Positive warning did not block")
        finalize(s, blocked, "emergency")

        # A missing checklist must never be converted into a completed assessment.
        s = make_draft(35, "F", {}, {}, LOW)
        incomplete = service.advance(s, confirmed_simulated_input=True, finish=True)
        check(incomplete["stage"] == "screening", "Incomplete checklist did not block")
        check(terminal_urgency(incomplete, confirmed_simulated_input=True) is None,
              "Incomplete screen exposed a final category")

        # A model that abstains cannot authorize a lower-urgency demo label.
        s = make_draft(35, "F", checklist, {}, LOW)
        sparse = service.advance(s, confirmed_simulated_input=True, finish=True)
        check(sparse["stage"] == "abstained", "Insufficient evidence did not abstain")
        finalize(s, sparse, "insufficient_information")
        finalize(dict(s, urgency_context=ELEVATED), sparse, "doctor_consultation")

        attempts = 0
        accepted = None
        selected = None
        for i, age, sex, answers in compatible_rows(adapt):
            if attempts >= 12:
                break
            attempts += 1
            s = make_draft(age, sex, checklist, answers, LOW)
            terminal = service.advance(s, confirmed_simulated_input=True, finish=True)
            check(terminal["stage"] in ("result", "abstained"), "Unexpected validation workflow status")
            if terminal["stage"] == "result":
                accepted, selected = terminal, i
                break
        check(attempts > 0, "No compatible validation rows found")

        reference_ok = None
        pdf_ok = None
        if accepted is not None:
            # Use exactly the same accepted result with different EXPLICIT
            # fictional contexts. This checks independence from model scores.
            prior = {"screening": no_warning, "urgency_context": LOW}
            lower = finalize(prior, accepted, "lower_urgency")
            finalize(dict(prior, urgency_context=ELEVATED), accepted, "doctor_consultation")
            finalize(dict(prior, urgency_context=dict(LOW, risk="unknown")),
                     accepted, "insufficient_information")
            view = service.result_for(record(lower), confirmed_simulated_input=True)
            check(view["status"] == "research_source_navigation_ready",
                  "Phase 19.2 reference gate changed: " + view["status"])
            reference_ok = True
            pdf = create_research_pdf(dict(record(lower), case_id="fictional-smoke", created_at="Demo"))
            check(pdf.getvalue().startswith(b"%PDF"), "PDF generation failed")
            pdf_ok = True

        summary = dict(project="ArogyaMitra AI", phase="19.2.1", policy_version=POLICY_VERSION,
            status="technical_smoke_passed" if accepted is not None else "accepted_path_not_exercised",
            validation_cases_attempted=attempts, selected_validation_row_index=selected,
            emergency_override="passed", incomplete_checklist="passed",
            abstention_no_lower_urgency="passed", doctor_category_with_abstention="passed",
            accepted_lower_category_exercised=accepted is not None,
            accepted_doctor_category_exercised=accepted is not None,
            accepted_unknown_category_exercised=accepted is not None,
            phase_19_2_reference_gate_unchanged=reference_ok, pdf_generated=pdf_ok,
            research_only=True, clinical_use_permitted=False, clinical_validation_performed=False,
            history_written=False, reserved_test_rows_read=False, model_retraining_performed=False,
            template_compiled=True, assessment_routes_registered=True,
            external_api_used=False, limitation="Fictional rule branch smoke check only, not clinical triage validation.")
        out = ROOT / "reports/research_urgency/smoke_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved:", out)


if __name__ == "__main__":
    main()
