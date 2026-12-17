"""Verify the installed Phase 19.2.2 care layer on fictional validation rows.

Run in env1 from the project root. No DB/history writes, test split or network.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import create_app
from app.services.research_care_education import load_library, build_research_education
from app.services.research_urgency import finalize_transition
from app.services.research_assessment_report import create_research_pdf
from ml.smoke_unified_assessment import check, compatible_rows, draft, record


def main():
    app=create_app()
    with app.app_context():
        service=app.extensions["arogya_unified_assessment"]
        library,digest=load_library(service.labels)
        checklist={q["id"]:"no" for q in service.adaptive.triage.questions()}
        check(bool(checklist),"No checklist")
        positive=dict(checklist)
        positive[next(iter(positive))]="yes"
        blocked=service.advance(draft(35,"F",positive,{}),confirmed_simulated_input=True,finish=True)
        check(blocked["stage"]=="blocked","Emergency not blocked")
        r=record(blocked)
        view=service.result_for(r,confirmed_simulated_input=True)
        check(not build_research_education(r,view,labels=service.labels,
                  confirmed_simulated_input=True)["cards"],"Blocked case exposed education")
        selected=None
        for i,age,sex,answers in compatible_rows(service.adaptive):
            prior=draft(age,sex,checklist,answers)
            # Explicit fictional context, not inferred from the dataset.
            prior["urgency_context"]=dict(severity="moderate",duration="under_day",
                                          progression="unchanged",risk="no")
            state=service.advance(prior,confirmed_simulated_input=True,finish=True)
            if state["stage"]!="result":
                continue
            state=finalize_transition(prior,state,confirmed_simulated_input=True)
            r=record(state)
            r.update(case_id="fictional-smoke",created_at="Fictional validation fixture")
            view=service.result_for(r,confirmed_simulated_input=True)
            education=build_research_education(r,view,labels=service.labels,confirmed_simulated_input=True)
            check(education["status"]=="research_education_ready",education["status"])
            check(len(education["cards"])==len(state["result"]["prediction"]["candidates"]),"Missing cards")
            check(not education["comfort_examples_visible"],"Escalation did not withhold comfort")
            check(education["clinical_use_permitted"] is False,"Clinical use flag")
            check(create_research_pdf(r,education=education).getvalue().startswith(b"%PDF"),"PDF failed")
            selected=i
            break
        check(selected is not None,"No accepted fictional case exercised")
        summary=dict(project="ArogyaMitra AI",phase="19.2.2",status="technical_smoke_passed",
                     modeled_conditions=len(service.labels),curated_cards=len(library["entries"]),
                     specific_topic_cards=sum(c["scope"]=="specific" for c in library["entries"].values()),
                     broader_background_cards=sum(c["scope"]=="broader_background" for c in library["entries"].values()),
                     conditions_without_curated_cards=len(service.labels)-len(library["entries"]),
                     library_version=library["version"],library_sha256=digest,
                     accepted_validation_row_index=selected,returned_card_statuses=[c["status"] for c in education["cards"]],
                     warning_block=True,comfort_withheld_for_consultation=True,pdf_generated=True,
                     clinical_accuracy_measured=False,approved_for_patient_use=False,network_required=False,
                     database_history_written=False,test_split_used=False)
        path=ROOT/"reports/research_care_education/smoke_summary.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print(json.dumps(summary,indent=2))
        print("Saved:",path)

if __name__=="__main__":
    main()
