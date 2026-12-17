"""Check the installed locked runtime on one compatible simulated validation case.

No reserved test rows, retraining, threshold changes, clinical data or history writes.
Run from the project root: python ml/smoke_research_assessment.py
"""
from __future__ import annotations
import ast
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app import create_app
from app.services.research_assessment_flow import clean_prediction

def main():
    app=create_app()
    with app.app_context():
        adapt=app.extensions["arogya_adaptive_questioning"]
        assert adapt.available,"Phase 16 service is not available"
        assert "arogya_research_case_store" in app.extensions
        catalog={q["id"]:q for q in adapt.extractor.catalog()}
        source=ROOT/"datasets/ddxplus/release_validate_patients.csv"
        selected=None
        with source.open(encoding="utf-8-sig",newline="") as f:
            for i,row in enumerate(csv.DictReader(f)):
                if i>=200:break
                age=int(row["AGE"]);sex=row["SEX"]
                if not 18<=age<=109 or sex not in ("M","F"):continue
                tokens=set(ast.literal_eval(row["EVIDENCES"]))
                groups=defaultdict(list)
                for t in sorted(tokens):
                    eid,sep,value=t.partition("_@_")
                    groups[eid].append(value if sep else "yes")
                if not 5<=len(groups)<=25:continue
                answers={}
                for eid,values in groups.items():
                    q=catalog.get(eid)
                    if q is None:break
                    if q["type"] in ("B","C"):
                        if len(values)!=1:break
                        answers[eid]=values[0]
                    elif q["type"]=="M":answers[eid]=values
                    else:break
                if len(answers)!=len(groups):continue
                result=adapt.extractor.confirm_evidence(answers,simulated_input=True,confirmed=True)
                if result["status"]=="confirmed_research_evidence" and set(result["evidence_tokens"])==tokens:
                    selected=(i,age,sex,answers);break
        if selected is None:raise RuntimeError("No compatible adult validation row in first 200; no model called.")
        i,age,sex,answers=selected
        # Independent hypothetical checklist, NOT inferred from missing dataset fields.
        checklist={q["id"]:"no" for q in adapt.triage.questions()}
        out=adapt.next_step(age=age,sex=sex,emergency_answers=checklist,evidence_answers=answers,
                           simulated_input=True,confirmed=True,text_reviewed=True,finish=True,explain=True)
        assert out["research_only"] is True and out["clinical_use_permitted"] is False
        assert out["model_invoked"] is True
        assert out["status"] in ("research_assessment_ready","research_abstained"),out["status"]
        p=clean_prediction(out["prediction"]) if out["status"]=="research_assessment_ready" else None
        if out["status"]=="research_assessment_ready":assert p is not None
        else:assert out["prediction"] is None
        summary=dict(status="completed",validation_row_index=i,encoder_token_parity=True,
                     fictional_warning_checklist=True,research_status=out["status"],
                     recorded_evidence_groups=out["progress"]["recorded_evidence_groups"],
                     candidates_exposed=len(p["candidates"]) if p else 0,
                     clinical_use_permitted=False,reserved_test_rows_read=False,history_written=False)
        path=ROOT/"reports/research_assessment/smoke_summary.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(summary,indent=2),encoding="utf-8")
        print(json.dumps(summary,indent=2));print("Saved:",path)

if __name__=="__main__":main()
