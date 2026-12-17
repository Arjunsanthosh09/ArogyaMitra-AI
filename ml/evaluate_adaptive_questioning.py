"""Run deterministic smoke scenarios with actual aggregate stats and a fake model.

No patient CSV files or ML model deserialization. This is not a validation of
clinical accuracy or of the adaptive policy on an independent test set.
"""
from __future__ import annotations
import csv
import importlib
import json
import sys
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/adaptive_questioning"
PREFIX="_arogya_question_eval"
for name,path in ((PREFIX,ROOT/"app"),(PREFIX+".services",ROOT/"app/services")):
    pkg=types.ModuleType(name);pkg.__path__=[str(path)];sys.modules[name]=pkg
adaptive=importlib.import_module(PREFIX+".services.adaptive_questioning")
ext=importlib.import_module(PREFIX+".services.symptom_extractor")
triage=importlib.import_module(PREFIX+".services.triage_service")
red=importlib.import_module(PREFIX+".services.red_flag_engine")

class FakePrediction:
    def __init__(self):self.calls=0;self.status="abstained"
    def predict(self,**kwargs):
        self.calls+=1
        result={"status":self.status,"research_only":True,"clinical_use_permitted":False}
        if self.status=="research_rule_satisfied":
            result["research_candidates"]=[{"condition":"Synthetic mock condition","model_score":0.95}]
        return result

def write_csv(path,rows):
    with path.open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)

def evaluate(service,model,report=REPORT,*,fixture=False):
    if not service.available:
        print("ERROR: Phase 16 unavailable. Build statistics and verify Phase 14/15 first.")
        return 1
    report=Path(report);report.mkdir(parents=True,exist_ok=True)
    catalog=service.ranker.catalog
    no={q["id"]:"no" for q in service.triage.questions()}
    binary=[eid for eid,q in catalog.items() if q["type"]=="B" and not q["parent"]]
    if len(binary)<25:raise ValueError("Not enough standalone binary questions for smoke fixtures.")
    five={eid:"yes" for eid in binary[:5]}
    rows=[]
    def run(name,expected,expected_calls,**kw):
        params=dict(age=40,sex="F",emergency_answers=no,evidence_answers={},
                    confirmed=True,simulated_input=True)
        params.update(kw)
        before=model.calls
        result=service.next_step(**params)
        calls=model.calls-before
        ok=result["status"]==expected and calls==expected_calls and result["clinical_use_permitted"] is False
        if expected!="research_assessment_ready":ok=ok and result["prediction"] is None
        if expected=="question_available":
            q=result["next_question"]
            ok=ok and q["id"] not in params["evidence_answers"]
        rows.append({"scenario":name,"expected":expected,"actual":result["status"],
                     "expected_model_calls":expected_calls,"actual_model_calls":calls,"passed":bool(ok)})
        return result
    run("initial_question","question_available",0)
    run("real_case_block","research_input_required",0,simulated_input=False)
    run("unknown_screen","screening_incomplete",0,emergency_answers={})
    for eid in no:
        run("emergency_"+eid,"emergency_warning_reported",0,emergency_answers={eid:"yes"},evidence_answers=five)
    run("unconfirmed","confirmation_required",0,evidence_answers=five,confirmed=False)
    run("denied_and_unknown","question_available",0,evidence_answers={binary[0]:"no",binary[1]:"unknown"})
    run("four_positive","question_available",0,evidence_answers={eid:"yes" for eid in binary[:4]})
    run("five_positive_abstain","question_available",1,evidence_answers=five)
    run("finish_abstain","research_abstained",1,evidence_answers=five,finish=True)
    run("unreviewed_text","text_review_required",0,evidence_answers=five,text="I have a fever",finish=True)
    run("reviewed_text","research_abstained",1,evidence_answers=five,text="I have fever",text_reviewed=True,finish=True)
    run("budget_exhausted","research_abstained",0,evidence_answers={eid:"unknown" for eid in binary[:25]})
    run("finish_early","research_abstained",0,finish=True)
    model.status="research_rule_satisfied"
    run("mock_locked_gate_pass","research_assessment_ready",1,evidence_answers=five)
    model.status="model_unavailable"
    run("model_failure","model_unavailable",1,evidence_answers=five)
    model.status="abstained"
    write_csv(report/"adaptive_test_cases.csv",rows)
    mappings=service.mapping_review()
    previous=service.extractor.coverage()
    mrows=[]
    for cid,matches in mappings.items():
        if not matches:
            mrows.append({"concept":cid,"evidence_id":"","question":"","match":"","option_labels":"","confirmed":False})
        for hit in matches:
            mrows.append({"concept":cid,"evidence_id":hit["id"],"question":catalog[hit["id"]]["question"],
                          "match":hit["match"],"option_labels":" | ".join(o["label"] for o in hit["option_suggestions"]),
                          "confirmed":False})
    write_csv(report/"mapping_review.csv",mrows)
    examples=[]
    for name,answers in (("initial",{}),("after_explicit_yes",{binary[0]:"yes"}),
                         ("after_explicit_no",{binary[0]:"no"})):
        for i,q in enumerate(service.ranker.rank(answers,limit=10),1):
            examples.append({"scenario":name,"rank":i,"evidence_id":q["id"],"question":q["question"],
                             "type":q["type"],"information_gain_bits":q["information_gain_bits"]})
    write_csv(report/"question_ranking_examples.csv",examples)
    passed=sum(r["passed"] for r in rows)
    summary={"phase":16,"evaluation_mode":"synthetic_fixture" if fixture else "local_training_aggregates_mock_model",
             "training_rows_in_statistics":service.ranker.data["training_rows"],
             "evidence_definitions":len(catalog),"lexical_concepts":len(mappings),
             "prior_question_matches":previous["concepts_with_question_matches"],
             "concepts_with_mapping_suggestions":sum(bool(v) for v in mappings.values()),
             "remaining_unmatched_concepts":[k for k,v in mappings.items() if not v],
             "synthetic_scenarios":len(rows),"passed_scenarios":passed,"failed_scenarios":len(rows)-passed,
             "unexpected_model_calls_in_blocked_scenarios":sum(r["actual_model_calls"] for r in rows if r["expected_model_calls"]==0),
             "question_budget":adaptive.MAX_QUESTIONS,"actual_models_loaded":False,"patient_csvs_read":False,
             "reserved_test_data_read":False,"clinical_use_permitted":False,
             "limitation":"Software fixtures and lexical search coverage only, not clinical performance or adaptive-policy accuracy."}
    (report/"adaptive_evaluation_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("="*72)
    print("PHASE 16 -- ADAPTIVE QUESTIONING SOFTWARE EVALUATION")
    print("="*72)
    print("Training rows in statistics :",summary["training_rows_in_statistics"])
    print("Evidence definitions        :",len(catalog))
    print("Prior lexical matches       :",summary["prior_question_matches"])
    print("Mapping suggestions         :",summary["concepts_with_mapping_suggestions"])
    print("Synthetic scenarios passed  :",f"{passed}/{len(rows)}")
    print("Unexpected blocked calls    :",summary["unexpected_model_calls_in_blocked_scenarios"])
    print("Reports:",report)
    return 0 if passed==len(rows) else 1

def main():
    model=FakePrediction()
    service=adaptive.AdaptiveQuestioningService(ext.SymptomExtractor(),triage.TriageService(),model)
    return evaluate(service,model)

if __name__=="__main__":raise SystemExit(main())
