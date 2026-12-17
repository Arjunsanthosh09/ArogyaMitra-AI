"""Synthetic lexical behavior + actual catalog coverage (metadata only).
Run: python ml/evaluate_symptom_extraction.py
No patient text, patient CSVs, model loading, reserved-test access or retraining.
"""
from __future__ import annotations
import csv
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"reports/symptom_extraction"
spec=importlib.util.spec_from_file_location("arogya_lexical_eval",ROOT/"app/services/symptom_extractor.py")
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

# Manually specified simulated lexical expectations, independent of catalog IDs.
CASES=[
    ("simple","I have fever",{"fever":"reported"}),
    ("synonym","head pain",{"headache":"reported"}),
    ("multi","headache and fever",{"headache":"reported","fever":"reported"}),
    ("negated","No cough",{"cough":"denied"}),
    ("negated_list","I do not have cough or fever",{"cough":"denied","fever":"denied"}),
    ("contrast","No cough but headache",{"cough":"denied","headache":"reported"}),
    ("reset_scope","No cough and I have fever",{"cough":"denied","fever":"reported"}),
    ("post_negation","Fever is absent",{"fever":"denied"}),
    ("uncertainty","Maybe fever",{"fever":"uncertain"}),
    ("hypothetical","What if I have fever?",{"fever":"uncertain"}),
    ("historical","I had a cough last year",{"cough":"historical_or_uncertain"}),
    ("other_person","My father has headache",{"headache":"other_person"}),
    ("conflict","Fever. No fever.",{"fever":"conflicting_or_uncertain"}),
    ("multilingual","പനി and തലവേദന",{"fever":"uncertain","headache":"uncertain"}),
    ("mixed_language","പനി and cough",{"fever":"uncertain","cough":"uncertain"}),
    ("uppercase","COUGH",{"cough":"reported"}),
    ("spelling","hedache",{}),
    ("unknown","Something unrecognizable xyz",{}),
    ("boundaries","headacheless",{}),
    ("duration","Fever for two days and no cough",{"fever":"reported","cough":"denied"}),
    ("breathing_phrase","shortness of breath",{"breathing_difficulty":"reported"}),
    ("chest_phrase","chest pain",{"chest_pain":"reported"}),
    ("abdominal_phrase","stomach ache",{"abdominal_pain":"reported"}),
    ("vomit_synonym","throwing up",{"vomiting":"reported"}),
    ("diarrhea_synonym","loose stools",{"diarrhea":"reported"}),
    ("duration_relative","headache since yesterday",{"headache":"reported"}),
    ("rash","rash and itching",{"rash":"reported","itching":"reported"}),
    ("real_input_block","fever",{}),
]


def evaluate(service,report_dir=REPORT,*,fixture=False):
    if not service.available:
        print("ERROR: Metadata, locked Phase 13 manifest or synonym file unavailable/invalid.")
        return 1
    rows=[]
    for name,text,expected in CASES:
        simulated=name!="real_input_block"
        result=service.extract(text,simulated_input=simulated)
        actual={f["concept_id"]:f["context"] for f in result["findings"]}
        passed=(actual==expected and result["prediction_permitted"] is False
                and result["clinical_use_permitted"] is False
                and not result.get("confirmed_evidence_tokens",[])
                and all(f["confirmed"] is False for f in result["findings"]))
        if name=="spelling":
            passed=passed and any(x["concept_id"]=="headache" for x in result["spelling_suggestions"])
        if name=="duration":passed=passed and result["duration_mentions"]==["for two days"]
        if name=="duration_relative":passed=passed and result["duration_mentions"]==["since yesterday"]
        if not simulated:passed=passed and result["status"]=="research_input_required"
        rows.append({"case":name,"expected_contexts":json.dumps(expected),"actual_contexts":json.dumps(actual),
                     "status":result["status"],"passed":passed})
    # No text from future users is written here; these are fixed synthetic cases.
    report_dir=Path(report_dir)
    report_dir.mkdir(parents=True,exist_ok=True)
    with (report_dir/"lexical_test_cases.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    total=sum(r["passed"] for r in rows)
    summary={"phase":15,"metadata_mode":"synthetic_fixture" if fixture else "local_locked_metadata",
             **service.coverage(),"synthetic_lexical_cases":len(rows),"passed_cases":total,
             "failed_cases":len(rows)-total,"patient_records_read":False,"model_loaded":False,
             "reserved_test_data_read":False,"clinical_use_permitted":False,
             "limitation":"Lexical fixture checks and question-search coverage, not medical NLP accuracy or clinical validation."}
    (report_dir/"symptom_extraction_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("="*70)
    print("PHASE 15 -- SIMULATED SYMPTOM EXTRACTION EVALUATION")
    print("="*70)
    print("Metadata mode        :",summary["metadata_mode"])
    print("Evidence definitions :",summary["evidence_definitions"])
    print("Lexical concepts     :",summary["lexical_concepts"])
    print("Question matches     :",summary["concepts_with_question_matches"])
    print("Synthetic tests      :",f"{total}/{len(rows)}")
    print("Reports              :",report_dir)
    return 0 if total==len(rows) else 1


if __name__=="__main__":
    raise SystemExit(evaluate(module.SymptomExtractor()))
