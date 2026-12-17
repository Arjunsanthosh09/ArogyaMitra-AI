"""Verify actual runtime artifacts and encode a simulated validation example."""
from __future__ import annotations
import ast
import importlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

ROOT=Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from ml.prepare_prediction_runtime import research_app_package

pkg=research_app_package()
model_module=importlib.import_module(pkg+".services.model_loader")
service_module=importlib.import_module(pkg+".services.prediction_service")


def main():
    loader=model_module.get_model_loader().ensure_loaded()
    service=service_module.PredictionService(loader)
    print("All six cached research models verified and loaded.")
    # Determine a valid simulated validation row, not a held-out test or real patient.
    raw=ROOT/"datasets"/"ddxplus"/"release_validate_patients.csv"
    cols=["AGE","SEX","EVIDENCES","INITIAL_EVIDENCE"]
    rows=pd.read_csv(raw,usecols=cols,nrows=50)
    chosen=None
    for i,r in rows.iterrows():
        tokens=ast.literal_eval(r["EVIDENCES"])
        try:
            encoded,count=loader.encoder.encode(int(r["AGE"]),str(r["SEX"]),tokens,
                                                 simulated_input=True)
        except ValueError:
            continue
        if count>=5:
            chosen=(int(i),r,tokens,encoded,count)
            break
    if chosen is None:
        raise RuntimeError("No structurally valid simulated example in the first 50 validation rows.")
    idx,r,tokens,encoded,count=chosen
    original=load_npz(ROOT/"datasets"/"processed"/"X_validation.npz").tocsr()[idx]
    delta=(encoded-original).tocsr();delta.eliminate_zeros()
    if delta.nnz:
        raise RuntimeError("Runtime encoded row differs from original processed validation row. Stop and inspect preprocessing.")
    print("Runtime encoder parity with processed validation row: PASSED")
    result=service.predict(age=int(r["AGE"]),sex=str(r["SEX"]),evidences=tokens,
                           simulated_input=True,explain=True)
    if result["status"] not in ("research_rule_satisfied","abstained"):
        raise RuntimeError("Unexpected service result: "+result["status"])
    if result["status"]=="research_rule_satisfied" and result.get("explanation",{}).get("status")!="available_research_only":
        raise RuntimeError("Runtime explanation failed.")
    if result["clinical_use_permitted"] is not False:
        raise RuntimeError("Research-only guard missing.")
    initial=str(r["INITIAL_EVIDENCE"]).partition("_@_")[0]
    small=[t for t in tokens if t.partition("_@_")[0]==initial]
    low=service.predict(age=int(r["AGE"]),sex=str(r["SEX"]),evidences=small,simulated_input=True)
    assert low["status"]=="insufficient_evidence" and "research_candidates" not in low
    blocked=service.predict(age=40,sex="M",evidences=["E_invalid"],simulated_input=True)
    assert blocked["status"]=="unsupported_input" and "research_candidates" not in blocked
    nonresearch=service.predict(age=int(r["AGE"]),sex=str(r["SEX"]),evidences=tokens)
    assert nonresearch["status"]=="unsupported_input" and nonresearch["reason"]=="research_only"
    assert model_module.get_model_loader().ensure_loaded() is loader
    output={"status":"completed","simulated_validation_row_index":idx,"encoder_parity":True,
            "cached_models":6,"simulated_prediction":result,"low_evidence_check":low["status"],
            "unsupported_token_check":blocked["status"],"nonresearch_block_check":nonresearch["status"],
            "test_records_read":False,"clinical_use_permitted":False}
    dest=ROOT/"reports"/"prediction_runtime"/"smoke_test_summary.json"
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(output,indent=2,allow_nan=False),encoding="utf-8")
    print("PREDICTION SERVICE SMOKE TEST COMPLETED")
    print("Simulated example status:",result["status"])
    print("Evidence groups:",count)
    print("Insufficient evidence, unsupported token and nonresearch guards: PASSED")
    print("Report:",dest)


if __name__=="__main__":main()
