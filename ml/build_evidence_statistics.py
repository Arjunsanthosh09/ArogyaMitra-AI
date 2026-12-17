"""Build aggregate training-only statistics from the original English CSV.

No model retraining, validation/test CSV access, raw text output or DB writes.
Run once: python ml/build_evidence_statistics.py
"""
from __future__ import annotations

import ast
import csv
import importlib
import json
import sys
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
TRAIN=ROOT/"datasets/ddxplus/release_train_patients.csv"
DEST=ROOT/"trained_models/runtime/evidence_statistics.json"
REPORT=ROOT/"reports/adaptive_questioning/statistics_summary.json"
EXPECTED_ROWS=1025602

def load_services():
    prefix="_arogya_questions_build"
    for name,path in ((prefix,ROOT/"app"),(prefix+".services",ROOT/"app/services")):
        pkg=types.ModuleType(name);pkg.__path__=[str(path)];sys.modules[name]=pkg
    return (importlib.import_module(prefix+".services.symptom_extractor"),
            importlib.import_module(prefix+".services.question_ranking"))

extractor_module,ranker=load_services()


def build_statistics(train_path, catalog, manifest_path, *, expected_rows=EXPECTED_ROWS, progress=False):
    manifest,mhash=ranker.load_manifest(manifest_path)
    names=manifest["disease_names"]
    index={n:i for i,n in enumerate(names)}
    class_counts=[0]*len(names)
    groups={eid:{"type":q["type"],"recorded":[0]*len(names),
                 "values":{v["value"]:[0]*len(names) for v in q["options"]}}
            for eid,q in catalog.items()}
    train_path=Path(train_path)
    if train_path.name!="release_train_patients.csv":
        raise ValueError("Only the original training CSV filename is supported.")
    source_hash=ranker.sha256(train_path)
    rows=duplicates=0
    with train_path.open("r",encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        if not {"PATHOLOGY","EVIDENCES"}<=set(reader.fieldnames or ()):
            raise ValueError("Unexpected DDXPlus training CSV header.")
        for row in reader:
            rows+=1
            if rows>expected_rows:raise ValueError("Training split row count exceeded.")
            try:
                c=index[row["PATHOLOGY"]]
                values=ast.literal_eval(row["EVIDENCES"])
                if not isinstance(values,list) or any(not isinstance(t,str) for t in values):
                    raise ValueError("Invalid evidence list.")
                unique=set(values)
                duplicates+=len(values)-len(unique)
                recorded=set()
                for token in unique:
                    eid,sep,val=token.partition("_@_")
                    g=groups[eid]
                    if g["type"]=="B":
                        if sep:raise ValueError("Binary token contains category.")
                    else:
                        if not sep or val not in g["values"]:
                            raise ValueError("Unknown categorical token.")
                        if g["type"]=="C" and eid in recorded:
                            raise ValueError("Conflicting single-choice values.")
                        g["values"][val][c]+=1
                    recorded.add(eid)
                for eid in recorded:groups[eid]["recorded"][c]+=1
                class_counts[c]+=1
            except (KeyError,TypeError,ValueError,SyntaxError) as exc:
                raise ValueError(f"Invalid training record at row {rows}; no artifact written.") from exc
            if progress and rows%100000==0:print(f"Training rows processed: {rows:,}",flush=True)
    if rows!=expected_rows:raise ValueError("Training split row count differs from inspected split.")
    if source_hash!=ranker.sha256(train_path):raise ValueError("Training CSV changed during processing.")
    if mhash!=ranker.sha256(manifest_path):raise ValueError("Manifest changed during processing.")
    data={"schema_version":1,"method":ranker.METHOD,"manifest_sha256":mhash,
          "source_file":train_path.name,"source_split":"train","train_sha256":source_hash,
          "training_rows":rows,"disease_names":names,"class_counts":class_counts,"groups":groups,
          "duplicate_tokens_deduplicated":duplicates,"research_only":True,
          "clinical_use_permitted":False,"reserved_test_data_read":False,
          "limitations":"Simulated training record frequencies; unrecorded does not prove absence; no clinical diagnosis."}
    return ranker.validate_statistics(data,catalog,mhash,names,expected_rows)


def save(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def main():
    extractor=extractor_module.SymptomExtractor()
    if not extractor.available:
        print("ERROR: Phase 15 catalog unavailable. Verify metadata and manifest.");return 1
    catalog={q["id"]:q for q in extractor.catalog()}
    print("Building TRAIN-only evidence statistics. No prediction models loaded.")
    try:
        result=build_statistics(TRAIN,catalog,ranker.MANIFEST,progress=True)
        # Verify that the metadata still matches the manifest before publishing.
        if not extractor_module.SymptomExtractor().available:raise ValueError("Metadata changed.")
        save(DEST,result)
        save(REPORT,{"status":"completed","training_rows":result["training_rows"],
             "disease_classes":len(result["disease_names"]),"evidence_groups":len(result["groups"]),
             "training_source_sha256":result["train_sha256"],"manifest_sha256":result["manifest_sha256"],
             "duplicate_tokens_deduplicated":result["duplicate_tokens_deduplicated"],
             "statistics_sha256":ranker.sha256(DEST),"reserved_test_data_read":False,
             "model_retrained":False,"clinical_use_permitted":False})
    except (OSError,ValueError,KeyError,TypeError) as exc:
        print("ERROR:",exc);return 1
    print("TRAINING STATISTICS CREATED")
    print(f"Training rows: {result['training_rows']:,}")
    print(f"Conditions: {len(result['disease_names'])}; evidence groups: {len(result['groups'])}")
    print("Saved:",DEST)
    return 0


if __name__=="__main__":raise SystemExit(main())
