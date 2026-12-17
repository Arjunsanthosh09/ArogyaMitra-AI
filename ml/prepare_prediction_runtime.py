"""One-time export of frozen mappings and evidence catalog for Flask runtime.

Uses previous validated mappings and completed evaluation manifests. No test
records are read, no models retrained, no thresholds or candidate changed.
"""
from __future__ import annotations
import importlib
import hashlib
import json
import sys
import types
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

from ml.evaluate_final_model import verify_locked_policy, check_provenance
from ml.calibrate_model import build_evidence_groups, save_json, sha256_file

# Import pure application modules without executing the existing app factory.
def research_app_package():
    root="_arogya_runtime_prep"
    for name,path in ((root,ROOT/"app"),(root+".services",ROOT/"app"/"services"),
                      (root+".utils",ROOT/"app"/"utils")):
        pkg=types.ModuleType(name);pkg.__path__=[str(path)];sys.modules[name]=pkg
    return root

package=research_app_package()
encoder_module=importlib.import_module(package+".services.evidence_encoder")


def main():
    policy,configs,params,provenance,feature_names,disease_names=verify_locked_policy()
    final_path=ROOT/"reports"/"final_evaluation"/"final_evaluation_summary.json"
    xai_path=ROOT/"reports"/"explainable_ai"/"full"/"explanation_summary.json"
    xai_check=ROOT/"reports"/"explainable_ai"/"full"/"explanation_evaluation_summary.json"
    final=json.loads(final_path.read_text(encoding="utf-8"))
    xai=json.loads(xai_path.read_text(encoding="utf-8"))
    xeval=json.loads(xai_check.read_text(encoding="utf-8"))
    if (final.get("status")!="completed" or final.get("test_dataset_used") is not True
            or final.get("thresholds_modified") is not False or final.get("model_reselected") is not False
            or final.get("flagged_test_buckets")!=[] or final.get("provenance")!=provenance
            or xai.get("status")!="completed" or xai.get("quick_mode") is not False
            or xai.get("baseline_consistency_passed") is not True or xai.get("provenance")!=provenance
            or xeval.get("status")!="completed" or xeval.get("quick_mode") is not False):
        raise ValueError("Completed matching final test and XAI research reports required.")
    for name,h in xai["output_sha256"].items():
        if sha256_file(xai_path.parent/name)!=h:
            raise ValueError("XAI artifact changed: "+name)
    metadata_path=ROOT/"datasets"/"ddxplus"/"release_evidences.json"
    metadata=json.loads(metadata_path.read_text(encoding="utf-8"))
    ftg,etg,_=build_evidence_groups(feature_names)
    catalog=encoder_module.build_catalog(feature_names,ftg,etg,metadata)
    check_provenance(provenance,configs)
    manifest={"schema_version":1,"research_only":True,"clinical_use_permitted":False,
              "selected_candidate":policy["selected_candidate"],"feature_names":feature_names,
              "disease_names":disease_names,"feature_to_group":[int(v) for v in ftg],
              "evidence_to_group":{k:int(v) for k,v in etg.items()},"evidence_catalog":catalog,
              "evidence_metadata_sha256":sha256_file(metadata_path),
              "locked_policy_sha256":provenance["locked_policy_sha256"],
              "provisional_candidate_sha256":provenance["provisional_candidate_sha256"],
              "final_summary_sha256":sha256_file(final_path),"xai_summary_sha256":sha256_file(xai_path),
              "provenance":provenance,
              "limitation":"Only explicitly simulated research inputs; not clinically validated."}
    dest=ROOT/"trained_models"/"runtime"/"prediction_manifest.json"
    save_json(dest,manifest)
    print("RUNTIME MANIFEST CREATED")
    print("Candidate:",manifest["selected_candidate"])
    print("Features:",len(feature_names),"Conditions:",len(disease_names),"Evidence groups:",len(catalog))
    print("Saved:",dest)
    print("No reserved test records read. No model or threshold changes.")


if __name__=="__main__":main()
