"""Phase 12.10: local research model explanations on validation records only.

    python ml/explain_predictions.py --quick
    python ml/explain_predictions.py

Does not load test records, retrain, change calibration, or change policy.
"""
from __future__ import annotations
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from ml.calibrate_model import (
    load_validation_dataset, load_model, prepare_model_input, probability_matrix,
    apply_temperature, build_evidence_groups, align_initial_evidence, get_patient_groups,
    save_json, sha256_file, mapping_hash,
)
from ml.evaluate_uncertainty import HYBRID_ID, ROUTING, BUCKET_KEYS, prepare_partition, evidence_bucket
from ml.evaluate_final_model import verify_locked_policy, predict_locked, check_provenance

# Reuse the pure module without initializing Flask or opening MySQL.
import types
package = types.ModuleType("_arogya_xai_services")
package.__path__ = [str(ROOT / "app" / "services")]
sys.modules[package.__name__] = package
xai = importlib.import_module("_arogya_xai_services.explainable_ai")

SEED = 1210
MASK_SEED = 12101
DEFAULT_SAMPLE = 240
LIMITATION = xai.LIMITATION + (
    " Validation records are simulated and were used in prior model development. "
    "Explanations for abstained cases are offline research artifacts only."
)


def metadata_labels(evidence_to_group):
    path = ROOT / "datasets" / "ddxplus" / "release_evidences.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    labels, ids = {}, {}
    for code, group in evidence_to_group.items():
        group = int(group)
        row = raw.get(code, {}) if isinstance(raw, dict) else {}
        if not isinstance(row, dict):
            row = {}
        # Use metadata names/questions verbatim only as labels, not statements.
        label = next((str(row[k]).strip() for k in ("question_en","name","question")
                      if isinstance(row.get(k),str) and row[k].strip()),str(code))
        labels[group], ids[group] = label, str(code)
    return labels, ids


def policy_check_indices(n):
    path = ROOT / "reports" / "uncertainty" / "full" / "policy_split_indices.npz"
    summary_path = ROOT / "reports" / "uncertainty" / "full" / "uncertainty_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as a:
        dev, check = np.asarray(a["development"]), np.asarray(a["check"])
    if (dev.dtype.kind not in "iu" or check.dtype.kind not in "iu"
            or len(dev) != summary["split"]["policy_development_cases"]
            or len(check) != summary["split"]["policy_check_cases"]
            or np.any(dev<0) or np.any(check<0) or np.any(dev>=n) or np.any(check>=n)
            or len(np.unique(dev))!=len(dev) or len(np.unique(check))!=len(check)
            or np.intersect1d(dev, check).size):
        raise ValueError("Unexpected Phase 12.8 policy indices.")
    return check


def load_context():
    policy, configs, params, provenance, features, diseases = verify_locked_policy()
    final = json.loads((ROOT/"reports"/"final_evaluation"/"final_evaluation_summary.json").read_text(encoding="utf-8"))
    if (final.get("status")!="completed" or final.get("test_dataset_used") is not True
            or final.get("thresholds_modified") is not False or final.get("model_reselected") is not False
            or final.get("candidate")!=policy["selected_candidate"]
            or final.get("provenance")!=provenance):
        raise ValueError("Completed matching locked final evaluation required.")
    X,y,names,classes = load_validation_dataset()
    if mapping_hash(names)!=mapping_hash(features) or mapping_hash(classes)!=mapping_hash(diseases):
        raise ValueError("Validation mapping mismatch.")
    y = np.asarray(y,dtype=np.int64).reshape(-1)
    check = policy_check_indices(len(y))
    ftg, etg, _ = build_evidence_groups(features)
    labels, ids = metadata_labels(etg)
    initial, _, _ = align_initial_evidence(X,y,features,diseases,ftg,etg)
    return policy,configs,params,provenance,features,diseases,X,y,check,ftg,labels,ids,np.asarray(initial)


def fixed_predictor(model, bundle, config, temperature):
    # Route and original evidence-bucket temperature are fixed during perturbation.
    def predict(x):
        raw = probability_matrix(model, prepare_model_input(x, config, bundle))
        return apply_temperature(raw, temperature)
    return predict


def source_model(policy,bucket):
    chosen=policy["selected_candidate"]
    return ROUTING[BUCKET_KEYS[bucket]] if chosen==HYBRID_ID else chosen


def run(quick=False, sample_size=DEFAULT_SAMPLE):
    start=time.perf_counter()
    report=ROOT/"reports"/"explainable_ai"/("quick" if quick else "full")
    report.mkdir(parents=True,exist_ok=True)
    (report/"explanation_summary.json").unlink(missing_ok=True)
    (report/"explanation_evaluation_summary.json").unlink(missing_ok=True)
    (policy,configs,params,provenance,features,diseases,X,y,check,ftg,
     labels,ids,initial)=load_context()
    requested=24 if quick else sample_size
    if not 8<=requested<=2000:
        raise ValueError("Sample size must be from 8 to 2000.")
    rng=np.random.default_rng(SEED)
    selected=np.sort(rng.choice(check,size=min(requested,len(check)),replace=False))
    if len(selected)<8:
        raise ValueError("Too few policy-check rows.")
    xx=X[selected]
    yy=y[selected]
    _,counts=get_patient_groups(xx,ftg)
    counts=np.asarray(counts).reshape(-1)
    scenarios={
        "full_evidence":(xx,counts,evidence_bucket(counts),np.full(len(yy),"full")),
        "mixed_evidence":prepare_partition(xx,initial[selected],ftg,MASK_SEED),
    }
    cases,contributions,deletions,linear=[],[],[],[]
    cache={}
    with (report/"local_explanations.jsonl").open("w",encoding="utf-8") as handle:
        for scenario,part in scenarios.items():
            matrix,counts,buckets,budgets=part
            base,accepted=predict_locked(part,policy,configs,params,features,diseases)
            print(f"Explaining {scenario}: {len(yy)} simulated validation records.",flush=True)
            for i in range(len(yy)):
                row=matrix[i]
                bucket=int(buckets[i])
                key=source_model(policy,bucket)
                if key not in cache:
                    cache[key]=load_model(configs[key],features,diseases)
                model,bundle=cache[key]
                temperature=float(params[key]["buckets"][BUCKET_KEYS[bucket]]["temperature"])
                predict=fixed_predictor(model,bundle,configs[key],temperature)
                explain=xai.group_ablation(row,ftg,predict)
                if (not np.allclose(explain["baseline_probabilities"],base["p"][i],rtol=1e-5,atol=2e-6)
                    or explain["target_class_id"]!=int(base["signals"]["prediction"][i])):
                    raise RuntimeError("Explanation baseline disagrees with the locked predictor.")
                if explain["observed_group_count"]!=int(counts[i]):
                    raise RuntimeError("Explanation observed-group count mismatch.")
                case=f"{scenario}-{i+1:04d}"
                target,runner=explain["target_class_id"],explain["runner_up_class_id"]
                prefix={"case_id":case,"scenario":scenario,"source_model":key,
                        "evidence_bucket":BUCKET_KEYS[bucket],"research_accepted":bool(accepted[i])}
                residual=None
                if configs[key]["algorithm"]=="logistic_regression":
                    prepared=prepare_model_input(row,configs[key],bundle)
                    lr=xai.linear_logit_explanation(prepared,model.coef_,model.intercept_,
                                                   model.decision_function(prepared),target,runner,ftg,features)
                    residual=lr["residual"]
                    for item in lr["contributions"]:
                        component=item["component"]
                        group=int(component.split(":")[1]) if component.startswith("group:") else None
                        linear.append({**prefix,"component_label":labels.get(group,component),**item})
                    linear.append({**prefix,"component":"intercept","component_label":"Raw logit intercept gap",
                                   "raw_logit_gap_contribution":lr["intercept_gap"],
                                   "absolute_contribution":abs(lr["intercept_gap"])})
                case_data={**prefix,"assigned_budget":str(budgets[i]),"evidence_groups":int(counts[i]),
                           "temperature":temperature,"true_class":diseases[int(yy[i])],
                           "offline_top_class":diseases[target],"offline_runner_up":diseases[runner],
                           "model_score":float(explain["baseline_probabilities"][target]),
                           "runner_up_score":float(explain["baseline_probabilities"][runner]),
                           "normalized_entropy":float(base["signals"]["normalized_entropy"][i]),
                           "margin":float(base["signals"]["margin"][i]),
                           "agreement_votes":int(base["votes"][i]),
                           "prediction_correct":bool(target==yy[i]),
                           "lr_logit_residual":residual,"clinical_use_permitted":False}
                cases.append(case_data)
                annotated=[]
                for item in explain["contributions"]:
                    group=item["group_id"]
                    item={**prefix,"evidence_id":ids.get(group,str(group)),
                          "evidence_label":labels.get(group,str(group)),**item,
                          "offline_new_top_class":diseases[item["new_top_class_id"]]}
                    contributions.append(item);annotated.append(item)
                del_rows=xai.deletion_check(row,ftg,predict,explain,SEED+i+(0 if scenario=="full_evidence" else 10000))
                deletions.extend({**prefix,**item} for item in del_rows)
                handle.write(json.dumps({**case_data,"group_sensitivity":annotated,
                                         "explanation_text":xai.describe_effects(explain,labels),
                                         "limitation":LIMITATION},ensure_ascii=False,allow_nan=False)+"\n")
            del base
    outputs={
        "case_summary.csv":pd.DataFrame(cases),
        "evidence_contributions.csv":pd.DataFrame(contributions),
        "deletion_checks.csv":pd.DataFrame(deletions,columns=[
            "case_id","scenario","source_model","evidence_bucket","research_accepted",
            "removed_groups","top_support_drop","random_mean_drop","difference",
            "top_removal_changed_class","random_repeats"]),
        "lr_logit_contributions.csv":pd.DataFrame(linear,columns=[
            "case_id","scenario","source_model","evidence_bucket","research_accepted",
            "component_label","component","raw_logit_gap_contribution","absolute_contribution"]),
    }
    hashes={}
    for name,df in outputs.items():
        df.to_csv(report/name,index=False)
        hashes[name]=sha256_file(report/name)
    hashes["local_explanations.jsonl"]=sha256_file(report/"local_explanations.jsonl")
    check_provenance(provenance,configs)
    summary={"status":"completed","quick_mode":quick,"selected_candidate":policy["selected_candidate"],
             "source_partition":"previous_policy_check_validation","sampled_validation_rows":len(selected),
             "explained_cases":len(cases),"scenarios":list(scenarios),
             "group_perturbations":len(contributions),"lr_logit_explained_cases":sum(c["lr_logit_residual"] is not None for c in cases),
             "deletion_checks":len(deletions),"baseline_consistency_passed":True,
             "training_performed":False,"thresholds_modified":False,"test_records_read":False,
             "model_route_and_temperature_fixed_per_explanation":True,
             "sample_seed":SEED,"mask_seed":MASK_SEED,"elapsed_seconds":round(time.perf_counter()-start,2),
             "output_sha256":hashes,"provenance":provenance,"clinical_use_permitted":False,
             "limitation":LIMITATION}
    save_json(report/"explanation_summary.json",summary)
    print("\nEXPLAINABLE AI GENERATION COMPLETED")
    print("Validation rows:",len(selected),"Explained scenarios:",len(cases))
    print("Evidence-group perturbations:",len(contributions))
    print("Reports:",report)
    print("Reserved test records not read. No model or threshold changes.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--sample-size",type=int,default=DEFAULT_SAMPLE)
    args=parser.parse_args()
    run(args.quick,args.sample_size)
