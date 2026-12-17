"""Aggregate previous XAI artifacts; no model inference or test-record access."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(quick=False):
    report=ROOT/"reports"/"explainable_ai"/("quick" if quick else "full")
    summary=json.loads((report/"explanation_summary.json").read_text(encoding="utf-8"))
    if (summary.get("status")!="completed" or summary.get("quick_mode")!=quick
            or summary.get("test_records_read") is not False
            or summary.get("baseline_consistency_passed") is not True):
        raise RuntimeError("Completed matching explanation generation required.")
    for name,value in summary["output_sha256"].items():
        if digest(report/name)!=value:
            raise ValueError("Explanation artifact changed: "+name)
    cases=pd.read_csv(report/"case_summary.csv")
    effects=pd.read_csv(report/"evidence_contributions.csv")
    deletion=pd.read_csv(report/"deletion_checks.csv")
    linear=pd.read_csv(report/"lr_logit_contributions.csv")
    if (len(cases)!=summary["explained_cases"] or len(effects)!=summary["group_perturbations"]
            or len(deletion)!=summary["deletion_checks"] or cases.case_id.duplicated().any()
            or not effects.case_id.isin(cases.case_id).all()):
        raise ValueError("Explanation report count or case IDs mismatch.")
    if len(effects):
        # Global descriptive sensitivity among cases in which each group was observed.
        grouped=effects.groupby(["scenario","source_model","evidence_id","evidence_label"],dropna=False)
        importance=grouped.agg(observed_cases=("case_id","nunique"),
                               mean_absolute_score_delta=("absolute_delta","mean"),
                               mean_signed_score_delta=("score_delta","mean"),
                               top_class_change_rate=("top_class_changes","mean")).reset_index()
        importance=importance.sort_values(["scenario","source_model","mean_absolute_score_delta"],
                                          ascending=[True,True,False])
    else:
        raise ValueError("No evidence-group explanations produced.")
    importance.to_csv(report/"global_evidence_importance.csv",index=False)

    if len(deletion):
        deletion["top_beats_random"]=deletion.difference>1e-8
        deletion_summary=deletion.groupby(["scenario","source_model","removed_groups"]).agg(
            cases=("case_id","nunique"),mean_top_drop=("top_support_drop","mean"),
            mean_random_drop=("random_mean_drop","mean"),mean_difference=("difference","mean"),
            top_beats_random_fraction=("top_beats_random","mean"),
            class_change_rate=("top_removal_changed_class","mean")).reset_index()
    else:
        deletion_summary=pd.DataFrame(columns=["scenario","source_model","removed_groups","cases",
                    "mean_top_drop","mean_random_drop","mean_difference","top_beats_random_fraction","class_change_rate"])
    deletion_summary.to_csv(report/"deletion_check_summary.csv",index=False)

    coverage=cases.groupby(["scenario","source_model","evidence_bucket"]).agg(
        explained_cases=("case_id","count"),accepted_research_cases=("research_accepted","sum"),
        mean_score=("model_score","mean")).reset_index()
    coverage.to_csv(report/"explanation_coverage.csv",index=False)

    res=cases.lr_logit_residual.dropna().abs()
    if len(res)!=summary["lr_logit_explained_cases"]:
        raise ValueError("LR reconstruction case count mismatch.")
    if len(linear):
        lin=linear.groupby(["scenario","source_model","component","component_label"]).agg(
            observed_cases=("case_id","nunique"),
            mean_absolute_logit_contribution=("absolute_contribution","mean"),
            mean_signed_logit_contribution=("raw_logit_gap_contribution","mean")).reset_index()
    else:
        lin=pd.DataFrame(columns=["scenario","source_model","component","component_label","observed_cases",
                                  "mean_absolute_logit_contribution","mean_signed_logit_contribution"])
    lin.to_csv(report/"lr_global_logit_contributions.csv",index=False)

    fig,axes=plt.subplots(1,2,figsize=(13,6))
    for ax,scenario in zip(axes,("full_evidence","mixed_evidence")):
        # Show groups with frequency >= 3 to reduce emphasis on isolated cases.
        v=importance[(importance.scenario==scenario)&(importance.observed_cases>=3)]
        v=v.sort_values("mean_absolute_score_delta").tail(10)
        labels=[f"{r.evidence_id} · {r.source_model}" for r in v.itertuples()]
        ax.barh(labels,v.mean_absolute_score_delta*100,color="#0b8591")
        ax.set_title(scenario.replace("_"," ").title())
        ax.set_xlabel("Mean absolute change in target score (percentage points)")
        if v.empty: ax.text(.5,.5,"Insufficient repeated observations",ha="center",transform=ax.transAxes)
    fig.tight_layout();fig.savefig(report/"global_evidence_importance.png",dpi=150);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,scenario in zip(axes,("full_evidence","mixed_evidence")):
        v=deletion[deletion.scenario==scenario]
        if len(v):
            agg=v.groupby("removed_groups")[["top_support_drop","random_mean_drop"]].mean()*100
            ax.plot(agg.index,agg.top_support_drop,"o-",label="Highest supporting groups")
            ax.plot(agg.index,agg.random_mean_drop,"s--",label="Random observed groups")
            ax.legend()
        ax.axhline(0,color="#777",linewidth=.8)
        ax.set_title(scenario.replace("_"," ").title())
        ax.set_xlabel("Number of groups removed");ax.set_ylabel("Average target score drop (pp)")
    fig.tight_layout();fig.savefig(report/"deletion_sensitivity.png",dpi=150);plt.close(fig)

    # A deterministic example: first accepted full-evidence validation case, not
    # whichever case produces the most attractive explanation.
    chosen=cases[(cases.scenario=="full_evidence") & (cases.research_accepted==True)]
    if chosen.empty: chosen=cases.iloc[:1]
    case=chosen.iloc[0]
    ex=effects[effects.case_id==case.case_id].sort_values("absolute_delta").tail(12)
    fig,ax=plt.subplots(figsize=(10,6))
    ax.barh(ex.evidence_id,ex.score_delta*100,color=["#0b8591" if v>=0 else "#d97744" for v in ex.score_delta])
    ax.axvline(0,color="#555",linewidth=.8)
    ax.set_title("Research model-score sensitivity: "+str(case.case_id))
    ax.set_xlabel("Original score minus score after deletion (percentage points)")
    fig.tight_layout();fig.savefig(report/"example_local_explanation.png",dpi=150);plt.close(fig)

    result={"status":"completed","quick_mode":quick,"explained_cases":int(len(cases)),
            "observed_group_perturbations":int(len(effects)),
            "distinct_evidence_ids_observed":int(effects.evidence_id.nunique()),
            "lr_logit_reconstruction_cases":int(len(res)),
            "lr_max_absolute_reconstruction_residual":float(res.max()) if len(res) else None,
            "deletion_checks":int(len(deletion)),
            "fraction_top_removal_exceeded_random":float(deletion.top_beats_random.mean()) if len(deletion) else None,
            "mean_top_support_drop":float(deletion.top_support_drop.mean()) if len(deletion) else None,
            "mean_random_drop":float(deletion.random_mean_drop.mean()) if len(deletion) else None,
            "test_records_read":False,"model_or_threshold_changes":False,
            "limitation":summary["limitation"]}
    (report/"explanation_evaluation_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    lines=["# ArogyaMitra AI — Explanation evaluation","",
           "**Research model sensitivity only; not medical causation or diagnostic evidence.**","",
           f"- Explained validation scenarios: {len(cases)}",
           f"- Recorded-group perturbations: {len(effects)}",
           f"- LR raw-logit reconstructions: {len(res)}",
           f"- Maximum absolute reconstruction residual: {result['lr_max_absolute_reconstruction_residual']}",
           f"- Top-vs-random deletion checks: {len(deletion)}",
           f"- Fraction with larger score drop after top-group removal: {result['fraction_top_removal_exceeded_random']}",
           "", "Group-level score effects are conditional on the originally routed model and original temperature. "
           "Removing evidence can create unrealistic inputs. Do not interpret deletion effects as causation "
           "or present offline candidate labels from abstained cases to a patient.",
           "", "The importance report aggregates observed groups in the sampled validation cases; "
           "it is not population-level medical feature importance. Deletion comparison is descriptive and "
           "uses the same perturbation method as the ranking; it is not independent clinical validation.",
           "", summary["limitation"], ""]
    (report/"explanation_report.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(result,indent=2))
    print("EXPLANATION EVALUATION COMPLETED:",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    main(args.quick)
