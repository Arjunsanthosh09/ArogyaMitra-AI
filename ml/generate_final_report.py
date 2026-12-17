"""Generate report and figures from completed Phase 12.9 outputs only."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "reports" / "final_evaluation"


def percent(value):
    return "N/A" if pd.isna(value) else f"{100 * float(value):.2f}%"


def main():
    summary = json.loads((REPORT / "final_evaluation_summary.json").read_text(encoding="utf-8"))
    if (summary.get("status") != "completed" or summary.get("test_dataset_used") is not True
            or summary.get("thresholds_modified") is not False
            or summary.get("model_reselected") is not False):
        raise RuntimeError("Completed locked test evaluation required.")
    df = pd.read_csv(REPORT / "final_metrics.csv")
    primary = df[df.cohort == "overlap_controlled"].set_index("scenario")
    if set(primary.index) != {"full_evidence", "mixed_evidence"}:
        raise ValueError("Missing primary scenario results.")
    o = summary["overlap"]
    lines = [
        "# ArogyaMitra AI — Final reserved test evaluation",
        "",
        f"Research candidate: `{summary['candidate']}`",
        "",
        "**Academic simulated-data evaluation only. Not for clinical use.**",
        "",
        "## Dataset and leakage audit",
        "",
        f"- Original test rows: {o['original_test_rows']:,}",
        f"- Exact full-feature overlap with training or validation: {o['excluded_test_rows']:,}",
        f"- Overlap-controlled primary test rows: {o['overlap_controlled_test_rows']:,}",
        f"- Rows beyond unique test signatures: {o['test_duplicate_rows_beyond_unique_signatures']:,} (retained)",
        "",
        "## Primary and original benchmark results",
        "",
        "| Scenario | Cohort | Cases | Forced accuracy | Balanced accuracy | Macro F1 | Top 3 | Top 5 | Coverage | Accepted accuracy | Accepted error |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in df.itertuples(index=False):
        lines.append(f"| {r.scenario} | {r.cohort} | {r.cases:,} | {percent(r.accuracy_all)} | "
                     f"{percent(r.balanced_accuracy)} | {percent(r.macro_f1)} | "
                     f"{percent(r.top_3_accuracy)} | {percent(r.top_5_accuracy)} | "
                     f"{percent(r.coverage)} | {percent(r.accepted_accuracy)} | {percent(r.risk)} |")
    lines += ["", "Forced accuracy is calculated on every row before abstention. "
              "Accepted accuracy is conditional on passing the frozen rule; coverage is the fraction accepted.",
              "", "## Calibration and abstention", "",
              "| Scenario | Cohort | Log loss | ECE | Brier score | Accepted | Abstained | Accepted errors |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in df.itertuples(index=False):
        lines.append(f"| {r.scenario} | {r.cohort} | {r.log_loss:.4f} | {r.ece:.4f} | "
                     f"{r.brier_score:.4f} | {r.accepted:,} | {r.abstained:,} | {r.errors_accepted:,} |")
    buckets = pd.read_csv(REPORT / "evidence_bucket_performance.csv")
    lines += ["", "## Primary cohort by retained evidence group count", "",
              "| Scenario | Evidence groups | Cases | Coverage | Accepted accuracy | Accepted error |",
              "|---|---|---:|---:|---:|---:|"]
    for r in buckets[buckets.cohort=="overlap_controlled"].itertuples(index=False):
        lines.append(f"| {r.scenario} | {r.evidence} | {r.cases:,} | {percent(r.coverage)} | "
                     f"{percent(r.accepted_accuracy)} | {percent(r.risk)} |")
    lines += ["", "## Frozen research target check", ""]
    flagged = summary["flagged_test_buckets"]
    if flagged:
        lines.append("One or more enabled evidence ranges did not meet the exploratory error/support target:")
        for r in flagged:
            lines.append(f"- {r['scenario']} / {r['evidence']}: accepted {r['accepted']:,}; risk {percent(r['risk'])}.")
    else:
        lines.append("No populated enabled primary evidence range was flagged by the experimental check.")
    lines += ["", "This is descriptive, not a safety guarantee. Thresholds and candidate were not changed. "
              "No additional model selection should be made from these test results.",
              "", "## Limitations", "", summary["limitation"], "",
              "The simulated test split is not an independent clinical population. Full and mixed scenarios "
              "use the same test rows; the mixed scenario allocates one randomized evidence budget per row. "
              "Exact full-feature overlap filtering does not eliminate near-duplicates or all forms of leakage. "
              "Unrepresented conditions and genuine out-of-distribution performance were not evaluated.",
              "", "## Supporting figures", "",
              "- final_metric_comparison.png", "- evidence_coverage_risk.png",
              "- full_evidence/overlap_controlled/confusion_matrix.png",
              "- mixed_evidence/overlap_controlled/confusion_matrix.png", ""]
    (REPORT / "final_model_report.md").write_text("\n".join(lines), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    metrics = primary[["accuracy_all", "coverage", "accepted_accuracy", "macro_f1"]].copy()
    metrics.plot.bar(ax=ax, color=["#5477c5", "#087f8c", "#36a269", "#8493a5"])
    ax.set(ylim=(0,1), ylabel="Proportion", xlabel="", title="Locked candidate on overlap-controlled test data")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(["Forced accuracy","Coverage","Accepted accuracy","Macro F1"])
    fig.tight_layout()
    fig.savefig(REPORT / "final_metric_comparison.png", dpi=150)
    plt.close(fig)
    mixed = buckets[(buckets.cohort=="overlap_controlled") & (buckets.scenario=="mixed_evidence")]
    mixed = mixed.set_index("evidence").reindex(["1_2","3_4","5_9","10_14","15_plus"])
    fig, axes = plt.subplots(1,2,figsize=(12,4.5))
    axes[0].plot(mixed.index, mixed.coverage, "o-", label="Coverage")
    axes[0].plot(mixed.index, mixed.accepted_accuracy, "s--", label="Accepted accuracy")
    axes[0].set(ylim=(0,1), title="Coverage and accepted accuracy")
    axes[0].legend()
    axes[1].plot(mixed.index, mixed.risk, "o-", color="#e07b51", label="Observed accepted error")
    axes[1].axhline(summary["fixed_research_target_empirical_risk"], linestyle="--", color="#555",
                    label="Exploratory development target")
    axes[1].set(ylim=(0, max(.05, float(mixed.risk.fillna(0).max())*1.2)), title="Risk among accepted cases")
    axes[1].legend()
    for ax in axes:
        ax.set_xlabel("Retained evidence groups")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(REPORT / "evidence_coverage_risk.png", dpi=150)
    plt.close(fig)
    print("Final report generated:", REPORT / "final_model_report.md")
    print("No test inference, threshold tuning or model reselection performed.")


if __name__ == "__main__":
    main()
