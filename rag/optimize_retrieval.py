"""Select a provisional threshold on development queries ONLY."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.document_loader import read_json, require, verify_sha
from rag.inspect_medical_datasets import digest
from rag.prepare_retrieval_benchmark import REPORT_DIR, atomic_json
from rag.retrieval_evaluation_runtime import (EvaluationService, choose_threshold, collect,
    evaluate_threshold, identity, metrics_csv_rows, threshold_chart, validate_rankings, write_csv)

SELECTION = "development_selection.json"
DEV_RANKINGS = "development_rankings.json"
DEV_SUMMARY = "development_summary.json"


def load_selection(out, ctx):
    selected = read_json(out / SELECTION)
    require(selected.get("phase") == "18.7" and selected.get("status") == "development_selection_frozen"
            and selected.get("split") == "development" and selected.get("identity") == identity(ctx)
            and selected.get("approved_for_patient_use") is False
            and selected.get("heldout_queries_used") is False, "Stale or invalid threshold selection")
    verify_sha(out / DEV_RANKINGS, selected["rankings_sha256"])
    verify_sha(out / DEV_SUMMARY, selected["summary_sha256"])
    ranking = read_json(out / DEV_RANKINGS)
    config = ctx["config"]
    minimum = min(config["thresholds"])
    require(ranking["identity"] == identity(ctx) and ranking["split"] == "development"
            and ranking["minimum_threshold"] == minimum, "Development ranking identity mismatch")
    validate_rankings(ranking["rows"], ctx, "development", minimum)
    experiments = [dict(threshold=t, **evaluate_threshold(ranking["rows"], t, config["k_values"]))
                   for t in config["thresholds"]]
    expected = choose_threshold(experiments, config, ctx["baseline"])
    summary = read_json(out / DEV_SUMMARY)
    require(summary["identity"] == identity(ctx) and summary["experiments"] == experiments
            and summary["selection"] == expected and selected["selection"] == expected,
            "Development selection replay mismatch")
    return selected


def optimize(root, *, service_factory=EvaluationService):
    root = Path(root).resolve()
    start = perf_counter()
    service = service_factory(root)
    ctx = service.benchmark_context(root)
    startup = (perf_counter()-start)*1000
    out = root / REPORT_DIR
    out.mkdir(parents=True, exist_ok=True)
    if (out / SELECTION).exists():
        result = load_selection(out, ctx)
        print("Existing frozen development selection verified; not retuning.")
        return result
    require(not (out / "heldout_summary.json").exists(),
            "Held-out output already exists. Preserve this experiment; do not retune after seeing held-out results.")
    config = ctx["config"]
    minimum = min(config["thresholds"])
    rows, latency = collect(service, ctx, "development", minimum_threshold=minimum)
    validate_rankings(rows, ctx, "development", minimum)
    experiments = [dict(threshold=t, **evaluate_threshold(rows, t, config["k_values"]))
                   for t in config["thresholds"]]
    choice = choose_threshold(experiments, config, ctx["baseline"])
    summary = dict(project="ArogyaMitra AI", phase="18.7", status="development_proxy_evaluated",
                   identity=identity(ctx), split="development", label_type="title_target_proxy",
                   development_queries=len(rows), heldout_queries_used=False,
                   experiments=experiments, selection=choice, latency=latency,
                   startup_verification_and_model_load_ms=startup,
                   research_only=True, approved_for_patient_use=False, clinical_accuracy_measured=False,
                   limitation="Weak title-target labels; unknown documents are unjudged, and threshold is not clinically calibrated.")
    service.check_context(root, ctx)
    atomic_json(out / DEV_RANKINGS, dict(identity=identity(ctx), split="development",
                minimum_threshold=minimum, rows=rows))
    atomic_json(out / DEV_SUMMARY, summary)
    csv_rows = list(metrics_csv_rows(experiments))
    write_csv(out / "threshold_comparison.csv", csv_rows, list(csv_rows[0]))
    threshold_chart(out / "threshold_comparison.svg", experiments, config["selection_k"])
    selected = dict(phase="18.7", status="development_selection_frozen", split="development",
                    identity=identity(ctx), selection=choice, heldout_queries_used=False,
                    rankings_sha256=digest(out / DEV_RANKINGS), summary_sha256=digest(out / DEV_SUMMARY),
                    research_only=True, approved_for_patient_use=False, clinical_accuracy_measured=False)
    service.check_context(root, ctx)
    atomic_json(out / SELECTION, selected, immutable=True)
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--research-only", action="store_true")
    args = p.parse_args()
    if not args.research_only:
        p.error("--research-only is required")
    try:
        print(json.dumps(optimize(args.root), indent=2, ensure_ascii=True))
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
