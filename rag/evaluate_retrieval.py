"""Evaluate the frozen development threshold on held-out title-target queries.

Optional: grade the entire frozen held-out review pool and evaluate it separately.
The live retrieval config is NEVER overwritten. No clinical accuracy claims.
"""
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
from rag.optimize_retrieval import SELECTION, load_selection
from rag.prepare_retrieval_benchmark import REPORT_DIR, atomic_json
from rag.retrieval_evaluation_runtime import (EvaluationService, POOL_FIELDS, collect, evaluate_threshold,
    identity, metrics_csv_rows, read_reviewed_pool, review_pool, validate_rankings, write_csv)

TEST_SUMMARY = "heldout_summary.json"
TEST_RANKINGS = "heldout_rankings.json"


def comparison(rows, ctx, selected, *, overrides=None):
    baseline = ctx["baseline"]
    choice = selected["selection"]["selected_threshold"]
    return [dict(label=label, threshold=t, **evaluate_threshold(rows, t, ctx["config"]["k_values"],
                    judgments_override=overrides)) for label,t in (("baseline",baseline),("development_selected",choice))]


def base_summary(ctx, selected, selection_hash):
    return dict(project="ArogyaMitra AI", phase="18.7", identity=identity(ctx),
                split="heldout", development_selection_sha256=selection_hash,
                selection=selected["selection"], selected_using_heldout=False,
                baseline_threshold=ctx["baseline"],
                selected_threshold=selected["selection"]["selected_threshold"],
                research_only=True, approved_for_patient_use=False, clinical_accuracy_measured=False)


def evaluate(root, *, reviewed_csv=None, service_factory=EvaluationService):
    root = Path(root).resolve()
    start = perf_counter()
    service = service_factory(root)
    ctx = service.benchmark_context(root)
    startup = (perf_counter()-start)*1000
    out = root / REPORT_DIR
    require((out / SELECTION).is_file(), "Run development optimization before held-out evaluation")
    selection_hash = digest(out / SELECTION)
    selected = load_selection(out, ctx)
    thresholds = (ctx["baseline"], selected["selection"]["selected_threshold"])
    # Lowest grid threshold yields a wider fixed review pool, even when chosen
    # and baseline thresholds are higher. Held-out metrics compare ONLY those two.
    minimum = min(ctx["config"]["thresholds"])
    summary_path = out / TEST_SUMMARY
    header = base_summary(ctx, selected, selection_hash)
    if summary_path.exists():
        frozen = read_json(summary_path)
        require(all(frozen.get(k) == v for k,v in header.items())
                and frozen.get("status") == "heldout_proxy_evaluated", "Held-out report is stale")
        verify_sha(out / TEST_RANKINGS, frozen["rankings_sha256"])
        ranking = read_json(out / TEST_RANKINGS)
        require(ranking["identity"] == identity(ctx) and ranking["split"] == "heldout"
                and ranking["minimum_threshold"] == minimum, "Held-out ranking identity mismatch")
        rows = ranking["rows"]
        validate_rankings(rows, ctx, "heldout", minimum)
        require(frozen["comparison"] == comparison(rows, ctx, selected),
                "Held-out metric replay mismatch")
        verify_sha(out / "heldout_review_pool.csv", frozen["review_pool_sha256"])
        if reviewed_csv is None:
            print("Existing frozen held-out results verified; not reevaluating.")
            return frozen
        # Manual review is a separate report, never feeds back into selection.
        expected = review_pool(rows, ctx)
        reviewed_csv = Path(reviewed_csv).resolve()
        require(reviewed_csv != (out / "heldout_review_pool.csv").resolve(),
                "Copy the review pool before editing it")
        qhash = digest(reviewed_csv)
        overrides = read_reviewed_pool(reviewed_csv, expected)
        reviewed = dict(header, status="heldout_pooled_research_judgments_evaluated",
                        label_type="self_declared_pooled_document_relevance",
                        reviewed_csv_sha256=qhash, heldout_rankings_sha256=frozen["rankings_sha256"],
                        judged_pairs=len(expected), comparison=comparison(rows, ctx, selected, overrides=overrides),
                        human_judgments_supplied=True, clinical_reviewer_verified=False,
                        limitation="Complete supplied pool only; corpus-wide relevance is unknown. Reviewer identity and qualifications not verified.")
        verify_sha(reviewed_csv, qhash)
        verify_sha(out / SELECTION, selection_hash)
        service.check_context(root, ctx)
        atomic_json(out / "heldout_reviewed_summary.json", reviewed, immutable=True)
        return reviewed
    require(reviewed_csv is None, "Run baseline held-out evaluation to create the frozen review pool first")
    rows, latency = collect(service, ctx, "heldout", minimum_threshold=minimum)
    validate_rankings(rows, ctx, "heldout", minimum)
    results = comparison(rows, ctx, selected)
    pool = review_pool(rows, ctx)
    service.check_context(root, ctx)
    verify_sha(out / SELECTION, selection_hash)
    atomic_json(out / TEST_RANKINGS, dict(identity=identity(ctx), split="heldout",
                minimum_threshold=minimum, rows=rows))
    write_csv(out / "heldout_review_pool.csv", pool, POOL_FIELDS)
    flat = []
    for experiment in results:
        for row in metrics_csv_rows([experiment]):
            flat.append(dict(label=experiment["label"], **row))
    write_csv(out / "heldout_comparison.csv", flat, list(flat[0]))
    cov = service.condition_coverage()
    coverage = [dict(**r, any_pending_candidate=bool(r["specific_candidates"] or r["context_candidates"]),
                     accepted_research_mapping=bool(r["reviewed_specific"] or r["reviewed_context"]),
                     approved_for_patient_use=False) for r in cov]
    write_csv(out / "condition_coverage.csv", coverage, list(coverage[0]))
    summary = dict(header, status="heldout_proxy_evaluated", label_type="title_target_proxy",
                   heldout_queries=len(rows), comparison=results, latency=latency,
                   startup_verification_and_model_load_ms=startup,
                   rankings_sha256=digest(out / TEST_RANKINGS),
                   review_pool_sha256=digest(out / "heldout_review_pool.csv"),
                   review_pool_pairs=len(pool), human_judgments_supplied=False,
                   conditions_without_candidate=[r["condition"] for r in coverage if not r["any_pending_candidate"]],
                   limitation="Title target proxy; unknown documents are unjudged, not confirmed irrelevant. Clinical applicability and threshold calibration not established.")
    service.check_context(root, ctx)
    verify_sha(out / SELECTION, selection_hash)
    atomic_json(summary_path, summary, immutable=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--research-only", action="store_true")
    p.add_argument("--reviewed-csv", type=Path, help="Complete graded copy of the frozen held-out review pool")
    args = p.parse_args()
    if not args.research_only:
        p.error("--research-only is required")
    try:
        result = evaluate(args.root, reviewed_csv=args.reviewed_csv)
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
