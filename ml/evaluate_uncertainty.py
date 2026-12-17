"""Phase 12.8 — academic uncertainty and abstention experiment.

    python ml/evaluate_uncertainty.py --quick
    python ml/evaluate_uncertainty.py

Uses full Phase 12.7 calibration parameters; no training or test data reads.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.model_selection import GroupShuffleSplit

from ml.calibrate_model import (
    MODEL_CONFIGS, N_CLASSES, N_FEATURES, load_validation_dataset, load_model,
    prepare_model_input, exact_signature_groups, quick_sample, mapping_hash,
    model_path, sha256_file, probability_matrix, apply_temperature, save_json,
    build_evidence_groups, align_initial_evidence, get_patient_groups,
    generate_trial_order, mask_evidence, verify_masking, nll,
)
from ml.evaluate_hybrid_model import (
    BASE_IDS, HYBRID_ID, ROUTING, candidate_probabilities,
)
# Import the pure service files without starting the existing Flask app.
# app/__init__.py may connect to MySQL or import routes.
import types

_service_package = "_arogya_research_services"
_service_dir = ROOT / "app" / "services"
_package = types.ModuleType(_service_package)
_package.__path__ = [str(_service_dir)]
sys.modules[_service_package] = _package
from _arogya_research_services.confidence_service import probability_signals, model_agreement
from _arogya_research_services.uncertainty_detection import (
    BUCKET_KEYS, MIN_EVIDENCE, acceptance_mask, evidence_bucket,
)

SEED = 1298
TARGET_RISK = 0.02  # exploratory development-set error target, not safety evidence
MIN_ACCEPTED = 200
BUDGETS = (1, 2, 3, 5, 7, 10, 15, "full")
CONF_GRID = (0.50, 0.70, 0.80, 0.90, 0.95, 0.99)
MARGIN_GRID = (0.0, 0.10, 0.25)
ENTROPY_GRID = (0.35, 0.60, 1.0)
VOTE_GRID = (1, 3, 5)
LIMITATION = (
    "Research on simulated DDXPlus validation records previously used in model "
    "development. No clinical safety, diagnostic probability, OOD detection, "
    "or emergency clearance is established. Do not use for patient decisions."
)


def load_phase12_7(X, y, feature_names, disease_names):
    folder = ROOT / "reports" / "calibration" / "full"
    summary = json.loads((folder / "calibration_summary.json").read_text(encoding="utf-8"))
    if (summary.get("status") != "completed" or summary.get("quick_mode") is not False
            or summary.get("test_dataset_used") is not False
            or set(summary.get("models", [])) != set(BASE_IDS)):
        raise ValueError("Completed full six-model calibration required.")
    path = folder / "split_indices.npz"
    with np.load(path, allow_pickle=False) as archive:
        fit = np.asarray(archive["fit"])
        assess = np.asarray(archive["assessment"])
    both = np.concatenate([fit, assess])
    if (both.dtype.kind not in "iu" or not np.array_equal(
            np.sort(both), np.arange(len(y)))):
        raise ValueError("Calibration split is not an exact validation partition.")
    if (len(fit) != summary["split"]["fit_cases"]
            or len(assess) != summary["split"]["assessment_cases"]):
        raise ValueError("Calibration split count mismatch.")
    groups = exact_signature_groups(X)
    if np.intersect1d(groups[fit], groups[assess]).size:
        raise ValueError("Calibration fit and assessment signatures overlap.")
    configs = {c["id"]: c for c in MODEL_CONFIGS}
    if set(configs) != set(BASE_IDS) or len(MODEL_CONFIGS) != len(BASE_IDS):
        raise ValueError("Unexpected model configuration list.")
    parameters, provenance = {}, {}
    for key in BASE_IDS:
        p = ROOT / "trained_models" / "calibration" / "full" / f"{key}.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        model_file = model_path(configs[key])
        if (d.get("schema_version") != 1 or d.get("model_id") != key
                or d.get("quick_mode") is not False
                or d.get("method") != "probability_power_temperature_preserving_exact_zero"
                or d.get("n_features") != N_FEATURES or d.get("n_classes") != N_CLASSES
                or d.get("bucket_upper_bounds") != [2, 4, 9, 14]
                or d.get("feature_order_sha256") != mapping_hash(feature_names)
                or d.get("disease_order_sha256") != mapping_hash(disease_names)
                or d.get("model_file") != model_file.name
                or d.get("model_sha256") != sha256_file(model_file)
                or set(d.get("buckets", {})) != set(BUCKET_KEYS)):
            raise ValueError(f"{key}: stale or incompatible calibration parameters.")
        for b in BUCKET_KEYS:
            t = float(d["buckets"][b]["temperature"])
            if not np.isfinite(t) or not 0.05 <= t <= 20:
                raise ValueError(f"{key}/{b}: invalid temperature.")
        parameters[key] = d
        provenance[key] = {"model_file": model_file.name,
                           "model_sha256": d["model_sha256"],
                           "calibration_sha256": sha256_file(p)}
    return fit, assess, groups, configs, parameters, provenance, sha256_file(path)


def split_policy(assess, groups, y, quick):
    splitter = GroupShuffleSplit(n_splits=30, test_size=0.40, random_state=SEED)
    for d, c in splitter.split(assess, y[assess], groups[assess]):
        dev, check = assess[d], assess[c]
        if len(np.unique(y[dev])) == N_CLASSES and len(np.unique(y[check])) == N_CLASSES:
            break
    else:
        raise RuntimeError("No group-disjoint policy split with all 49 classes.")
    if quick:
        dev, check = quick_sample(dev, y, 3000, SEED+1), quick_sample(check, y, 2000, SEED+2)
    if np.intersect1d(groups[dev], groups[check]).size:
        raise RuntimeError("Policy development and check signature overlap.")
    return np.sort(dev), np.sort(check)


def prepare_partition(X, initial, feature_to_group, seed):
    """Exactly one randomly allocated evidence budget per validation row."""
    rng = np.random.default_rng(seed)
    assignment = np.empty(X.shape[0], dtype=np.int64)
    assignment[rng.permutation(X.shape[0])] = np.arange(X.shape[0]) % len(BUDGETS)
    blocks, positions, counts, budgets = [], [], [], []
    for b, budget in enumerate(BUDGETS):
        idx = np.flatnonzero(assignment == b)
        if not len(idx):
            continue
        xx, ii = X[idx], initial[idx]
        patient_groups, original = get_patient_groups(xx, feature_to_group)
        order = generate_trial_order(patient_groups, ii, seed + b)
        if budget == "full":
            experiment = {"id": "full_100", "label": "Full", "type": "percentage", "value": 1.0}
        else:
            experiment = {"id": f"count_{budget}", "label": str(budget),
                          "type": "count", "value": budget}
        masked, retained = mask_evidence(xx, feature_to_group, order, original, experiment)
        retained = np.asarray(retained).reshape(-1)
        verify_masking(xx, masked, ii, feature_to_group, retained)
        if masked.shape != xx.shape or len(retained) != len(idx):
            raise ValueError("Invalid masked partition dimensions.")
        blocks.append(masked)
        positions.append(idx)
        counts.append(retained)
        budgets.extend([str(budget)] * len(idx))
        print(f"    budget {budget}: {len(idx):,} cases", flush=True)
    original_positions = np.concatenate(positions)
    restore = np.argsort(original_positions)
    if not np.array_equal(original_positions[restore], np.arange(X.shape[0])):
        raise ValueError("Budget assignment did not cover each case once.")
    masked = vstack(blocks, format="csr")[restore]
    counts = np.concatenate(counts)[restore]
    if not np.all(np.isfinite(masked.data)) or np.any(counts < 1):
        raise ValueError("Unsupported encoded validation inputs.")
    return masked, counts, evidence_bucket(counts), np.asarray(budgets)[restore]


def predict_partition(part, configs, params, feature_names, disease_names):
    X, counts, buckets, budgets = part
    base = {}
    for key in BASE_IDS:
        model, bundle = load_model(configs[key], feature_names, disease_names)
        p = probability_matrix(model, prepare_model_input(X, configs[key], bundle))
        for b, name in enumerate(BUCKET_KEYS):
            pick = buckets == b
            if pick.any():
                p[pick] = apply_temperature(p[pick], params[key]["buckets"][name]["temperature"])
        base[key] = p
        print(f"    {key}: {len(p):,} predictions", flush=True)
        del model, bundle
    candidates = candidate_probabilities(base, buckets)
    flags = np.ones(len(counts), dtype=bool)  # valid masked source records only
    base_pred = np.vstack([base[key].argmax(axis=1) for key in BASE_IDS])
    out = {}
    for key, p in candidates.items():
        signals = probability_signals(p)
        votes = model_agreement(base_pred, signals["prediction"])
        out[key] = {"p": p, "signals": signals, "votes": votes,
                    "counts": counts, "buckets": buckets, "supported": flags}
    return out


def subset(d, pick):
    return {"signals": {k: v[pick] for k, v in d["signals"].items()},
            "votes": d["votes"][pick], "counts": d["counts"][pick],
            "supported": d["supported"][pick]}


def accept(d, rule):
    return acceptance_mask(d["signals"], d["counts"], d["votes"], d["supported"], rule)


def stats(correct, accepted):
    n = int(len(correct))
    a = int(accepted.sum())
    errors = int(np.sum(accepted & ~correct))
    return {"cases": n, "accepted": a, "abstained": n-a,
            "errors_accepted": errors, "coverage": a/n if n else None,
            "accuracy_all": float(correct.mean()) if n else None,
            "accepted_accuracy": 1-errors/a if a else None,
            "risk": errors/a if a else None}


def tune_rules(d, y, min_accepted):
    rules, rows = {}, []
    for b, key in enumerate(BUCKET_KEYS):
        pick = d["buckets"] == b
        dd = subset(d, pick)
        correct = dd["signals"]["prediction"] == y[pick]
        best = {"enabled": False, "reason": "insufficient_evidence" if b < 2 else "no_rule_met_target"}
        best_key = (-1, 0)
        if b >= 2 and len(correct) >= min_accepted:
            for c, m, e, v in itertools.product(CONF_GRID, MARGIN_GRID, ENTROPY_GRID, VOTE_GRID):
                rule = {"enabled": True, "min_confidence": c, "min_margin": m,
                        "max_entropy": e, "min_votes": v}
                mask = accept(dd, rule)
                a = int(mask.sum())
                errors = int(np.sum(mask & ~correct))
                if a >= min_accepted and errors/a <= TARGET_RISK:
                    score = (a, -errors)
                    if score > best_key:
                        best_key, best = score, rule
        rules[key] = best
        row = stats(correct, accept(dd, best))
        rows.append({"evidence": key, **best, **row})
    return rules, rows


def policy_mask(d, rules):
    out = np.zeros(len(d["counts"]), dtype=bool)
    for b, key in enumerate(BUCKET_KEYS):
        pick = d["buckets"] == b
        if pick.any():
            out[pick] = accept(subset(d, pick), rules[key])
    return out


def metrics_rows(candidate, partition, d, y, rules, diseases):
    correct = d["signals"]["prediction"] == y
    mask = policy_mask(d, rules)
    overall = {"candidate": candidate, "partition": partition, **stats(correct, mask),
               "log_loss_all": nll(y, d["p"]),
               "mean_confidence": float(d["signals"]["confidence"].mean()),
               "mean_entropy": float(d["signals"]["normalized_entropy"].mean()),
               "mean_margin": float(d["signals"]["margin"].mean())}
    buckets, classes = [], []
    for b, key in enumerate(BUCKET_KEYS):
        pick = d["buckets"] == b
        buckets.append({"candidate": candidate, "partition": partition,
                        "evidence": key, **stats(correct[pick], mask[pick])})
    for c, name in enumerate(diseases):
        pick = y == c
        classes.append({"candidate": candidate, "partition": partition,
                        "disease": name, **stats(correct[pick], mask[pick])})
    return overall, buckets, classes


def confidence_curves(candidate, partition, d, y):
    correct = d["signals"]["prediction"] == y
    rows = []
    for b, key in enumerate(BUCKET_KEYS):
        pick = d["buckets"] == b
        for t in (0.0, 0.50, 0.70, 0.80, 0.90, 0.95, 0.99):
            a = d["signals"]["confidence"][pick] >= t
            rows.append({"candidate": candidate, "partition": partition,
                         "evidence": key, "threshold": t, **stats(correct[pick], a)})
    return rows



def save_charts(report, overall, buckets, selected):
    d = overall[overall.partition == "policy_check"].set_index("candidate")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    d[["coverage", "accepted_accuracy"]].plot.bar(ax=axes[0], color=["#0b8591", "#5477c5"])
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Locked rules — retrospective check")
    axes[0].tick_params(axis="x", rotation=35)
    d["risk"].plot.bar(ax=axes[1], color="#e88c55")
    axes[1].axhline(TARGET_RISK, linestyle="--", color="#333", label="Development target")
    axes[1].set_title("Error among accepted cases")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(report / "candidate_comparison.png", dpi=150)
    plt.close(fig)
    chosen = buckets[buckets.candidate == selected]
    fig, ax = plt.subplots(figsize=(9, 5))
    for name, group in chosen.groupby("partition", sort=False):
        group = group.set_index("evidence").reindex(BUCKET_KEYS)
        ax.plot(BUCKET_KEYS, group.coverage, "o-", label=f"{name} coverage")
        ax.plot(BUCKET_KEYS, group.accepted_accuracy, "s--", label=f"{name} accepted accuracy")
    ax.set(ylim=(0, 1), xlabel="Available evidence groups", ylabel="Proportion",
           title="Selected research candidate: " + selected)
    ax.legend()
    fig.tight_layout()
    fig.savefig(report / "selected_policy.png", dpi=150)
    plt.close(fig)


def run(quick=False):
    start = time.perf_counter()
    report = ROOT / "reports" / "uncertainty" / ("quick" if quick else "full")
    report.mkdir(parents=True, exist_ok=True)
    (report / "uncertainty_summary.json").unlink(missing_ok=True)
    print("="*70 + "\nAROGYAMITRA AI — PHASE 12.8\n" + "="*70, flush=True)
    X, y, feature_names, disease_names = load_validation_dataset()
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if (X.shape != (len(y), N_FEATURES) or len(feature_names) != N_FEATURES
            or len(disease_names) != N_CLASSES
            or not np.array_equal(np.unique(y), np.arange(N_CLASSES))):
        raise ValueError("Unexpected validation matrix or label order.")
    fit, assess, groups, configs, params, provenance, split_hash = load_phase12_7(
        X, y, feature_names, disease_names)
    dev, check = split_policy(assess, groups, y, quick)
    if np.intersect1d(groups[fit], groups[np.concatenate([dev, check])]).size:
        raise ValueError("Policy and calibration-fitting partitions overlap.")
    split_info = {"calibration_fit_cases": int(len(fit)),
                  "policy_development_cases": int(len(dev)),
                  "policy_check_cases": int(len(check)),
                  "shared_exact_signatures": 0,
                  "development_seed": SEED, "development_mask_seed": SEED+100,
                  "check_mask_seed": SEED+200, "one_budget_per_case": True}
    save_json(report / "policy_split_summary.json", split_info)
    np.savez_compressed(report / "policy_split_indices.npz", development=dev, check=check)
    print(json.dumps(split_info, indent=2))
    feature_to_group, evidence_to_group, _ = build_evidence_groups(feature_names)
    initial, _, _ = align_initial_evidence(
        X, y, feature_names, disease_names, feature_to_group, evidence_to_group)
    initial = np.asarray(initial)
    print("Preparing rule-development cases...")
    part = prepare_partition(X[dev], initial[dev], feature_to_group, SEED+100)
    data = predict_partition(part, configs, params, feature_names, disease_names)
    minimum = 30 if quick else MIN_ACCEPTED
    all_overall, all_buckets, all_classes, all_curves, all_tuning = [], [], [], [], []
    policies = {}
    for key, d in data.items():
        rules, rows = tune_rules(d, y[dev], minimum)
        policies[key] = rules
        all_tuning.extend({"candidate": key, **r} for r in rows)
        overall, buckets, classes = metrics_rows(key, "policy_development", d, y[dev], rules, disease_names)
        all_overall.append(overall)
        all_buckets.extend(buckets)
        all_classes.extend(classes)
        all_curves.extend(confidence_curves(key, "policy_development", d, y[dev]))
    # Rank ONLY by development results, never by retrospective check.
    ranked = sorted(all_overall, key=lambda r: (
        -r["accepted"], r["errors_accepted"], -r["accuracy_all"], r["candidate"]))
    chosen = ranked[0]["candidate"]
    print("Development-selected candidate:", chosen, flush=True)
    policy = {"schema_version": 1, "research_only": True, "quick_mode": quick,
              "selection_partition": "policy_development",
              "selected_candidate": chosen, "enabled_for_research": ranked[0]["accepted"] > 0,
              "selection_criterion": "maximum development accepted cases, then fewer errors, higher all-case accuracy, ID",
              "development_ranking": ranked, "rules": policies[chosen],
              "all_candidate_rules": policies, "fixed_hybrid_routing": ROUTING,
              "target_empirical_development_risk": TARGET_RISK, "min_accepted_per_bucket": minimum,
              "minimum_evidence_groups": MIN_EVIDENCE,
              "feature_order_sha256": mapping_hash(feature_names),
              "disease_order_sha256": mapping_hash(disease_names),
              "calibration_split_sha256": split_hash, "source_artifacts": provenance,
              "limitation": LIMITATION}
    save_json(report / "locked_research_policy.json", policy)
    # Close development phase before examining the separate check partition.
    del data, part, d

    print("Preparing retrospective check cases...")
    part = prepare_partition(X[check], initial[check], feature_to_group, SEED+200)
    data = predict_partition(part, configs, params, feature_names, disease_names)
    for key, d in data.items():
        overall, buckets, classes = metrics_rows(key, "policy_check", d, y[check], policies[key], disease_names)
        all_overall.append(overall)
        all_buckets.extend(buckets)
        all_classes.extend(classes)
        all_curves.extend(confidence_curves(key, "policy_check", d, y[check]))
    overall = pd.DataFrame(all_overall)
    buckets = pd.DataFrame(all_buckets)
    overall.to_csv(report / "candidate_comparison.csv", index=False)
    buckets.to_csv(report / "bucket_performance.csv", index=False)
    pd.DataFrame(all_classes).to_csv(report / "disease_performance.csv", index=False)
    pd.DataFrame(all_curves).to_csv(report / "confidence_threshold_curves.csv", index=False)
    pd.DataFrame(all_tuning).to_csv(report / "threshold_selection.csv", index=False)
    save_charts(report, overall, buckets, chosen)
    check_rows = [r for r in all_buckets if r["candidate"] == chosen and r["partition"] == "policy_check"]
    # A failed or underpowered check is visible; no automatic reselection.
    flagged = [r["evidence"] for r in check_rows if policies[chosen][r["evidence"]].get("enabled")
               and (r["accepted"] < minimum or r["risk"] is None or r["risk"] > TARGET_RISK)]
    for key in BASE_IDS:
        p = ROOT / "trained_models" / "calibration" / "full" / f"{key}.json"
        if (sha256_file(p) != provenance[key]["calibration_sha256"]
                or sha256_file(model_path(configs[key])) != provenance[key]["model_sha256"]):
            raise RuntimeError("Model or calibration artifact changed during evaluation.")
    summary = {"status": "completed", "quick_mode": quick, "training_performed": False,
               "test_dataset_used": False, "selected_candidate": chosen,
               "selection_partition": "policy_development", "split": split_info,
               "candidate_count": len(policies), "target_empirical_development_risk": TARGET_RISK,
               "flagged_check_buckets": flagged, "selected_research_policy_has_coverage": ranked[0]["accepted"] > 0,
               "locked_policy_sha256": sha256_file(report / "locked_research_policy.json"),
               "elapsed_seconds": round(time.perf_counter()-start, 2),
               "limitation": LIMITATION,
               "note": "Check partition is retrospective: prior Phase 12.7 assessment metrics included these cases. One simulated budget per row; no actual patient IDs. No clinical thresholds selected."}
    save_json(report / "uncertainty_summary.json", summary)
    print("\nUNCERTAINTY EVALUATION COMPLETED")
    print("Reports:", report)
    print("Flagged check buckets:", flagged)
    print("No model retraining. Reserved test dataset untouched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.quick)
