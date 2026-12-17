"""Phase 12.7: evidence-aware calibration on DDXPlus validation only.

Run from the ArogyaMitra project root:
    python ml/calibrate_model.py --quick
    python ml/calibrate_model.py

Requires the completed evaluate_models.py and evaluate_partial_symptoms.py.
This is an academic experiment, not a clinical prediction or triage system.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Reuse the exact verified training/inference transformations.
from ml.evaluate_models import (
    MODEL_CONFIGS,
    load_validation_dataset,
    load_model,
    prepare_model_input,
)
from ml.evaluate_partial_symptoms import (
    build_evidence_groups,
    align_initial_evidence,
    get_patient_groups,
    generate_trial_order,
    mask_evidence,
    verify_masking,
)

MODEL_DIR = ROOT / "trained_models"
SEED = 42
N_CLASSES = 49
N_FEATURES = 990
EPS = 1e-12
BATCH = 10000
MIN_PATIENTS = 200
BINS = 15
BUCKETS = (
    ("1_2", 1, 2),
    ("3_4", 3, 4),
    ("5_9", 5, 9),
    ("10_14", 10, 14),
    ("15_plus", 15, float("inf")),
)
BUDGETS = (1, 2, 3, 5, 7, 10, 15)
THRESHOLDS = (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
LIMITATION = (
    "Simulated DDXPlus validation cases only; scores are not clinical "
    "probabilities or triage guidance. The validation set was previously "
    "used for model development. Independent external validation is required."
)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def mapping_hash(names):
    return hashlib.sha256(
        json.dumps(list(names), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def bucket_indices(counts):
    counts = np.asarray(counts)
    if counts.ndim != 1 or not np.all(np.isfinite(counts)):
        raise ValueError("Invalid evidence counts")
    if np.any(counts < 1) or np.any(counts != np.floor(counts)):
        raise ValueError("Evidence group counts must be positive integers")
    return np.searchsorted([2, 4, 9, 14], counts, side="left")


def exact_signature_groups(X):
    """Group identical encoded rows, regardless of pathology label."""
    X = X.tocsr(copy=True)
    X.sum_duplicates()
    X.eliminate_zeros()
    X.sort_indices()
    lookup = {}
    groups = np.empty(X.shape[0], dtype=np.int64)
    for i in range(X.shape[0]):
        start, stop = X.indptr[i:i+2]
        key = (X.indices[start:stop].tobytes(), X.data[start:stop].tobytes())
        groups[i] = lookup.setdefault(key, len(lookup))
    return groups


def quick_sample(indices, y, size, seed):
    """Retain every represented class in quick mode; not for final metrics."""
    if len(indices) <= size:
        return indices
    rng = np.random.default_rng(seed)
    mandatory = np.array([
        rng.choice(indices[y[indices] == c]) for c in np.unique(y[indices])
    ])
    pool = np.setdiff1d(indices, mandatory)
    result = np.concatenate([mandatory, rng.choice(pool, size-len(mandatory), replace=False)])
    return np.sort(result)


def split_validation(X, y, quick=False):
    groups = exact_signature_groups(X)
    split = GroupShuffleSplit(n_splits=20, test_size=0.40, random_state=SEED)
    for fit, assess in split.split(np.zeros(len(y)), y, groups):
        if len(np.unique(y[fit])) == N_CLASSES and len(np.unique(y[assess])) == N_CLASSES:
            break
    else:
        raise RuntimeError("Could not obtain a group-disjoint split with all 49 classes.")
    if quick:
        fit = quick_sample(fit, y, 3000, SEED)
        assess = quick_sample(assess, y, 2000, SEED+1)
    assert not np.intersect1d(groups[fit], groups[assess]).size
    info = {
        "method": "GroupShuffleSplit by exact full encoded feature signature",
        "requested_assessment_group_fraction": 0.40,
        "fit_cases": int(len(fit)),
        "assessment_cases": int(len(assess)),
        "fit_unique_signatures": int(len(np.unique(groups[fit]))),
        "assessment_unique_signatures": int(len(np.unique(groups[assess]))),
        "shared_signatures": 0,
        "seed": SEED,
        "quick": bool(quick),
        "note": "No patient IDs available; similar/partial signatures may still overlap."
    }
    return np.sort(fit), np.sort(assess), info


def prepare_scenarios(X, initial_groups, feature_to_group, trial):
    """Generate realistic *simulated* input budgets, including full evidence."""
    patient_groups, original_counts = get_patient_groups(X, feature_to_group)
    order = generate_trial_order(patient_groups, initial_groups, trial)
    experiments = [
        {"id": f"count_{n}", "label": f"{n} groups", "type": "count", "value": n}
        for n in BUDGETS
    ] + [{"id": "full_100", "label": "Full evidence", "type": "percentage", "value": 1.0}]
    scenarios = []
    for e in experiments:
        masked, retained = mask_evidence(X, feature_to_group, order, original_counts, e)
        retained = np.asarray(retained).reshape(-1)
        verify_masking(X, masked, initial_groups, feature_to_group, retained)
        assert masked.shape == X.shape and len(retained) == X.shape[0]
        scenarios.append((e["id"], masked, bucket_indices(retained)))
        print(f"  {e['id']}: {masked.shape[0]:,} rows", flush=True)
    return scenarios


def probability_matrix(model, X):
    if not np.array_equal(np.asarray(model.classes_), np.arange(N_CLASSES)):
        raise ValueError("Unexpected model class order; do not calibrate.")
    result = np.empty((X.shape[0], N_CLASSES), dtype=np.float64)
    for start in range(0, X.shape[0], BATCH):
        stop = min(start+BATCH, X.shape[0])
        p = np.asarray(model.predict_proba(X[start:stop]), dtype=np.float64)
        if p.shape != (stop-start, N_CLASSES):
            raise ValueError("Unexpected probability shape")
        if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1.000001):
            raise ValueError("Invalid model probabilities")
        total = p.sum(axis=1, keepdims=True)
        if not np.allclose(total, 1.0, atol=1e-5):
            raise ValueError("Prediction rows must sum to one")
        result[start:stop] = p / total
    return result


def apply_temperature(probabilities, temperature):
    """Stable power transform of probabilities; preserves ranking (ties possible)."""
    p = np.asarray(probabilities, dtype=np.float64)
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    if temperature == 1.0:
        return p.copy()
    # Exact zeros remain zero; this avoids inventing support for unseen classes.
    logp = np.full_like(p, -np.inf)
    np.log(p, out=logp, where=p > 0)
    return softmax(logp / temperature, axis=1)


def nll(y, p):
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], EPS)).mean())


def fit_temperature(p, y, unique_patients):
    """Fit T on calibration-fit records, never on assessment or test."""
    baseline = nll(y, p) if len(y) else None
    info = {"fit_entries": int(len(y)), "fit_patients": int(unique_patients),
            "fit_nll_before": baseline, "fit_nll_after": baseline,
            "temperature": 1.0, "status": "identity_insufficient_support"}
    if unique_patients < MIN_PATIENTS or len(np.unique(y)) < 2:
        return info
    logp = np.full(p.shape, -np.inf, dtype=np.float64)
    np.log(p, out=logp, where=p > 0)
    log_eps = np.log(EPS)

    def objective(log_t):
        t = np.exp(log_t)
        total = 0.0
        for start in range(0, len(y), BATCH):
            stop = min(start+BATCH, len(y))
            z = logp[start:stop] / t
            truth = z[np.arange(stop-start), y[start:stop]]
            log_truth = truth - logsumexp(z, axis=1)
            total -= np.maximum(log_truth, log_eps).sum()
        return float(total / len(y))

    result = minimize_scalar(objective, bounds=(np.log(0.05), np.log(20.0)),
                             method="bounded", options={"xatol": 1e-3})
    if result.success and np.isfinite(result.fun) and result.fun + 1e-10 < baseline:
        t = float(np.exp(result.x))
        info.update(temperature=t, fit_nll_after=float(result.fun), status="fitted")
    else:
        info["status"] = "identity_no_fit_improvement"
    return info


def metrics(y, p):
    pred = p.argmax(axis=1)
    correct = pred == y
    conf = p.max(axis=1)
    top_two = np.partition(p, -2, axis=1)[:, -2:]
    margin = top_two[:, 1] - top_two[:, 0]
    entropy = -np.sum(p * np.log(np.maximum(p, EPS)), axis=1) / np.log(N_CLASSES)
    bins = np.minimum((conf * BINS).astype(int), BINS-1)
    records = []
    ece = 0.0
    for b in range(BINS):
        pick = bins == b
        n = int(pick.sum())
        acc = float(correct[pick].mean()) if n else None
        avg = float(conf[pick].mean()) if n else None
        gap = abs(acc-avg) if n else None
        if n:
            ece += n * gap / len(y)
        records.append({"bin": b+1, "lower": b/BINS, "upper": (b+1)/BINS,
                        "entries": n, "accuracy": acc, "confidence": avg, "gap": gap})
    high = conf >= 0.90
    high_errors = int(np.sum(high & ~correct))
    summary = {
        "entries": int(len(y)),
        "accuracy": float(correct.mean()),
        "log_loss": nll(y, p),
        "brier_score": float((np.sum(p*p, axis=1)-2*p[np.arange(len(y)), y]+1).mean()),
        "ece": float(ece),
        "mean_confidence": float(conf.mean()),
        "mean_incorrect_confidence": float(conf[~correct].mean()) if (~correct).any() else None,
        "mean_normalized_entropy": float(entropy.mean()),
        "mean_margin": float(margin.mean()),
        "high_confidence_entries": int(high.sum()),
        "high_confidence_errors": high_errors,
        "high_confidence_error_rate": float(high_errors/high.sum()) if high.any() else None,
    }
    risks = []
    for threshold in THRESHOLDS:
        accepted = conf >= threshold
        n = int(accepted.sum())
        acc = float(correct[accepted].mean()) if n else None
        risks.append({"threshold": threshold, "accepted_entries": n,
                      "abstained_entries": int(len(y)-n), "coverage": n/len(y),
                      "accepted_accuracy": acc, "risk": 1-acc if n else None})
    return summary, records, risks


def collect_fit(model, config, bundle, scenarios, y):
    chunks = [[] for _ in BUCKETS]
    labels = [[] for _ in BUCKETS]
    seen = np.zeros((len(BUCKETS), len(y)), dtype=bool)
    for name, X, bucket in scenarios:
        p = probability_matrix(model, prepare_model_input(X, config, bundle))
        for b in range(len(BUCKETS)):
            pick = bucket == b
            if pick.any():
                chunks[b].append(p[pick])
                labels[b].append(y[pick])
                seen[b, pick] = True
        print(f"  Fit predictions: {name}", flush=True)
    result = {}
    for b, (key, _, _) in enumerate(BUCKETS):
        p = np.concatenate(chunks[b]) if chunks[b] else np.empty((0, N_CLASSES))
        yy = np.concatenate(labels[b]) if labels[b] else np.empty(0, dtype=int)
        result[key] = fit_temperature(p, yy, int(seen[b].sum()))
        chunks[b].clear()
        labels[b].clear()
        print(f"  Bucket {key}: T={result[key]['temperature']:.4f} "
              f"({result[key]['status']})", flush=True)
    return result


def assess_model(model, config, bundle, scenarios, y, fitted):
    model_id = config["id"]
    comparison, reliability, coverage = [], [], []
    pooled_raw = [[] for _ in BUCKETS]
    pooled_y = [[] for _ in BUCKETS]
    for name, X, bucket in scenarios:
        raw = probability_matrix(model, prepare_model_input(X, config, bundle))
        calibrated = raw.copy()
        for b, (key, _, _) in enumerate(BUCKETS):
            pick = bucket == b
            if pick.any():
                calibrated[pick] = apply_temperature(raw[pick], fitted[key]["temperature"])
                pooled_raw[b].append(raw[pick])
                pooled_y[b].append(y[pick])
        for version, p in (("raw", raw), ("calibrated", calibrated)):
            m, _, _ = metrics(y, p)
            comparison.append({"model": model_id, "scope": "scenario",
                               "evidence": name, "version": version, **m})
        print(f"  Assessment predictions: {name}", flush=True)
    for b, (key, _, _) in enumerate(BUCKETS):
        if not pooled_raw[b]:
            continue
        raw = np.concatenate(pooled_raw[b])
        yy = np.concatenate(pooled_y[b])
        pooled_raw[b].clear()
        pooled_y[b].clear()
        calibrated = apply_temperature(raw, fitted[key]["temperature"])
        for version, p in (("raw", raw), ("calibrated", calibrated)):
            prefix = {"model": model_id, "scope": "actual_count_bucket",
                      "evidence": key, "version": version}
            m, bins, risks = metrics(yy, p)
            comparison.append({**prefix, **m})
            reliability.extend({**prefix, **r} for r in bins)
            coverage.extend({**prefix, **r} for r in risks)
    return comparison, reliability, coverage


def charts(report, comp, rel, risk):
    for model_id in comp.model.unique():
        folder = report / str(model_id)
        folder.mkdir(exist_ok=True)
        d = comp[(comp.model == model_id) & (comp.scope == "actual_count_bucket")]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        order = [k for k, _, _ in BUCKETS]
        for ax, metric, name in zip(axes, ("log_loss", "ece"), ("Log loss", "Expected calibration error")):
            table = d.pivot(index="evidence", columns="version", values=metric).reindex(order)
            table[["raw", "calibrated"]].plot.bar(ax=ax, color=["#8493a5", "#087f8c"])
            ax.set_title(name + " (lower is better)")
            ax.set_xlabel("Retained evidence group count")
            ax.tick_params(axis="x", rotation=0)
        fig.suptitle(str(model_id) + " — validation assessment")
        fig.tight_layout()
        fig.savefig(folder / "calibration_metrics.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, (key, _, _) in zip(axes.flat, BUCKETS):
            ax.plot([0, 1], [0, 1], "--", color="#999999")
            for version, color in (("raw", "#8493a5"), ("calibrated", "#087f8c")):
                r = rel[(rel.model == model_id) & (rel.evidence == key)
                        & (rel.version == version) & (rel.entries > 0)]
                ax.plot(r.confidence, r.accuracy, "o-", label=version, color=color)
            ax.set(xlim=(0, 1), ylim=(0, 1), title=key, xlabel="Mean confidence", ylabel="Accuracy")
            ax.legend(fontsize=8)
        axes.flat[-1].axis("off")
        fig.suptitle(str(model_id) + " — reliability by evidence count")
        fig.tight_layout()
        fig.savefig(folder / "reliability_diagrams.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(2, 3, figsize=(13, 8))
        for ax, (key, _, _) in zip(axes.flat, BUCKETS):
            for version, color in (("raw", "#8493a5"), ("calibrated", "#087f8c")):
                r = risk[(risk.model == model_id) & (risk.evidence == key)
                         & (risk.version == version) & (risk.accepted_entries > 0)]
                r = r.sort_values("coverage")
                ax.plot(r.coverage, r.risk, "o-", label=version, color=color)
            ax.set(xlim=(0, 1), ylim=(0, 1), title=key, xlabel="Coverage", ylabel="Error among accepted")
            ax.legend(fontsize=8)
        axes.flat[-1].axis("off")
        fig.suptitle(str(model_id) + " — experimental abstention")
        fig.tight_layout()
        fig.savefig(folder / "coverage_risk.png", dpi=150)
        plt.close(fig)


def model_path(config):
    ext = ".ubj" if config["algorithm"] == "xgboost" else ".joblib"
    return MODEL_DIR / (config["algorithm"] + "_" + config["variant"] + ext)


def run(quick):
    started = time.perf_counter()
    report = ROOT / "reports" / "calibration" / ("quick" if quick else "full")
    params_dir = MODEL_DIR / "calibration" / ("quick" if quick else "full")
    report.mkdir(parents=True, exist_ok=True)
    params_dir.mkdir(parents=True, exist_ok=True)
    # Avoid a stale success marker if a repeated run fails midway.
    (report / "calibration_summary.json").unlink(missing_ok=True)
    print("="*75 + "\nAROGYAMITRA AI — EVIDENCE-AWARE CALIBRATION\n" + "="*75)
    print("QUICK SMOKE TEST" if quick else "FULL VALIDATION CALIBRATION")
    X, y, feature_names, disease_names = load_validation_dataset()
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if X.shape != (len(y), N_FEATURES) or not np.array_equal(np.unique(y), np.arange(N_CLASSES)):
        raise ValueError("Unexpected validation feature count/classes")
    if len(feature_names) != N_FEATURES or len(disease_names) != N_CLASSES:
        raise ValueError("Unexpected mapping dimensions")

    feature_to_group, evidence_to_group, _ = build_evidence_groups(feature_names)
    initial_groups, _, alignment_summary = align_initial_evidence(
        X, y, feature_names, disease_names, feature_to_group, evidence_to_group
    )
    initial_groups = np.asarray(initial_groups)
    fit, assess, split_info = split_validation(X, y, quick)
    save_json(report / "split_summary.json", split_info)
    np.savez_compressed(report / "split_indices.npz", fit=fit, assessment=assess)
    print(json.dumps(split_info, indent=2))
    print("Preparing calibration-fit scenarios...")
    fit_scenarios = prepare_scenarios(X[fit], initial_groups[fit], feature_to_group, 1000)
    print("Preparing separate assessment scenarios...")
    assess_scenarios = prepare_scenarios(X[assess], initial_groups[assess], feature_to_group, 1001)

    all_comp, all_rel, all_risk, all_temp, parameters = [], [], [], [], {}
    for config in MODEL_CONFIGS:
        print("\n" + "="*75 + f"\nMODEL: {config['id']}\n" + "="*75, flush=True)
        model, bundle = load_model(config, feature_names, disease_names)
        path = model_path(config)
        source_hash = sha256_file(path)
        fitted = collect_fit(model, config, bundle, fit_scenarios, y[fit])
        comp, rel, risk = assess_model(model, config, bundle, assess_scenarios, y[assess], fitted)
        if sha256_file(path) != source_hash:
            raise RuntimeError("Source model changed during calibration.")
        parameters[config["id"]] = {
            "schema_version": 1,
            "project": "ArogyaMitra AI",
            "model_id": config["id"],
            "model_file": path.name,
            "model_sha256": source_hash,
            "feature_order_sha256": mapping_hash(feature_names),
            "disease_order_sha256": mapping_hash(disease_names),
            "n_classes": N_CLASSES,
            "n_features": N_FEATURES,
            "method": "probability_power_temperature_preserving_exact_zero",
            "bucket_upper_bounds": [2, 4, 9, 14],
            "buckets": fitted,
            "quick_mode": quick,
            "intended_use": "Academic research only; not approved for clinical use.",
            "thresholds_for_research_only": list(THRESHOLDS),
            "limitation": LIMITATION,
        }
        all_comp.extend(comp)
        all_rel.extend(rel)
        all_risk.extend(risk)
        all_temp.extend({"model": config["id"], "evidence": key, **v} for key, v in fitted.items())
        del model, bundle

    comp, rel, risk = pd.DataFrame(all_comp), pd.DataFrame(all_rel), pd.DataFrame(all_risk)
    comp.to_csv(report / "calibration_comparison.csv", index=False)
    rel.to_csv(report / "reliability_bins.csv", index=False)
    risk.to_csv(report / "coverage_risk.csv", index=False)
    pd.DataFrame(all_temp).to_csv(report / "temperature_comparison.csv", index=False)
    charts(report, comp, rel, risk)
    for model_id, data in parameters.items():
        save_json(params_dir / f"{model_id}.json", data)
    summary = {
        "status": "completed",
        "quick_mode": quick,
        "models": list(parameters),
        "model_count": len(parameters),
        "training_performed": False,
        "test_dataset_used": False,
        "split": split_info,
        "evidence_budgets": list(BUDGETS) + ["full"],
        "fit_mask_trial": 1000,
        "assessment_mask_trial": 1001,
        "temperature_bounds": [0.05, 20.0],
        "minimum_fit_patients_per_bucket": MIN_PATIENTS,
        "probability_zero_floor_for_loss": EPS,
        "calibration_bins": BINS,
        "elapsed_seconds": round(time.perf_counter()-started, 2),
        "limitation": LIMITATION,
        "note": "Each patient can contribute multiple budget scenarios. Entries are not independent patients. No deployment threshold is selected.",
    }
    save_json(report / "calibration_summary.json", summary)
    print("\n" + "="*75)
    print("CALIBRATION COMPLETED")
    print("Reports:", report)
    print("Parameters:", params_dir)
    print("Elapsed seconds:", summary["elapsed_seconds"])
    print("No model retraining. Test data remains reserved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Smoke test on 5,000 validation cases")
    args = parser.parse_args()
    run(args.quick)
