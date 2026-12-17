"""Phase 12.9: locked research-candidate evaluation on reserved DDXPlus test.

Preflight (does not read test records): python ml/evaluate_final_model.py --preflight
One final evaluation: python ml/evaluate_final_model.py

No retraining, model selection, or threshold tuning on test data.
Academic research only; not a clinical diagnostic or triage system.
"""
from __future__ import annotations

import argparse
import ast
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
from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from ml.calibrate_model import (
    N_CLASSES, N_FEATURES, load_validation_dataset, mapping_hash, sha256_file,
    save_json, build_evidence_groups, load_model, model_path, prepare_model_input,
    probability_matrix, apply_temperature, get_patient_groups, metrics as calibration_metrics,
)
from ml.evaluate_uncertainty import (
    BASE_IDS, HYBRID_ID, ROUTING, BUCKET_KEYS, MIN_EVIDENCE,
    load_phase12_7, prepare_partition, policy_mask, probability_signals,
    model_agreement, evidence_bucket, stats,
)

PROCESSED = ROOT / "datasets" / "processed"
RAW_TEST = ROOT / "datasets" / "ddxplus" / "release_test_patients.csv"
REPORT = ROOT / "reports" / "final_evaluation"
PHASE8 = ROOT / "reports" / "uncertainty" / "full"
LOCKED = ROOT / "trained_models" / "uncertainty" / "provisional_research_candidate.json"
EXPECTED_TRAIN_ROWS = 1025602
EXPECTED_VALIDATION_ROWS = 132448
EXPECTED_TEST_ROWS = 134529
TEST_MASK_SEED = 9129
LIMITATION = (
    "DDXPlus is simulated, covers a fixed set of 49 conditions, and has no patient "
    "identifiers. Exact feature-signature separation does not guarantee independent "
    "real patients or external clinical validity. No diagnostic, care or safety "
    "decision is established by this evaluation."
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_locked_policy():
    """Verify all previously locked parameters before loading any test data."""
    validation, y, feature_names, disease_names = load_validation_dataset()
    y = np.asarray(y, dtype=np.int64).reshape(-1)
    if (validation.shape != (len(y), N_FEATURES)
            or not np.array_equal(np.unique(y), np.arange(N_CLASSES))):
        raise ValueError("Unexpected controlled validation matrix.")
    _, _, _, configs, params, provenance, split_hash = load_phase12_7(
        validation, y, feature_names, disease_names)
    source = PHASE8 / "locked_research_policy.json"
    phase8 = read_json(PHASE8 / "uncertainty_summary.json")
    locked = read_json(source)
    candidate = read_json(LOCKED)
    if (phase8.get("status") != "completed" or phase8.get("quick_mode") is not False
            or phase8.get("test_dataset_used") is not False
            or phase8.get("flagged_check_buckets") != []
            or phase8.get("locked_policy_sha256") != sha256_file(source)
            or phase8.get("selected_candidate") != locked.get("selected_candidate")
            or locked.get("selection_partition") != "policy_development"
            or locked.get("research_only") is not True
            or locked.get("quick_mode") is not False
            or locked.get("enabled_for_research") is not True
            or candidate.get("status") != "provisional_requires_reserved_test"
            or candidate.get("clinical_use_permitted") is not False
            or candidate.get("test_dataset_used") is not False):
        raise ValueError("A completed, unflagged Phase 12.8 locked research candidate is required.")
    for key, value in locked.items():
        if key not in candidate or candidate[key] != value:
            raise ValueError("Provisional candidate differs from locked policy: " + key)
    if (locked.get("source_artifacts") != provenance
            or locked.get("calibration_split_sha256") != split_hash
            or locked.get("feature_order_sha256") != mapping_hash(feature_names)
            or locked.get("disease_order_sha256") != mapping_hash(disease_names)
            or locked.get("fixed_hybrid_routing") != ROUTING
            or locked.get("minimum_evidence_groups") != MIN_EVIDENCE):
        raise ValueError("Locked policy provenance mismatch.")
    selected = locked["selected_candidate"]
    if selected not in (*BASE_IDS, HYBRID_ID):
        raise ValueError("Unknown selected candidate.")
    if locked["rules"] != locked["all_candidate_rules"][selected]:
        raise ValueError("Selected rules differ from original candidate rules.")
    if set(locked["rules"]) != set(BUCKET_KEYS):
        raise ValueError("Missing evidence bucket rules.")
    for b in ("1_2", "3_4"):
        if locked["rules"][b].get("enabled") is not False:
            raise ValueError("Insufficient-evidence rules must stay disabled.")
    provenance_record = {
        "selected_candidate": selected,
        "locked_policy_sha256": sha256_file(source),
        "provisional_candidate_sha256": sha256_file(LOCKED),
        "source_artifacts": provenance,
        "feature_order_sha256": mapping_hash(feature_names),
        "disease_order_sha256": mapping_hash(disease_names),
        "test_mask_seed": TEST_MASK_SEED,
        "selection_partition": "policy_development",
    }
    for path in (RAW_TEST, PROCESSED / "X_test.npz", PROCESSED / "y_test.npy",
                 PROCESSED / "X_train.npz", PROCESSED / "X_validation.npz"):
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    print("Locked model, calibration and policy verification: PASSED", flush=True)
    return locked, configs, params, provenance_record, list(feature_names), list(disease_names)


def canonical_matrix(path, rows):
    x = load_npz(path).tocsr()
    if x.shape != (rows, N_FEATURES):
        raise ValueError(f"{path.name}: unexpected shape {x.shape}, expected {(rows, N_FEATURES)}")
    if not np.all(np.isfinite(x.data)):
        raise ValueError(f"{path.name}: non-finite feature values")
    x = x.astype(np.float32, copy=False)
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    return x


def signature(x, i):
    """Canonical full-feature signature; label not included."""
    start, stop = x.indptr[i:i+2]
    # Canonical endian/dtype ensures matching CSR index representations.
    ix = x.indices[start:stop].astype("<i4", copy=False)
    val = x.data[start:stop].astype("<f4", copy=False)
    return (ix.tobytes(), val.tobytes())


def audit_overlap(test):
    """Exclude any full encoded test signature seen in either source split."""
    lookup = {}
    for i in range(test.shape[0]):
        lookup.setdefault(signature(test, i), []).append(i)
    counts = {}
    seen_train = np.zeros(test.shape[0], dtype=bool)
    seen_validation = np.zeros(test.shape[0], dtype=bool)
    for name, rows, mask in (
        ("train", EXPECTED_TRAIN_ROWS, seen_train),
        ("validation", EXPECTED_VALIDATION_ROWS, seen_validation),
    ):
        print(f"Auditing exact signature overlap against original {name} matrix...", flush=True)
        x = canonical_matrix(PROCESSED / f"X_{name}.npz", rows)
        matched = set()
        for i in range(x.shape[0]):
            key = signature(x, i)
            if key in lookup:
                matched.add(key)
            if (i+1) % 250000 == 0:
                print(f"  {i+1:,}/{rows:,} source rows checked", flush=True)
        for key in matched:
            mask[lookup[key]] = True
        counts[f"{name}_matched_unique_signatures"] = len(matched)
        counts[f"test_rows_matching_{name}"] = int(mask.sum())
        del x, matched
    union = seen_train | seen_validation
    info = {
        "method": "exact canonical CSR full encoded feature signature; pathology excluded",
        "original_test_rows": int(test.shape[0]),
        "test_unique_full_signatures": len(lookup),
        "test_duplicate_rows_beyond_unique_signatures": int(test.shape[0]-len(lookup)),
        **counts,
        "test_rows_matching_both": int(np.sum(seen_train & seen_validation)),
        "excluded_test_rows": int(union.sum()),
        "overlap_controlled_test_rows": int((~union).sum()),
        "within_test_duplicates": "retained; patient IDs unavailable",
    }
    if not (~union).any():
        raise ValueError("No overlap-controlled test rows remain.")
    print(json.dumps(info, indent=2), flush=True)
    return ~union, info


def align_test_initial_groups(X, y, feature_names, disease_names, evidence_to_group):
    """Confirm raw CSV and processed test order via exact one-hot feature reconstruction.

    Uses the feature naming convention established in Phase 12.2:
    AGE, SEX_M/F, E_*__PRESENT, E_*__OBSERVED, E_*__VALUE__<value>.
    If a local encoder differs, fail rather than silently misalign rows.
    """
    mapping = {str(name): i for i, name in enumerate(feature_names)}
    if len(mapping) != N_FEATURES or not all(k in mapping for k in ("AGE", "SEX_M", "SEX_F")):
        raise ValueError("Unrecognized demographic feature mapping.")
    disease = {str(name): i for i, name in enumerate(disease_names)}
    if len(disease) != N_CLASSES:
        raise ValueError("Invalid disease order.")
    initial = np.empty(len(y), dtype=np.int64)
    demographic = {mapping["AGE"], mapping["SEX_M"], mapping["SEX_F"]}
    tokens_cache = {}
    offset = 0

    def token_columns(token):
        if token in tokens_cache:
            return tokens_cache[token]
        evidence, sep, value = token.partition("_@_")
        if evidence not in evidence_to_group:
            raise ValueError("Unknown test evidence: " + evidence)
        if sep:
            expected = (evidence + "__OBSERVED", evidence + "__VALUE__" + value)
        else:
            expected = (evidence + "__PRESENT",)
        try:
            cols = tuple(mapping[k] for k in expected)
        except KeyError as exc:
            raise ValueError(f"Unrecognized encoder column {exc}; check feature_names.json and local feature_engineering.py") from exc
        tokens_cache[token] = cols
        return cols

    usecols = ["AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE"]
    for chunk in pd.read_csv(RAW_TEST, usecols=usecols, chunksize=25000):
        for age, sex, label, raw, initial_evidence in chunk[usecols].itertuples(index=False, name=None):
            i = offset
            if i >= len(y) or disease.get(str(label)) != y[i]:
                raise ValueError(f"Raw test pathology/order mismatch at zero-based row {i}")
            if sex not in ("M", "F"):
                raise ValueError(f"Unexpected sex field at row {i}")
            start, stop = X.indptr[i:i+2]
            row = dict(zip(X.indices[start:stop], X.data[start:stop]))
            if (row.get(mapping["AGE"], 0.0) != float(age)
                    or row.get(mapping["SEX_" + sex], 0.0) != 1.0
                    or row.get(mapping["SEX_" + ("F" if sex == "M" else "M")], 0.0) != 0.0):
                raise ValueError(f"Raw test demographic/order mismatch at row {i}")
            tokens = ast.literal_eval(raw)
            if not isinstance(tokens, (list, tuple)) or not all(isinstance(t, str) for t in tokens):
                raise ValueError(f"Invalid raw test evidence at row {i}")
            expected = set()
            raw_groups = set()
            for token in tokens:
                expected.update(token_columns(token))
                raw_groups.add(token.partition("_@_")[0])
            actual = set(row) - demographic
            if expected != actual or any(row[k] != 1.0 for k in actual):
                missing = [feature_names[k] for k in sorted(expected-actual)[:5]]
                extra = [feature_names[k] for k in sorted(actual-expected)[:5]]
                raise ValueError(f"Raw/encoded test mismatch at row {i}; missing={missing}; extra={extra}. "
                                 "Do not regenerate or reorder test data; inspect local encoder.")
            initial_id = str(initial_evidence).partition("_@_")[0]
            if initial_id not in raw_groups or initial_id not in evidence_to_group:
                raise ValueError(f"Initial evidence absent at row {i}")
            initial[i] = evidence_to_group[initial_id]
            offset += 1
        print(f"  Raw test records aligned: {offset:,}", flush=True)
    if offset != len(y):
        raise ValueError("Raw and processed test row count mismatch.")
    return initial


def predict_locked(part, policy, configs, params, feature_names, disease_names):
    """Only compute selected-candidate outputs; all six votes are needed."""
    X, counts, buckets, _ = part
    n = X.shape[0]
    chosen = policy["selected_candidate"]
    p_selected = np.empty((n, N_CLASSES), dtype=np.float64)
    base_pred = np.empty((len(BASE_IDS), n), dtype=np.int64)
    for idx, key in enumerate(BASE_IDS):
        model, bundle = load_model(configs[key], feature_names, disease_names)
        p = probability_matrix(model, prepare_model_input(X, configs[key], bundle))
        for b, name in enumerate(BUCKET_KEYS):
            pick = buckets == b
            if pick.any():
                t = params[key]["buckets"][name]["temperature"]
                p[pick] = apply_temperature(p[pick], t)
        base_pred[idx] = p.argmax(axis=1)
        if chosen == key:
            p_selected[:] = p
        elif chosen == HYBRID_ID:
            route = np.isin(buckets, [i for i, name in enumerate(BUCKET_KEYS) if ROUTING[name] == key])
            p_selected[route] = p[route]
        del model, bundle, p
        print(f"  {key}: {n:,} predictions", flush=True)
    signals = probability_signals(p_selected)
    votes = model_agreement(base_pred, signals["prediction"])
    # Source records verified above; no claim of external or clinical OOD screening.
    d = {"p": p_selected, "signals": signals, "votes": votes, "counts": counts,
         "buckets": buckets, "supported": np.ones(n, dtype=bool)}
    return d, policy_mask(d, policy["rules"])


def metric_row(y, p, pred, accepted):
    if not len(y):
        raise ValueError("Empty evaluation cohort")
    correct = pred == y
    base = stats(correct, accepted)
    classes = np.arange(N_CLASSES)
    precision, recall, f1, support = precision_recall_fscore_support(
        y, pred, labels=classes, zero_division=0)
    ranking = np.argsort(-p, axis=1, kind="stable")
    top3 = float(np.any(ranking[:, :3] == y[:, None], axis=1).mean())
    top5 = float(np.any(ranking[:, :5] == y[:, None], axis=1).mean())
    cal, bins, _ = calibration_metrics(y, p)
    del ranking
    # Macro scores use all 49 fixed labels; balanced accuracy uses present labels.
    return {**base, "balanced_accuracy": float(recall[support > 0].mean()),
            "macro_precision": float(precision.mean()), "macro_recall": float(recall.mean()),
            "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
            "top_3_accuracy": top3, "top_5_accuracy": top5,
            "log_loss": cal["log_loss"], "ece": cal["ece"], "brier_score": cal["brier_score"],
            "mean_confidence": cal["mean_confidence"],
            "high_confidence_entries": cal["high_confidence_entries"],
            "high_confidence_errors": cal["high_confidence_errors"]}, bins


def rows_for_group(y, pred, accepted, mask):
    return stats((pred == y)[mask], accepted[mask])


def collect_scenario(scenario, part, policy, configs, params, names, diseases, y, clean, report):
    d, accepted = predict_locked(part, policy, configs, params, names, diseases)
    pred, p = d["signals"]["prediction"], d["p"]
    _, counts, buckets, budgets = part
    overall, by_bucket, by_budget, by_disease, reliability = [], [], [], [], []
    for cohort, mask in (("original_test", np.ones(len(y), dtype=bool)), ("overlap_controlled", clean)):
        prefix = {"scenario": scenario, "cohort": cohort}
        yy, pp, pr, aa = y[mask], p[mask], pred[mask], accepted[mask]
        row, bins = metric_row(yy, pp, pr, aa)
        overall.append({**prefix, **row})
        reliability += [{**prefix, **b} for b in bins]
        for i, b in enumerate(BUCKET_KEYS):
            pick = (buckets == i) & mask
            by_bucket.append({**prefix, "evidence": b, **rows_for_group(y, pred, accepted, pick)})
        for b in dict.fromkeys(budgets.tolist()):
            pick = (budgets == b) & mask
            by_budget.append({**prefix, "budget": b, **rows_for_group(y, pred, accepted, pick)})
        precision, recall, f1, support = precision_recall_fscore_support(
            yy, pr, labels=np.arange(N_CLASSES), zero_division=0)
        for i, disease in enumerate(diseases):
            pick = (y == i) & mask
            by_disease.append({**prefix, "disease": disease, "precision": float(precision[i]),
                               "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i]),
                               **rows_for_group(y, pred, accepted, pick)})
        cm = confusion_matrix(yy, pr, labels=np.arange(N_CLASSES))
        # Abstention is an additional column, never silently treated as correct.
        selective = np.zeros((N_CLASSES, N_CLASSES+1), dtype=np.int64)
        selective[:, :N_CLASSES] = confusion_matrix(yy[aa], pr[aa], labels=np.arange(N_CLASSES))
        selective[:, -1] = np.bincount(yy[~aa], minlength=N_CLASSES)
        assert cm.sum() == selective.sum() == len(yy)
        folder = report / scenario / cohort
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(cm, index=diseases, columns=diseases).to_csv(folder / "confusion_matrix.csv")
        pd.DataFrame(selective, index=diseases, columns=[*diseases, "ABSTAINED"]).to_csv(
            folder / "selective_confusion_matrix.csv")
        if cohort == "overlap_controlled":
            fig, ax = plt.subplots(figsize=(14, 12))
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
            ax.set(xticks=range(N_CLASSES), yticks=range(N_CLASSES),
                   xticklabels=diseases, yticklabels=diseases, xlabel="Predicted condition",
                   ylabel="Simulated true condition", title=f"{scenario}: row-normalized forced predictions")
            ax.tick_params(axis="x", rotation=90, labelsize=6)
            ax.tick_params(axis="y", labelsize=6)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            fig.savefig(folder / "confusion_matrix.png", dpi=150)
            plt.close(fig)
        del yy, pp, pr, aa
    return overall, by_bucket, by_budget, by_disease, reliability


def check_provenance(record, configs):
    if sha256_file(PHASE8 / "locked_research_policy.json") != record["locked_policy_sha256"]:
        raise RuntimeError("Locked policy changed during evaluation.")
    if sha256_file(LOCKED) != record["provisional_candidate_sha256"]:
        raise RuntimeError("Provisional candidate changed during evaluation.")
    for key, entry in record["source_artifacts"].items():
        cal = ROOT / "trained_models" / "calibration" / "full" / f"{key}.json"
        if (sha256_file(cal) != entry["calibration_sha256"]
                or sha256_file(model_path(configs[key])) != entry["model_sha256"]):
            raise RuntimeError("Source artifact changed during evaluation: " + key)


def run(preflight=False):
    started = time.perf_counter()
    policy, configs, params, record, features, diseases = verify_locked_policy()
    if preflight:
        print("PREFLIGHT PASSED — no reserved test records read.")
        print("Locked candidate:", record["selected_candidate"])
        return
    REPORT.mkdir(parents=True, exist_ok=True)
    if (REPORT / "final_evaluation_summary.json").exists():
        raise RuntimeError("Final evaluation already completed. Preserve the original result; "
                           "do not repeat the test to tune or select models.")
    manifest = REPORT / "evaluation_manifest.json"
    if manifest.exists() and read_json(manifest) != record:
        raise RuntimeError("Prior attempt has different locked artifacts; preserve the original protocol.")
    save_json(manifest, record)  # before reading test records
    print("Loading reserved test dataset for final locked evaluation...", flush=True)
    X = canonical_matrix(PROCESSED / "X_test.npz", EXPECTED_TEST_ROWS)
    y = np.load(PROCESSED / "y_test.npy", allow_pickle=False)
    if (y.ndim != 1 or y.dtype.kind not in "iu" or len(y) != X.shape[0]
            or not np.array_equal(np.unique(y), np.arange(N_CLASSES))):
        raise ValueError("Unexpected test label array.")
    y = y.astype(np.int64, copy=False)
    feature_to_group, evidence_to_group, _ = build_evidence_groups(features)
    initial = align_test_initial_groups(X, y, features, diseases, evidence_to_group)
    clean, overlap = audit_overlap(X)
    save_json(REPORT / "test_overlap_audit.json", overlap)
    np.save(REPORT / "overlap_controlled_test_indices.npy", np.flatnonzero(clean), allow_pickle=False)

    _, full_counts = get_patient_groups(
        X, feature_to_group)
    full_counts = np.asarray(full_counts).reshape(-1)
    full_part = (X, full_counts, evidence_bucket(full_counts), np.full(len(y), "full"))
    print("Evaluating full evidence (frozen model and rules)...", flush=True)
    result = [list(r) for r in collect_scenario("full_evidence", full_part, policy, configs,
                                               params, features, diseases, y, clean, REPORT)]
    print("Evaluating one randomized evidence budget per test row...", flush=True)
    mixed = prepare_partition(X, initial, feature_to_group, TEST_MASK_SEED)
    rows = collect_scenario("mixed_evidence", mixed, policy, configs, params,
                            features, diseases, y, clean, REPORT)
    for target, rr in zip(result, rows):
        target.extend(rr)
    names = ("final_metrics", "evidence_bucket_performance", "evidence_budget_performance",
             "disease_performance", "reliability_bins")
    for name, rr in zip(names, result):
        pd.DataFrame(rr).to_csv(REPORT / f"{name}.csv", index=False)
    check_provenance(record, configs)
    summary = {
        "status": "completed",
        "candidate": policy["selected_candidate"],
        "training_performed": False, "thresholds_modified": False,
        "model_reselected": False, "test_dataset_used": True,
        "primary_cohort": "overlap_controlled",
        "primary_scenarios": ["full_evidence", "mixed_evidence"],
        "overlap": overlap, "results": result[0],
        "test_mask_seed": TEST_MASK_SEED,
        "fixed_research_target_empirical_risk": policy["target_empirical_development_risk"],
        "fixed_min_accepted_per_bucket": policy["min_accepted_per_bucket"],
        "flagged_test_buckets": [r for r in result[1] if r["cohort"] == "overlap_controlled"
            and policy["rules"][r["evidence"]].get("enabled")
            and r["cases"] > 0 and (r["accepted"] < policy["min_accepted_per_bucket"]
                or r["risk"] is None or r["risk"] > policy["target_empirical_development_risk"])],
        "provenance": record, "elapsed_seconds": round(time.perf_counter()-started, 2),
        "clinical_use_permitted": False, "limitation": LIMITATION,
        "note": "One mixed evidence budget per row; full and mixed scenarios reuse the same simulated records. "
                "Do not use test results to choose another model or modify rules; report limitations."
    }
    save_json(REPORT / "final_evaluation_summary.json", summary)
    print("\nFINAL RESERVED TEST EVALUATION COMPLETED")
    print("Candidate:", summary["candidate"])
    print(pd.DataFrame(result[0])[["scenario", "cohort", "cases", "accuracy_all", "coverage",
                                   "accepted_accuracy", "risk", "accepted"]].to_string(index=False))
    print("Reports:", REPORT)
    print("No retraining, model reselection, or threshold modification.")
    print("Academic research only; not for patient use.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true", help="Check prior artifacts; no test record read")
    args = parser.parse_args()
    run(args.preflight)
