"""Research-only model explanations, independent of Flask and MySQL.

Group ablation is a model sensitivity experiment, not causal evidence,
a medical explanation, or a validated clinical decision.
"""
from __future__ import annotations

from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix, vstack

LIMITATION = (
    "Explanation of a statistical model on an encoded input. Removing an "
    "evidence group is a mathematical perturbation that may create an "
    "implausible record. Scores, attributions and directions are not "
    "clinical evidence, causation, diagnosis, or treatment recommendations."
)


def checked_row(row, feature_to_group):
    x = csr_matrix(row, dtype=np.float32, copy=True)
    groups = np.asarray(feature_to_group)
    if x.shape != (1, len(groups)) or groups.ndim != 1 or groups.dtype.kind not in "iu":
        raise ValueError("Expected one encoded row and matching integer group mapping.")
    if not np.all(np.isfinite(x.data)):
        raise ValueError("Nonfinite encoded features.")
    x.sum_duplicates()
    x.eliminate_zeros()
    x.sort_indices()
    return x, groups


def observed_groups(row, feature_to_group):
    x, groups = checked_row(row, feature_to_group)
    present = groups[x.indices]
    return np.unique(present[present >= 0])


def remove_groups(row, feature_to_group, group_ids):
    """Zero every feature in selected observed groups; retain demographics."""
    x, groups = checked_row(row, feature_to_group)
    requested = np.asarray(list(group_ids), dtype=int)
    present = observed_groups(x, groups)
    if np.any(requested < 0) or not np.all(np.isin(requested, present)):
        raise ValueError("Only observed non-demographic groups may be removed.")
    keep = ~np.isin(groups[x.indices], requested)
    values = x.data[keep]
    indices = x.indices[keep]
    return csr_matrix((values, indices, np.array([0, len(values)])), shape=x.shape)


def checked_probabilities(predict, matrix):
    p = np.asarray(predict(matrix), dtype=np.float64)
    if (p.ndim != 2 or p.shape[0] != matrix.shape[0] or p.shape[1] < 2
            or not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1.000001)
            or not np.allclose(p.sum(axis=1), 1.0, atol=1e-6)):
        raise ValueError("Predictor returned invalid probability rows.")
    return p / p.sum(axis=1, keepdims=True)


def group_ablation(row, feature_to_group, fixed_predict):
    """Compute score changes for a fixed target, model route and temperature.

    A positive delta means the original encoded group increased the target
    score relative to deleting it. Negative means deleting raised the score.
    """
    x, groups = checked_row(row, feature_to_group)
    present = observed_groups(x, groups)
    if not len(present):
        raise ValueError("No observed evidence groups to explain.")
    variants = [x] + [remove_groups(x, groups, [g]) for g in present]
    scores = checked_probabilities(fixed_predict, vstack(variants, format="csr"))
    baseline = scores[0]
    top = np.argsort(-baseline, kind="stable")
    target, runner = int(top[0]), int(top[1])
    rows = []
    for g, p in zip(present, scores[1:]):
        delta = float(baseline[target] - p[target])
        rows.append({
            "group_id": int(g), "baseline_score": float(baseline[target]),
            "score_without_group": float(p[target]), "score_delta": delta,
            "absolute_delta": abs(delta),
            "direction": ("supports_model_score" if delta > 1e-8 else
                          "opposes_model_score" if delta < -1e-8 else "no_measurable_change"),
            "top_class_changes": bool(p.argmax() != target),
            "new_top_class_id": int(p.argmax()),
        })
    rows.sort(key=lambda r: (-r["absolute_delta"], r["group_id"]))
    return {"target_class_id": target, "runner_up_class_id": runner,
            "baseline_probabilities": baseline, "contributions": rows,
            "observed_group_count": int(len(present)), "limitation": LIMITATION}


def deletion_check(row, feature_to_group, fixed_predict, explanation, seed, random_repeats=5):
    """Compare deleting top positive-score groups versus random observed groups.

    Same number of removed groups, same original target/route/temperature.
    Only empirical model sensitivity; not a validation of clinical explanations.
    """
    present = observed_groups(row, feature_to_group)
    positives = sorted((r for r in explanation["contributions"] if r["score_delta"] > 1e-8),
                       key=lambda r: (-r["score_delta"], r["group_id"]))
    if not positives:
        return []
    rng = np.random.default_rng(seed)
    target = explanation["target_class_id"]
    base = float(explanation["baseline_probabilities"][target])
    result = []
    for k in sorted(set(min(n, len(positives)) for n in (1, 3, 5))):
        chosen = [r["group_id"] for r in positives[:k]]
        random_sets = [rng.choice(present, size=k, replace=False).tolist()
                       for _ in range(random_repeats)]
        variants = [remove_groups(row, feature_to_group, chosen)] + [
            remove_groups(row, feature_to_group, ids) for ids in random_sets]
        p = checked_probabilities(fixed_predict, vstack(variants, format="csr"))
        top_drop = base - float(p[0, target])
        random_drop = base - float(p[1:, target].mean())
        result.append({"removed_groups": k, "top_support_drop": top_drop,
                       "random_mean_drop": random_drop, "difference": top_drop-random_drop,
                       "top_removal_changed_class": bool(p[0].argmax()!=target),
                       "random_repeats": random_repeats})
    return result


def linear_logit_explanation(prepared_row, coef, intercept, decision_scores,
                             target, runner, feature_to_group, feature_names):
    """Exact additive decomposition of the raw LR target/runner-up logit gap.

    Uses the actual preprocessed row (including age scaling). Not a
    decomposition of probabilities and not a clinical attribution.
    """
    x = csr_matrix(prepared_row, dtype=np.float64)
    x.sum_duplicates(); x.eliminate_zeros()
    coef = np.asarray(coef, dtype=np.float64)
    intercept = np.asarray(intercept, dtype=np.float64)
    decision = np.asarray(decision_scores, dtype=np.float64).reshape(-1)
    groups = np.asarray(feature_to_group)
    if (x.shape != (1,len(feature_names)) or coef.shape != (len(decision),len(feature_names))
            or intercept.shape != decision.shape or groups.shape != (len(feature_names),)
            or target == runner or min(target,runner)<0 or max(target,runner)>=len(decision)):
        raise ValueError("Incompatible linear model dimensions.")
    gap_coef = coef[target]-coef[runner]
    gap_intercept = float(intercept[target]-intercept[runner])
    expected = float(decision[target]-decision[runner])
    totals = defaultdict(float)
    for col, value in zip(x.indices, x.data):
        g = int(groups[col])
        name = f"group:{g}" if g >= 0 else f"demographic:{feature_names[col]}"
        totals[name] += float(value*gap_coef[col])
    reconstructed = gap_intercept + sum(totals.values())
    residual = reconstructed-expected
    if not np.isclose(reconstructed, expected, rtol=1e-6, atol=2e-4):
        raise ValueError(f"Failed raw-logit reconstruction: residual={residual}")
    contributions = [{"component": k, "raw_logit_gap_contribution": v,
                      "absolute_contribution": abs(v)} for k,v in totals.items()]
    contributions.sort(key=lambda r:(-r["absolute_contribution"],r["component"]))
    return {"raw_logit_gap": expected, "intercept_gap": gap_intercept,
            "reconstructed_raw_logit_gap": reconstructed, "residual": residual,
            "contributions": contributions}


def describe_effects(explanation, evidence_labels, max_items=4):
    """Neutral, user-readable statistical explanation, not clinical advice."""
    result = []
    for r in explanation["contributions"][:max_items]:
        label = str(evidence_labels.get(r["group_id"], f"Evidence group {r['group_id']}"))
        delta = r["score_delta"] * 100
        if abs(delta) < 0.005:
            message = f"Removing recorded group '{label}' did not materially change this model score."
        else:
            verb = "decreased" if delta > 0 else "increased"
            message = (f"Removing recorded group '{label}' {verb} the fixed candidate's "
                       f"model score by {abs(delta):.2f} percentage points.")
        result.append(message)
    return result
