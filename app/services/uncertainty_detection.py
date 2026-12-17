"""Research-only uncertainty rules; not an emergency or clinical decision engine."""
from __future__ import annotations

import numpy as np
from .confidence_service import probability_signals

BUCKET_KEYS = ("1_2", "3_4", "5_9", "10_14", "15_plus")
MIN_EVIDENCE = 5
MAX_EVIDENCE = 223


def evidence_bucket(counts):
    x = np.asarray(counts)
    if (not np.all(np.isfinite(x)) or np.any(x < 0)
            or np.any(x > MAX_EVIDENCE) or np.any(x != np.floor(x))):
        raise ValueError("Invalid evidence-group count.")
    return np.searchsorted([2, 4, 9, 14], x, side="left")


def acceptance_mask(signals, counts, votes, input_supported, rule):
    """Vectorized rule used in both policy development and assessment.

    input_supported MUST be supplied by upstream input validation.
    This is not a validated out-of-distribution detector.
    """
    counts = np.asarray(counts)
    votes = np.asarray(votes)
    supported = np.asarray(input_supported)
    conf = np.asarray(signals["confidence"])
    entropy = np.asarray(signals["normalized_entropy"])
    margin = np.asarray(signals["margin"])
    if (conf.ndim != 1 or any(a.shape != conf.shape
            for a in (counts, votes, supported, entropy, margin))):
        raise ValueError("Uncertainty inputs must have matching vector shapes.")
    if (supported.dtype.kind != "b" or np.any(votes < 0) or np.any(votes > 6)
            or np.any(votes != np.floor(votes))):
        raise ValueError("Invalid supported-input flags or vote counts.")
    evidence_bucket(counts)
    if not rule.get("enabled", False):
        return np.zeros(conf.shape, dtype=bool)
    c, m, e, v = (float(rule[k]) for k in (
        "min_confidence", "min_margin", "max_entropy", "min_votes"))
    if not (0 <= c <= 1 and 0 <= m <= 1 and 0 <= e <= 1 and 1 <= v <= 6
            and v == int(v)):
        raise ValueError("Invalid uncertainty rule.")
    return (
        supported & (counts >= MIN_EVIDENCE)
        & np.isfinite(conf) & np.isfinite(margin) & np.isfinite(entropy)
        & (conf >= c) & (margin >= m) & (entropy <= e) & (votes >= v)
    )


def evaluate_research_case(probabilities, evidence_count, agreement_votes,
                           *, input_supported, rules):
    """Single-case adapter; never provides diagnosis, treatment, or triage.

    A caller must validate inputs and separately screen emergency red flags.
    A pass only means a numerical research rule was satisfied.
    """
    if not isinstance(input_supported, (bool, np.bool_)):
        raise ValueError("Explicit boolean input_supported required.")
    count = np.asarray([evidence_count])
    bucket = BUCKET_KEYS[int(evidence_bucket(count)[0])]
    s = probability_signals(probabilities)
    if len(s["confidence"]) != 1:
        raise ValueError("Expected exactly one research case.")
    rule = rules.get(bucket, {"enabled": False})
    ok = acceptance_mask(s, count, np.asarray([agreement_votes]),
                         np.asarray([input_supported]), rule)[0]
    reasons = []
    if not input_supported:
        reasons.append("unsupported_or_unrecognized_input")
    if evidence_count < MIN_EVIDENCE:
        reasons.append("insufficient_evidence")
    if not rule.get("enabled", False):
        reasons.append("no_locked_rule_for_bucket")
    elif not ok and not reasons:
        if s["confidence"][0] < rule["min_confidence"]:
            reasons.append("low_model_confidence")
        if s["margin"][0] < rule["min_margin"]:
            reasons.append("small_probability_margin")
        if s["normalized_entropy"][0] > rule["max_entropy"]:
            reasons.append("high_predictive_entropy")
        if agreement_votes < rule["min_votes"]:
            reasons.append("model_disagreement")
    return {
        "research_status": "rule_satisfied" if ok else "abstained",
        "evidence_bucket": bucket,
        "reasons": reasons,
        "confidence": float(s["confidence"][0]),
        "margin": float(s["margin"][0]),
        "normalized_entropy": float(s["normalized_entropy"][0]),
        "agreement_votes": int(agreement_votes),
        "clinical_use_permitted": False,
    }
