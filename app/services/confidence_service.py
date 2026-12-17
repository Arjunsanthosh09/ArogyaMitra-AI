"""Numerical confidence measures for research. Not clinical probabilities."""
from __future__ import annotations

import numpy as np


def probability_signals(probabilities):
    """Return row-wise top class, confidence, normalized entropy, and margin."""
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[1] < 2:
        raise ValueError("Expected a probability matrix with at least two classes.")
    if not np.all(np.isfinite(p)) or np.any(p < 0) or np.any(p > 1.000001):
        raise ValueError("Invalid probability values.")
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Probability rows must sum to one.")
    p = p / p.sum(axis=1, keepdims=True)
    top = p.argmax(axis=1)
    top_two = np.partition(p, -2, axis=1)[:, -2:]
    logs = np.zeros_like(p)
    np.log(p, out=logs, where=p > 0)
    entropy = np.clip(-np.sum(p * logs, axis=1) / np.log(p.shape[1]), 0, 1)
    return {
        "prediction": top,
        "confidence": p[np.arange(len(p)), top],
        "margin": top_two[:, 1] - top_two[:, 0],
        "normalized_entropy": entropy,
    }


def model_agreement(predicted_classes, candidate_prediction):
    """Number of base models voting for each candidate's top class."""
    votes = np.asarray(predicted_classes)
    candidate = np.asarray(candidate_prediction)
    if votes.ndim != 2 or votes.shape[1] != len(candidate) or votes.shape[0] != 6:
        raise ValueError("Expected six base-model predictions for every case.")
    return np.sum(votes == candidate[None, :], axis=0)
