"""Fixed evidence-routing candidate and development/check report reader."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BASE_IDS = ("rf_weighted", "rf_unweighted", "xgb_weighted", "xgb_unweighted",
            "lr_weighted", "lr_unweighted")
HYBRID_ID = "hybrid_evidence_routed"
ROUTING = {
    "1_2": "xgb_weighted",
    "3_4": "xgb_unweighted",
    "5_9": "lr_unweighted",
    "10_14": "lr_unweighted",
    "15_plus": "lr_unweighted",
}


def candidate_probabilities(base, buckets):
    """Construct six single-model candidates plus a predeclared hybrid.

    The hybrid routes rows to component-calibrated probabilities. It is
    not itself separately calibrated or clinically validated.
    """
    if set(base) != set(BASE_IDS):
        raise ValueError("All six base models are required.")
    buckets = np.asarray(buckets)
    if np.any(buckets < 0) or np.any(buckets > 4):
        raise ValueError("Unexpected evidence buckets.")
    if any(p.shape != (len(buckets), 49) for p in base.values()):
        raise ValueError("Invalid model probability dimensions.")
    hybrid = np.empty_like(base[BASE_IDS[0]])
    for i, model_id in enumerate(ROUTING.values()):
        pick = buckets == i
        hybrid[pick] = base[model_id][pick]
    return {**base, HYBRID_ID: hybrid}


def main():
    import pandas as pd
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    report = ROOT / "reports" / "uncertainty" / ("quick" if args.quick else "full")
    summary = json.loads((report / "uncertainty_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise RuntimeError("Run evaluate_uncertainty.py first.")
    table = pd.read_csv(report / "candidate_comparison.csv")
    cols = ["candidate", "partition", "accuracy_all", "coverage",
            "accepted_accuracy", "risk", "accepted"]
    print(table[cols].to_string(index=False))
    print("\nDevelopment-selected candidate:", summary["selected_candidate"])
    print("Assessment is descriptive only; do not select again using it.")
    print("Research only. No test data used.")


if __name__ == "__main__":
    main()
