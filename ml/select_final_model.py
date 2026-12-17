"""Export the provisional development-selected research candidate.

Final test evaluation is a later phase. This script never retrains,
selects on check/test results, or declares a model clinically deployable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    report = ROOT / "reports" / "uncertainty" / "full"
    summary = json.loads((report / "uncertainty_summary.json").read_text(encoding="utf-8"))
    path = report / "locked_research_policy.json"
    policy = json.loads(path.read_text(encoding="utf-8"))
    if (summary.get("status") != "completed" or summary.get("quick_mode") is not False
            or summary.get("test_dataset_used") is not False
            or policy.get("quick_mode") is not False or not policy.get("research_only")
            or policy.get("selection_partition") != "policy_development"
            or summary.get("locked_policy_sha256") != digest(path)
            or summary.get("selected_candidate") != policy.get("selected_candidate")):
        raise RuntimeError("Completed matching full research experiment required.")
    for key, source in policy["source_artifacts"].items():
        if (digest(ROOT / "trained_models" / source["model_file"]) != source["model_sha256"]
            or digest(ROOT / "trained_models" / "calibration" / "full" / f"{key}.json")
                != source["calibration_sha256"]):
            raise RuntimeError("Source model/calibration has changed: " + key)
    split = ROOT / "reports" / "calibration" / "full" / "split_indices.npz"
    if digest(split) != policy["calibration_split_sha256"]:
        raise RuntimeError("Calibration split changed.")
    flagged = summary["flagged_check_buckets"]
    status = ("no_supported_rule" if not policy["enabled_for_research"] else
              "flagged_requires_review" if flagged else "provisional_requires_reserved_test")
    result = {**policy, "status": status, "flagged_check_buckets": flagged,
              "clinical_use_permitted": False, "test_dataset_used": False}
    dest = ROOT / "trained_models" / "uncertainty" / "provisional_research_candidate.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(dest)
    print("Candidate:", policy["selected_candidate"])
    print("Status:", status)
    print("Saved:", dest)
    print("Not a final model. Not for patient use.")


if __name__ == "__main__":
    main()
