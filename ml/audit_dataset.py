
import ast
import json
import hashlib

from pathlib import Path
from collections import Counter

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "ddxplus"

REPORT_DIR = BASE_DIR / "reports" / "preprocessing"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": "release_train_patients.csv",
    "validation": "release_validate_patients.csv",
    "test": "release_test_patients.csv"
}

CHUNK_SIZE = 25000


def create_signature(age, sex, evidences):

    tokens = sorted(set(ast.literal_eval(evidences)))

    payload = json.dumps(
        [int(age), str(sex), tokens],
        separators=(",", ":")
    )

    return hashlib.blake2b(
        payload.encode("utf-8"),
        digest_size=16
    ).digest()


def audit_split(name, filename):

    print(f"\nAuditing {name.upper()} dataset")

    signatures = {}
    labelled_signatures = set()

    duplicate_rows = 0
    conflicting_rows = 0
    total_rows = 0

    for chunk in pd.read_csv(
        DATASET_DIR / filename,
        chunksize=CHUNK_SIZE,
        usecols=[
            "AGE",
            "SEX",
            "EVIDENCES",
            "PATHOLOGY"
        ]
    ):

        for row in chunk.itertuples(index=False):

            signature = create_signature(
                row.AGE,
                row.SEX,
                row.EVIDENCES
            )

            label = row.PATHOLOGY

            labelled_key = (signature, label)

            if labelled_key in labelled_signatures:
                duplicate_rows += 1

            labelled_signatures.add(labelled_key)

            if signature in signatures:

                if signatures[signature] != label:
                    conflicting_rows += 1

            else:
                signatures[signature] = label

            total_rows += 1

        print(
            f"[{name.upper()}] "
            f"{total_rows:,} rows audited"
        )

    summary = {
        "total_rows": total_rows,
        "unique_feature_signatures": len(signatures),
        "duplicate_labelled_rows": duplicate_rows,
        "rows_conflicting_with_first_label":
            conflicting_rows
    }

    print(json.dumps(summary, indent=4))

    return signatures, summary


def main():

    print("=" * 65)
    print("AROGYAMITRA AI - DATASET AUDIT")
    print("=" * 65)

    all_signatures = {}
    report = {}

    for name, filename in FILES.items():

        signatures, summary = audit_split(
            name,
            filename
        )

        all_signatures[name] = signatures

        report[name] = summary

    comparisons = [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test")
    ]

    report["cross_split_overlap"] = {}

    for first, second in comparisons:

        left = all_signatures[first]
        right = all_signatures[second]

        shared = left.keys() & right.keys()

        same_label = sum(
            left[key] == right[key]
            for key in shared
        )

        result = {
            "shared_feature_signatures": len(shared),
            "same_first_label": same_label,
            "different_first_label":
                len(shared) - same_label
        }

        report["cross_split_overlap"][
            f"{first}_vs_{second}"
        ] = result

    output = REPORT_DIR / "dataset_audit.json"

    with open(output, "w", encoding="utf-8") as file:

        json.dump(report, file, indent=4)

    print("\nFINAL AUDIT REPORT")

    print(json.dumps(report, indent=4))

    print(f"\nReport saved to: {output}")


if __name__ == "__main__":

    main()
