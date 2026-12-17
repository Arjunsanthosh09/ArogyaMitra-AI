import json
import hashlib
import time

from pathlib import Path

import numpy as np
from scipy.sparse import load_npz, save_npz


BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

OUTPUT_DIR = PROCESSED_DIR / "overlap_controlled"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset(split):

    X = load_npz(
        PROCESSED_DIR / f"X_{split}.npz"
    ).tocsr()

    y = np.load(
        PROCESSED_DIR / f"y_{split}.npy",
        allow_pickle=False
    )

    if X.shape[0] != len(y):
        raise ValueError("Feature-label mismatch.")

    X.sum_duplicates()
    X.eliminate_zeros()
    X.sort_indices()

    return X, y


def row_signature(X, row_index):

    start = X.indptr[row_index]
    end = X.indptr[row_index + 1]

    indices = X.indices[start:end].astype("<i4")
    values = X.data[start:end].astype("<f4")

    signature = hashlib.sha256()

    signature.update(indices.tobytes())
    signature.update(values.tobytes())

    return signature.digest()


def collect_signatures(X, split):

    signatures = set()

    for row_index in range(X.shape[0]):

        signatures.add(
            row_signature(X, row_index)
        )

        if (row_index + 1) % 100000 == 0:

            print(
                f"[{split.upper()}] "
                f"{row_index + 1:,} rows checked"
            )

    return signatures


def filter_dataset(X, y, excluded, split):

    keep = np.ones(X.shape[0], dtype=bool)

    removed = 0

    for row_index in range(X.shape[0]):

        signature = row_signature(X, row_index)

        if signature in excluded:

            keep[row_index] = False

            removed += 1

    X_filtered = X[keep]

    y_filtered = y[keep]

    save_npz(
        OUTPUT_DIR / f"X_{split}.npz",
        X_filtered,
        compressed=True
    )

    np.save(
        OUTPUT_DIR / f"y_{split}.npy",
        y_filtered,
        allow_pickle=False
    )

    original_classes = set(y.tolist())

    retained_classes = set(y_filtered.tolist())

    summary = {
        "original_rows": int(X.shape[0]),
        "retained_rows": int(X_filtered.shape[0]),
        "removed_rows": removed,
        "removed_percentage": (
            removed / X.shape[0] * 100
        ),
        "total_features": int(X_filtered.shape[1]),
        "retained_classes": len(retained_classes),
        "missing_class_ids": sorted(
            original_classes - retained_classes
        )
    }

    print(f"\n{split.upper()} RESULTS")

    print(json.dumps(summary, indent=4))

    return summary


def main():

    start_time = time.time()

    print("=" * 70)
    print("AROGYAMITRA AI - DATASET OVERLAP CONTROL")
    print("=" * 70)

    # Collect training feature signatures

    X_train, y_train = load_dataset("train")

    train_signatures = collect_signatures(
        X_train,
        "train"
    )

    del X_train
    del y_train

    # Remove training overlap from validation

    X_val, y_val = load_dataset("validation")

    validation_summary = filter_dataset(
        X_val,
        y_val,
        train_signatures,
        "validation"
    )

    # Exclude original validation signatures
    # from the additional test dataset

    validation_signatures = collect_signatures(
        X_val,
        "validation"
    )

    del X_val
    del y_val

    excluded_test_signatures = (
        train_signatures | validation_signatures
    )

    # Remove training and validation overlap
    # from the additional test dataset

    X_test, y_test = load_dataset("test")

    test_summary = filter_dataset(
        X_test,
        y_test,
        excluded_test_signatures,
        "test"
    )

    summary = {
        "project": "ArogyaMitra AI",
        "dataset": "DDXPlus",
        "training_dataset_modified": False,
        "original_datasets_preserved": True,
        "validation": validation_summary,
        "test": test_summary,
        "execution_time_seconds": (
            time.time() - start_time
        ),
        "limitation": (
            "Controls exact encoded feature overlap "
            "only. Does not establish patient-level "
            "independence or clinical validity."
        )
    }

    with open(
        OUTPUT_DIR / "overlap_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(summary, file, indent=4)

    print("\n" + "=" * 70)
    print("DATASET OVERLAP CONTROL COMPLETED")
    print("=" * 70)

    print(json.dumps(summary, indent=4))

    print(f"\nOutput directory: {OUTPUT_DIR}")


if __name__ == "__main__":

    main()