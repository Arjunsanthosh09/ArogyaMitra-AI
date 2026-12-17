
import json
import time

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from scipy.sparse import (
    save_npz,
    load_npz,
    vstack
)

from sklearn.utils.class_weight import (
    compute_class_weight
)

from feature_engineering import EvidenceEncoder


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "ddxplus"

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

REPORT_DIR = BASE_DIR / "reports" / "preprocessing"

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHUNK_SIZE = 25000

FILES = {
    "train": "release_train_patients.csv",
    "validation": "release_validate_patients.csv",
    "test": "release_test_patients.csv"
}

REQUIRED_COLUMNS = [
    "AGE",
    "SEX",
    "EVIDENCES",
    "PATHOLOGY"
]


# ==========================================
# TERMINAL UTILITIES
# ==========================================

def print_section(title):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)


def save_json(data, file_path):

    with open(
        file_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


# ==========================================
# VERIFY DATASET FILES
# ==========================================

def verify_files():

    print_section("1. VERIFYING DATASET FILES")

    required_files = [
        DATASET_DIR / filename
        for filename in FILES.values()
    ]

    required_files.append(
        DATASET_DIR / "release_evidences.json"
    )

    required_files.append(
        DATASET_DIR / "release_conditions.json"
    )

    for file_path in required_files:

        if not file_path.is_file():

            raise FileNotFoundError(file_path)

        print(f"[FOUND] {file_path.name}")


# ==========================================
# CREATE DISEASE LABEL MAPPING
# ==========================================

def create_disease_mapping():

    print_section("2. CREATING DISEASE LABEL MAPPING")

    disease_counts = Counter()

    train_file = DATASET_DIR / FILES["train"]

    for chunk in pd.read_csv(
        train_file,
        usecols=["PATHOLOGY"],
        chunksize=CHUNK_SIZE
    ):

        if chunk["PATHOLOGY"].isna().any():

            raise ValueError(
                "Missing training disease label."
            )

        disease_counts.update(
            chunk["PATHOLOGY"].tolist()
        )

    disease_names = sorted(
        disease_counts.keys()
    )

    disease_to_id = {
        disease: index
        for index, disease
        in enumerate(disease_names)
    }

    id_to_disease = {
        str(index): disease
        for disease, index
        in disease_to_id.items()
    }

    mapping = {
        "number_of_classes": len(disease_names),
        "disease_to_id": disease_to_id,
        "id_to_disease": id_to_disease,
        "training_class_counts": dict(disease_counts)
    }

    print(
        f"Total disease classes: "
        f"{len(disease_names)}"
    )

    for disease, index in disease_to_id.items():

        print(f"{index:2d} -> {disease}")

    save_json(
        mapping,
        PROCESSED_DIR / "disease_mapping.json"
    )

    return disease_to_id


# ==========================================
# PROCESS DATASET SPLIT
# ==========================================

def process_split(
    split_name,
    encoder,
    disease_to_id
):

    print_section(
        f"PROCESSING {split_name.upper()} DATASET"
    )

    file_path = DATASET_DIR / FILES[split_name]

    feature_chunks = []

    label_chunks = []

    total_rows = 0

    disease_counts = Counter()

    start_time = time.time()

    for chunk_number, chunk in enumerate(

        pd.read_csv(
            file_path,
            usecols=REQUIRED_COLUMNS,
            chunksize=CHUNK_SIZE
        ),

        start=1
    ):

        # Validate required fields

        if chunk[REQUIRED_COLUMNS].isna().any().any():

            raise ValueError(
                f"Missing values in {split_name}, "
                f"chunk {chunk_number}"
            )

        # Validate disease labels

        unknown_diseases = (
            set(chunk["PATHOLOGY"])
            - set(disease_to_id)
        )

        if unknown_diseases:

            raise ValueError(
                f"Unknown disease labels: "
                f"{unknown_diseases}"
            )

        # Encode input features

        patients = chunk[
            ["AGE", "SEX", "EVIDENCES"]
        ].itertuples(
            index=False,
            name=None
        )

        try:

            X_chunk = encoder.transform(patients)

        except ValueError as error:

            raise ValueError(
                f"Encoding failed in {split_name}, "
                f"chunk {chunk_number}: {error}"
            ) from error

        # Encode target labels

        y_chunk = chunk["PATHOLOGY"].map(
            disease_to_id
        ).to_numpy(
            dtype=np.int32
        )

        if X_chunk.shape[0] != len(y_chunk):

            raise ValueError(
                "Feature and label count mismatch."
            )

        feature_chunks.append(X_chunk)

        label_chunks.append(y_chunk)

        disease_counts.update(
            chunk["PATHOLOGY"].tolist()
        )

        total_rows += len(chunk)

        print(
            f"[{split_name.upper()}] "
            f"Chunk {chunk_number} | "
            f"{total_rows:,} rows processed"
        )

    if not feature_chunks:

        raise ValueError(
            f"Empty dataset split: {split_name}"
        )

    # Combine sparse feature matrices

    print("\nCombining sparse feature matrices...")

    X = vstack(
        feature_chunks,
        format="csr",
        dtype=np.float32
    )

    feature_chunks.clear()

    # Combine target labels

    y = np.concatenate(
        label_chunks
    ).astype(np.int32)

    label_chunks.clear()

    # Final validation

    if X.shape[0] != len(y):

        raise ValueError(
            "Final feature and label mismatch."
        )

    if X.shape[1] != encoder.feature_count:

        raise ValueError(
            "Unexpected feature count."
        )

    if not np.isfinite(X.data).all():

        raise ValueError(
            "Non-finite feature values detected."
        )

    # Save processed features

    X_file = PROCESSED_DIR / (
        f"X_{split_name}.npz"
    )

    y_file = PROCESSED_DIR / (
        f"y_{split_name}.npy"
    )

    print("\nSaving processed dataset...")

    save_npz(
        X_file,
        X,
        compressed=True
    )

    np.save(
        y_file,
        y,
        allow_pickle=False
    )

    # Calculate matrix statistics

    total_cells = X.shape[0] * X.shape[1]

    density = (
        X.nnz / total_cells
        if total_cells else 0
    )

    sparse_memory = (
        X.data.nbytes
        + X.indices.nbytes
        + X.indptr.nbytes
    )

    dense_memory = (
        total_cells
        * np.dtype(np.float32).itemsize
    )

    elapsed = time.time() - start_time

    summary = {
        "split": split_name,
        "total_rows": int(X.shape[0]),
        "total_features": int(X.shape[1]),
        "total_classes": len(disease_counts),
        "matrix_format": "CSR",
        "feature_dtype": str(X.dtype),
        "label_dtype": str(y.dtype),
        "non_zero_values": int(X.nnz),
        "density_percentage": density * 100,
        "sparsity_percentage": (1 - density) * 100,
        "sparse_memory_mb":
            sparse_memory / (1024 ** 2),
        "equivalent_dense_memory_mb":
            dense_memory / (1024 ** 2),
        "feature_file_size_mb":
            X_file.stat().st_size / (1024 ** 2),
        "label_file_size_mb":
            y_file.stat().st_size / (1024 ** 2),
        "disease_distribution": dict(disease_counts),
        "processing_time_seconds": elapsed
    }

    save_json(
        summary,
        REPORT_DIR / f"{split_name}_summary.json"
    )

    print("\nProcessing summary:")

    print(f"Feature shape: {X.shape}")

    print(f"Label shape: {y.shape}")

    print(f"Feature data type: {X.dtype}")

    print(f"Non-zero values: {X.nnz:,}")

    print(
        f"Sparsity: "
        f"{summary['sparsity_percentage']:.2f}%"
    )

    print(
        f"Feature file size: "
        f"{summary['feature_file_size_mb']:.2f} MB"
    )

    print(
        f"Processing time: {elapsed:.2f} seconds"
    )

    print(f"Saved: {X_file.name}")

    print(f"Saved: {y_file.name}")

    return summary


# ==========================================
# CALCULATE CLASS WEIGHTS
# ==========================================

def calculate_class_weights(disease_to_id):

    print_section("CALCULATING TRAINING CLASS WEIGHTS")

    y_train = np.load(
        PROCESSED_DIR / "y_train.npy",
        allow_pickle=False
    )

    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_train
    )

    id_to_disease = {
        index: disease
        for disease, index
        in disease_to_id.items()
    }

    class_weights = {}

    for class_id, weight in zip(
        classes,
        weights
    ):

        class_weights[str(int(class_id))] = float(
            weight
        )

        print(
            f"{id_to_disease[int(class_id)]:35s}"
            f"Weight: {weight:.4f}"
        )

    save_json(
        class_weights,
        PROCESSED_DIR / "class_weights.json"
    )

    print("\nClass weights saved successfully.")

    return class_weights


# ==========================================
# VERIFY GENERATED DATASETS
# ==========================================

def verify_processed_files(
    feature_count,
    class_count
):

    print_section("VERIFYING PROCESSED DATASETS")

    verification = {}

    for split_name in FILES:

        X = load_npz(
            PROCESSED_DIR / f"X_{split_name}.npz"
        )

        y = np.load(
            PROCESSED_DIR / f"y_{split_name}.npy",
            allow_pickle=False
        )

        if X.shape[0] != y.shape[0]:

            raise ValueError(
                f"{split_name}: Row count mismatch."
            )

        if X.shape[1] != feature_count:

            raise ValueError(
                f"{split_name}: Feature count mismatch."
            )

        if X.dtype != np.float32:

            raise ValueError(
                f"{split_name}: Incorrect feature dtype."
            )

        if y.dtype != np.int32:

            raise ValueError(
                f"{split_name}: Incorrect label dtype."
            )

        if not np.isfinite(X.data).all():

            raise ValueError(
                f"{split_name}: Invalid feature values."
            )

        if y.min() < 0 or y.max() >= class_count:

            raise ValueError(
                f"{split_name}: Invalid disease labels."
            )

        if len(np.unique(y)) != class_count:

            raise ValueError(
                f"{split_name}: Missing disease classes."
            )

        verification[split_name] = {
            "feature_shape": list(X.shape),
            "label_shape": list(y.shape),
            "status": "passed"
        }

        print(
            f"[PASSED] {split_name.upper()} | "
            f"X: {X.shape} | y: {y.shape}"
        )

        del X
        del y

    return verification


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    start_time = time.time()

    print_section(
        "AROGYAMITRA AI - DDXPLUS PREPROCESSING"
    )

    # Remove previous completion marker

    summary_file = (
        PROCESSED_DIR / "preprocessing_summary.json"
    )

    if summary_file.exists():

        summary_file.unlink()

    # Verify raw files

    verify_files()

    # Initialise reusable feature encoder

    print_section("INITIALISING FEATURE ENCODER")

    encoder = EvidenceEncoder.from_json(
        DATASET_DIR / "release_evidences.json"
    )

    print(
        f"Evidence definitions: "
        f"{len(encoder.metadata)}"
    )

    print(
        f"Total numerical features: "
        f"{encoder.feature_count}"
    )

    encoder.save_mappings(PROCESSED_DIR)

    # Create target label mapping

    disease_to_id = create_disease_mapping()

    # Process original dataset splits

    results = {}

    for split_name in FILES:

        results[split_name] = process_split(
            split_name,
            encoder,
            disease_to_id
        )

    # Calculate training class weights

    class_weights = calculate_class_weights(
        disease_to_id
    )

    # Verify generated files

    verification = verify_processed_files(
        encoder.feature_count,
        len(disease_to_id)
    )

    # Generate final summary

    elapsed = time.time() - start_time

    summary = {
        "project": "ArogyaMitra AI",
        "dataset": "DDXPlus",
        "status": "completed",
        "total_patients": sum(
            result["total_rows"]
            for result in results.values()
        ),
        "total_evidence_definitions":
            len(encoder.metadata),
        "total_features":
            encoder.feature_count,
        "total_disease_classes":
            len(disease_to_id),
        "matrix_format": "CSR",
        "feature_dtype": "float32",
        "label_dtype": "int32",
        "target_column": "PATHOLOGY",
        "input_columns": [
            "AGE",
            "SEX",
            "EVIDENCES"
        ],
        "excluded_columns": [
            "PATHOLOGY",
            "DIFFERENTIAL_DIAGNOSIS",
            "INITIAL_EVIDENCE"
        ],
        "original_splits_preserved": True,
        "records_removed": 0,
        "class_weights": class_weights,
        "dataset_splits": results,
        "verification": verification,
        "total_processing_time_seconds": elapsed,
        "limitation": (
            "Simulated patient dataset. "
            "Not clinically validated."
        )
    }

    save_json(
        summary,
        summary_file
    )

    save_json(
        summary,
        REPORT_DIR / "preprocessing_summary.json"
    )

    print_section("PREPROCESSING COMPLETED SUCCESSFULLY")

    print(
        f"Total patients: "
        f"{summary['total_patients']:,}"
    )

    print(
        f"Total features: "
        f"{encoder.feature_count}"
    )

    print(
        f"Disease classes: "
        f"{len(disease_to_id)}"
    )

    print(
        f"Execution time: {elapsed:.2f} seconds"
    )

    print(
        f"\nProcessed files saved to:\n"
        f"{PROCESSED_DIR}"
    )

    print(
        "\nPreprocessing complete. Review the "
        "dataset audit before model training."
    )


if __name__ == "__main__":

    main()
