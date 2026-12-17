
"""
ArogyaMitra AI
Phase 12.6.1 - Partial Symptom Evaluation

Purpose:
Evaluate trained disease prediction models when only
a subset of recorded patient evidence is available.

No model retraining.
No database modification.
No reserved test dataset access.
"""

import argparse
import gc
import json
import math
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    top_k_accuracy_score,
    classification_report,
    confusion_matrix
)

from feature_engineering import EvidenceEncoder

from evaluate_models import (
    MODEL_CONFIGS,
    CLASS_IDS,
    EXPECTED_FEATURES,
    EXPECTED_CLASSES,
    load_validation_dataset,
    load_model,
    prepare_model_input,
    calculate_calibration,
    verify_saved_predictions
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DDXPLUS_DIR = BASE_DIR / "datasets" / "ddxplus"

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

REPORT_ROOT = (
    BASE_DIR
    / "reports"
    / "partial_symptom_evaluation"
)

RANDOM_STATE = 42

BATCH_SIZE = 10000

QUICK_SAMPLE_SIZE = 5000

DEFAULT_TRIALS = 3

HIGH_CONFIDENCE_THRESHOLD = 0.90

CONFIDENCE_THRESHOLDS = [
    0.50,
    0.70,
    0.80,
    0.90,
    0.95
]

RARE_DISEASE_THRESHOLD = 1000

COLORS = [
    "#168779",
    "#65B8A6",
    "#2563EB",
    "#93C5FD",
    "#7C3AED",
    "#C4B5FD"
]

EXPERIMENTS = [

    {
        "id": "full_100",
        "label": "100%",
        "type": "percentage",
        "value": 1.00
    },

    {
        "id": "partial_75",
        "label": "75%",
        "type": "percentage",
        "value": 0.75
    },

    {
        "id": "partial_50",
        "label": "50%",
        "type": "percentage",
        "value": 0.50
    },

    {
        "id": "partial_25",
        "label": "25%",
        "type": "percentage",
        "value": 0.25
    },

    {
        "id": "partial_10",
        "label": "10%",
        "type": "percentage",
        "value": 0.10
    },

    {
        "id": "initial_only",
        "label": "1 group",
        "type": "count",
        "value": 1
    },

    {
        "id": "count_2",
        "label": "2 groups",
        "type": "count",
        "value": 2
    },

    {
        "id": "count_3",
        "label": "3 groups",
        "type": "count",
        "value": 3
    },

    {
        "id": "count_5",
        "label": "5 groups",
        "type": "count",
        "value": 5
    },

    {
        "id": "count_10",
        "label": "10 groups",
        "type": "count",
        "value": 10
    }

]

# Experimental safety-monitoring categories.
# These are not a complete clinical triage protocol.

EMERGENCY_DISEASE_KEYWORDS = [

    "unstable angina",

    "nstemi",

    "stemi",

    "pulmonary embolism",

    "pneumothorax",

    "anaphyl",

    "stroke",

    "meningitis",

    "sepsis",

    "epiglottitis",

    "larygospasm",

    "laryngospasm",

    "myocardial infarction"

]

sns.set_theme(style="whitegrid")


# =========================================================
# 2. UTILITIES
# =========================================================

def print_section(title):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)


def require(condition, message):

    if not condition:

        raise ValueError(message)


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(

            data,

            file,

            indent=4,

            ensure_ascii=False,

            allow_nan=False

        )


def save_figure(report_dir, filename):

    plt.tight_layout()

    plt.savefig(

        report_dir / filename,

        dpi=200,

        bbox_inches="tight"

    )

    plt.close()


def parse_arguments():

    parser = argparse.ArgumentParser(

        description="Partial symptom robustness evaluation"

    )

    parser.add_argument(

        "--quick",

        action="store_true",

        help="Evaluate a stratified sample of validation cases"

    )

    parser.add_argument(

        "--trials",

        type=int,

        default=None,

        help="Number of random masking trials"

    )

    args = parser.parse_args()

    if args.trials is None:

        args.trials = 1 if args.quick else DEFAULT_TRIALS

    if args.trials < 1:

        parser.error("--trials must be at least 1")

    return args


# =========================================================
# 3. EVIDENCE GROUP MAPPING
# =========================================================

def build_evidence_groups(feature_names):

    print_section("BUILDING EVIDENCE GROUP MAPPING")

    mapping = load_json(

        PROCESSED_DIR / "evidence_mapping.json"

    )

    # Support direct mappings and common wrapped mappings.

    if "evidence_mapping" in mapping:

        mapping = mapping["evidence_mapping"]

    elif "evidences" in mapping:

        mapping = mapping["evidences"]

    elif "mapping" in mapping:

        mapping = mapping["mapping"]

    evidence_ids = sorted(mapping.keys())

    evidence_to_group = {

        evidence_id: index

        for index, evidence_id in enumerate(evidence_ids)

    }

    group_to_evidence = {

        index: evidence_id

        for evidence_id, index in evidence_to_group.items()

    }

    feature_to_group = np.full(

        EXPECTED_FEATURES,

        -2,

        dtype=np.int32

    )

    # Age and sex are always preserved.

    demographic_features = [

        feature_names.index("AGE"),

        feature_names.index("SEX_M"),

        feature_names.index("SEX_F")

    ]

    feature_to_group[demographic_features] = -1

    for evidence_id, information in mapping.items():

        group_id = evidence_to_group[evidence_id]

        indices = []

        if "presence_index" in information:

            indices.append(

                int(information["presence_index"])

            )

        if "observed_index" in information:

            indices.append(

                int(information["observed_index"])

            )

        if "value_indices" in information:

            indices.extend(

                int(value)

                for value in information["value_indices"].values()

            )

        require(

            len(indices) > 0,

            f"No feature indices found for {evidence_id}"

        )

        for feature_index in indices:

            require(

                0 <= feature_index < EXPECTED_FEATURES,

                f"Invalid feature index: {feature_index}"

            )

            require(

                feature_to_group[feature_index] == -2,

                f"Duplicate feature assignment: {feature_index}"

            )

            feature_to_group[feature_index] = group_id

    require(

        not np.any(feature_to_group == -2),

        "Some encoded features have no evidence group."

    )

    print(f"Evidence groups: {len(evidence_ids)}")

    print(f"Mapped features: {len(feature_to_group)}")

    print("Demographic features preserved: 3")

    print("Evidence group mapping: PASSED")

    return (

        feature_to_group,

        evidence_to_group,

        group_to_evidence

    )


# =========================================================
# 4. ORIGINAL VALIDATION RECORD ALIGNMENT
# =========================================================

def encoded_row_key(indices, values):

    indices = np.asarray(indices, dtype="<i4")

    values = np.asarray(values, dtype="<f4")

    nonzero = values != 0

    indices = indices[nonzero]

    values = values[nonzero]

    order = np.argsort(indices)

    return (

        indices[order].tobytes(),

        values[order].tobytes()

    )


def sparse_row_key(X, row_index):

    start = X.indptr[row_index]

    end = X.indptr[row_index + 1]

    return encoded_row_key(

        X.indices[start:end],

        X.data[start:end]

    )


def get_initial_evidence_id(value):

    require(

        not pd.isna(value),

        "Missing initial evidence detected."

    )

    token = str(value).strip()

    return token.split("_@_", 1)[0]


def align_initial_evidence(

    X,

    y,

    feature_names,

    disease_names,

    feature_to_group,

    evidence_to_group

):

    print_section("ALIGNING ORIGINAL VALIDATION RECORDS")

    original_path = (

        DDXPLUS_DIR

        / "release_validate_patients.csv"

    )

    encoder = EvidenceEncoder.from_json(

        DDXPLUS_DIR / "release_evidences.json"

    )

    require(

        list(encoder.feature_names) == list(feature_names),

        "Original encoder feature order mismatch."

    )

    disease_mapping = {

        disease: index

        for index, disease in enumerate(disease_names)

    }

    # Match complete encoded rows, including demographics.
    # This avoids assuming that filtered validation rows
    # retain their original CSV row numbers.

    retained_keys = set()

    for row_index in range(X.shape[0]):

        retained_keys.add(

            sparse_row_key(X, row_index)

        )

    initial_groups = []

    original_row_indices = []

    original_count = 0

    removed_count = 0

    matched_count = 0

    columns = [

        "AGE",

        "SEX",

        "PATHOLOGY",

        "EVIDENCES",

        "INITIAL_EVIDENCE"

    ]

    chunks = pd.read_csv(

        original_path,

        usecols=columns,

        chunksize=25000

    )

    for chunk in chunks:

        chunk = chunk[columns]

        for age, sex, pathology, evidences, initial in (

            chunk.itertuples(index=False, name=None)

        ):

            original_index = original_count

            original_count += 1

            encoded = encoder.encode_patient(

                age,

                sex,

                evidences

            )

            key = encoded_row_key(

                list(encoded.keys()),

                list(encoded.values())

            )

            if key not in retained_keys:

                removed_count += 1

                continue

            require(

                matched_count < X.shape[0],

                "More retained rows found than expected."

            )

            expected_key = sparse_row_key(

                X,

                matched_count

            )

            require(

                key == expected_key,

                (

                    "Controlled validation row order mismatch "

                    f"at row {matched_count}"

                )

            )

            require(

                disease_mapping[pathology] == int(y[matched_count]),

                "Validation disease label alignment mismatch."

            )

            initial_id = get_initial_evidence_id(initial)

            require(

                initial_id in evidence_to_group,

                f"Unknown initial evidence: {initial_id}"

            )

            initial_group = evidence_to_group[initial_id]

            start = X.indptr[matched_count]

            end = X.indptr[matched_count + 1]

            active_groups = feature_to_group[

                X.indices[start:end]

            ]

            require(

                initial_group in active_groups,

                (

                    "Initial evidence missing from encoded row "

                    f"{matched_count}: {initial_id}"

                )

            )

            initial_groups.append(initial_group)

            original_row_indices.append(original_index)

            matched_count += 1

        print(

            f"Original rows processed: {original_count:,} | "

            f"Matched: {matched_count:,}",

            flush=True

        )

    require(

        matched_count == X.shape[0],

        "Not all controlled validation rows were matched."

    )

    require(

        original_count == matched_count + removed_count,

        "Validation alignment count mismatch."

    )

    alignment_summary = {

        "original_validation_cases": original_count,

        "retained_validation_cases": matched_count,

        "excluded_validation_cases": removed_count,

        "row_order_verified": True,

        "labels_verified": True,

        "initial_evidence_verified": True

    }

    print(f"Original cases : {original_count:,}")

    print(f"Matched cases  : {matched_count:,}")

    print(f"Excluded cases : {removed_count:,}")

    print("Validation alignment: PASSED")

    return (

        np.asarray(initial_groups, dtype=np.int32),

        np.asarray(original_row_indices, dtype=np.int64),

        alignment_summary

    )


# =========================================================
# 5. QUICK MODE SAMPLING
# =========================================================

def select_evaluation_cases(

    X,

    y,

    initial_groups,

    original_indices,

    quick

):

    if not quick:

        return X, y, initial_groups, original_indices

    print_section("SELECTING STRATIFIED QUICK SAMPLE")

    sample_indices, _ = train_test_split(

        np.arange(len(y)),

        train_size=QUICK_SAMPLE_SIZE,

        stratify=y,

        random_state=RANDOM_STATE

    )

    sample_indices = np.sort(sample_indices)

    require(

        np.array_equal(

            np.unique(y[sample_indices]),

            CLASS_IDS

        ),

        "Quick sample does not contain every disease class."

    )

    print(f"Quick evaluation cases: {len(sample_indices):,}")

    return (

        X[sample_indices],

        y[sample_indices],

        initial_groups[sample_indices],

        original_indices[sample_indices]

    )


# =========================================================
# 6. PREPARE PATIENT EVIDENCE GROUPS
# =========================================================

def get_patient_groups(X, feature_to_group):

    print_section("PREPARING PATIENT EVIDENCE GROUPS")

    patient_groups = []

    group_counts = np.empty(

        X.shape[0],

        dtype=np.int32

    )

    for row_index in range(X.shape[0]):

        start = X.indptr[row_index]

        end = X.indptr[row_index + 1]

        groups = np.unique(

            feature_to_group[X.indices[start:end]]

        )

        groups = groups[groups >= 0]

        require(

            len(groups) >= 1,

            f"No evidence groups in row {row_index}"

        )

        patient_groups.append(groups)

        group_counts[row_index] = len(groups)

    print(f"Minimum groups: {group_counts.min()}")

    print(f"Maximum groups: {group_counts.max()}")

    print(f"Mean groups   : {group_counts.mean():.2f}")

    return patient_groups, group_counts


# =========================================================
# 7. REPRODUCIBLE EVIDENCE ORDERING
# =========================================================

def generate_trial_order(

    patient_groups,

    initial_groups,

    trial

):

    rng = np.random.default_rng(

        RANDOM_STATE + trial

    )

    orders = []

    for row_index, groups in enumerate(patient_groups):

        initial_group = initial_groups[row_index]

        require(

            initial_group in groups,

            "Initial evidence is not present."

        )

        remaining = groups[groups != initial_group]

        shuffled = rng.permutation(remaining)

        order = np.concatenate(

            [

                np.asarray([initial_group], dtype=np.int32),

                shuffled

            ]

        )

        orders.append(order)

    return orders


# =========================================================
# 8. EVIDENCE MASKING ENGINE
# =========================================================

def calculate_budget(total_groups, experiment):

    if experiment["type"] == "percentage":

        budget = math.ceil(

            total_groups * experiment["value"]

        )

    else:

        budget = int(experiment["value"])

    return min(

        total_groups,

        max(1, budget)

    )


def mask_evidence(

    X,

    feature_to_group,

    patient_orders,

    original_group_counts,

    experiment

):

    if experiment["id"] == "full_100":

        return X, original_group_counts.copy()

    keep_mask = np.zeros(

        X.nnz,

        dtype=bool

    )

    retained_counts = np.empty(

        X.shape[0],

        dtype=np.int32

    )

    for row_index in range(X.shape[0]):

        start = X.indptr[row_index]

        end = X.indptr[row_index + 1]

        order = patient_orders[row_index]

        budget = calculate_budget(

            len(order),

            experiment

        )

        retained_groups = order[:budget]

        row_feature_groups = feature_to_group[

            X.indices[start:end]

        ]

        # Negative group -1 represents demographics.
        # All encoded columns belonging to a selected
        # evidence group are preserved together.

        row_keep = (

            (row_feature_groups == -1)

            | np.isin(

                row_feature_groups,

                retained_groups

            )

        )

        keep_mask[start:end] = row_keep

        retained_counts[row_index] = budget

    new_indptr = np.zeros(

        X.shape[0] + 1,

        dtype=np.int64

    )

    # Calculate retained sparse entries per row.

    cumulative = np.empty(

        len(keep_mask) + 1,

        dtype=np.int64

    )

    cumulative[0] = 0

    np.cumsum(

        keep_mask,

        dtype=np.int64,

        out=cumulative[1:]

    )

    row_nnz = (

        cumulative[X.indptr[1:]]

        - cumulative[X.indptr[:-1]]

    )

    np.cumsum(

        row_nnz,

        out=new_indptr[1:]

    )

    masked = sp.csr_matrix(

        (

            X.data[keep_mask],

            X.indices[keep_mask],

            new_indptr

        ),

        shape=X.shape,

        dtype=np.float32

    )

    masked.sort_indices()

    require(

        masked.shape == X.shape,

        "Masked feature shape mismatch."

    )

    require(

        np.all(retained_counts >= 1),

        "A patient lost all evidence."

    )

    require(

        np.all(retained_counts <= original_group_counts),

        "Masking increased evidence availability."

    )

    return masked, retained_counts


# =========================================================
# 9. MASKING VERIFICATION
# =========================================================

def verify_masking(

    original_X,

    masked_X,

    initial_groups,

    feature_to_group,

    retained_counts

):

    require(

        original_X.shape == masked_X.shape,

        "Original and masked shapes differ."

    )

    demographic_difference = (

        original_X[:, :3] - masked_X[:, :3]

    )

    demographic_difference.eliminate_zeros()

    require(

        demographic_difference.nnz == 0,

        "Demographic features were modified."

    )

    # Verify every retained row, not just a sample.

    for row_index in range(masked_X.shape[0]):

        start = masked_X.indptr[row_index]

        end = masked_X.indptr[row_index + 1]

        groups = np.unique(

            feature_to_group[

                masked_X.indices[start:end]

            ]

        )

        groups = groups[groups >= 0]

        require(

            initial_groups[row_index] in groups,

            f"Initial symptom removed at row {row_index}"

        )

        require(

            len(groups) == retained_counts[row_index],

            "Retained evidence group count mismatch."

        )

        original_start = original_X.indptr[row_index]

        original_end = original_X.indptr[row_index + 1]

        original_columns = original_X.indices[

            original_start:original_end

        ]

        original_values = original_X.data[

            original_start:original_end

        ]

        original_groups = feature_to_group[original_columns]

        expected_keep = (

            (original_groups == -1)

            | np.isin(original_groups, groups)

        )

        require(

            np.array_equal(

                original_columns[expected_keep],

                masked_X.indices[start:end]

            ),

            "An evidence group was partially retained."

        )

        require(

            np.array_equal(

                original_values[expected_keep],

                masked_X.data[start:end]

            ),

            "An encoded evidence value was modified."

        )

    return True


# =========================================================
# 10. MODEL PREDICTION
# =========================================================

def predict_probabilities(model, X):

    probabilities = np.empty(

        (X.shape[0], EXPECTED_CLASSES),

        dtype=np.float32

    )

    start_time = time.perf_counter()

    for start in range(0, X.shape[0], BATCH_SIZE):

        end = min(start + BATCH_SIZE, X.shape[0])

        probabilities[start:end] = model.predict_proba(

            X[start:end]

        )

    elapsed = time.perf_counter() - start_time

    require(

        np.isfinite(probabilities).all(),

        "Non-finite probabilities detected."

    )

    require(

        np.all(probabilities >= 0)

        and np.all(probabilities <= 1),

        "Invalid probability range."

    )

    require(

        np.allclose(

            probabilities.sum(axis=1),

            1.0,

            atol=1e-5

        ),

        "Probability rows do not sum to one."

    )

    predictions = model.classes_[

        np.argmax(probabilities, axis=1)

    ]

    return predictions, probabilities, elapsed


# =========================================================
# 11. TOP-K MEMBERSHIP
# =========================================================

def calculate_top_k_hits(y, probabilities, k):

    # Match sklearn's convention for tied scores:
    # higher class indices receive priority.

    order = np.argsort(

        probabilities,

        axis=1,

        kind="stable"

    )[:, -k:]

    return np.any(

        order == y[:, None],

        axis=1

    )


# =========================================================
# 12. OVERALL ROBUSTNESS METRICS
# =========================================================

def calculate_metrics(

    y,

    predictions,

    probabilities,

    original_counts,

    retained_counts

):

    confidence = probabilities.max(axis=1)

    incorrect = predictions != y

    high_confidence = (

        confidence >= HIGH_CONFIDENCE_THRESHOLD

    )

    high_confidence_errors = (

        incorrect & high_confidence

    )

    calibration, _ = calculate_calibration(

        y,

        predictions,

        probabilities

    )

    metrics = {

        "accuracy": float(

            accuracy_score(y, predictions)

        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(y, predictions)

        ),

        "macro_f1": float(

            f1_score(

                y,

                predictions,

                labels=CLASS_IDS,

                average="macro",

                zero_division=0

            )

        ),

        "weighted_f1": float(

            f1_score(

                y,

                predictions,

                average="weighted",

                zero_division=0

            )

        ),

        "top_3_accuracy": float(

            top_k_accuracy_score(

                y,

                probabilities,

                k=3,

                labels=CLASS_IDS

            )

        ),

        "top_5_accuracy": float(

            top_k_accuracy_score(

                y,

                probabilities,

                k=5,

                labels=CLASS_IDS

            )

        ),

        "log_loss": float(

            log_loss(

                y,

                probabilities,

                labels=CLASS_IDS

            )

        ),

        "mean_original_groups": float(

            original_counts.mean()

        ),

        "mean_retained_groups": float(

            retained_counts.mean()

        ),

        "mean_evidence_fraction": float(

            np.mean(

                retained_counts / original_counts

            )

        ),

        "correct_predictions": int(

            np.sum(~incorrect)

        ),

        "incorrect_predictions": int(

            incorrect.sum()

        ),

        "high_confidence_predictions": int(

            high_confidence.sum()

        ),

        "high_confidence_errors": int(

            high_confidence_errors.sum()

        ),

        "high_confidence_error_rate": float(

            high_confidence_errors.mean()

        ),

        "error_rate_among_high_confidence": (

            float(

                high_confidence_errors.sum()

                / high_confidence.sum()

            )

            if high_confidence.any()

            else None

        ),

        "validation_cases": int(len(y))

    }

    metrics.update(calibration)

    return metrics


# =========================================================
# 13. DISEASE-WISE ROBUSTNESS
# =========================================================

def calculate_disease_metrics(

    y,

    predictions,

    probabilities,

    disease_names,

    training_counts,

    experiment_metadata

):

    report = classification_report(

        y,

        predictions,

        labels=CLASS_IDS,

        target_names=disease_names,

        output_dict=True,

        zero_division=0

    )

    top3_hits = calculate_top_k_hits(

        y,

        probabilities,

        3

    )

    top5_hits = calculate_top_k_hits(

        y,

        probabilities,

        5

    )

    records = []

    for class_id, disease in enumerate(disease_names):

        actual_mask = y == class_id

        values = report[disease]

        training_support = int(

            training_counts[disease]

        )

        record = dict(experiment_metadata)

        record.update({

            "disease": disease,

            "class_id": class_id,

            "precision": float(values["precision"]),

            "recall": float(values["recall"]),

            "f1_score": float(values["f1-score"]),

            "top_3_recall": float(

                top3_hits[actual_mask].mean()

            ),

            "top_5_recall": float(

                top5_hits[actual_mask].mean()

            ),

            "validation_support": int(actual_mask.sum()),

            "training_support": training_support,

            "rare_class": (

                training_support < RARE_DISEASE_THRESHOLD

            )

        })

        records.append(record)

    return records


# =========================================================
# 14. EMERGENCY-RELATED DISEASE ANALYSIS
# =========================================================

def identify_emergency_classes(disease_names):

    selected = {}

    for class_id, disease in enumerate(disease_names):

        normalized = disease.casefold()

        if any(

            keyword in normalized

            for keyword in EMERGENCY_DISEASE_KEYWORDS

        ):

            selected[class_id] = disease

    require(

        len(selected) > 0,

        "No emergency-related disease classes matched."

    )

    return selected


def calculate_emergency_metrics(

    y,

    predictions,

    probabilities,

    emergency_classes,

    disease_names,

    experiment_metadata

):

    records = []

    top3_hits = calculate_top_k_hits(

        y,

        probabilities,

        3

    )

    top5_hits = calculate_top_k_hits(

        y,

        probabilities,

        5

    )

    confidence = probabilities.max(axis=1)

    emergency_ids = np.asarray(

        list(emergency_classes.keys())

    )

    for class_id, disease in emergency_classes.items():

        mask = y == class_id

        support = int(mask.sum())

        if support == 0:

            continue

        missed = mask & (predictions != class_id)

        non_emergency_predictions = (

            mask

            & ~np.isin(predictions, emergency_ids)

        )

        high_confidence_misses = (

            missed

            & (confidence >= HIGH_CONFIDENCE_THRESHOLD)

        )

        record = dict(experiment_metadata)

        record.update({

            "disease": disease,

            "support": support,

            "top_1_recall": float(

                np.mean(predictions[mask] == class_id)

            ),

            "top_3_recall": float(

                top3_hits[mask].mean()

            ),

            "top_5_recall": float(

                top5_hits[mask].mean()

            ),

            "missed_cases": int(missed.sum()),

            "outside_monitored_class_predictions": int(

                non_emergency_predictions.sum()

            ),

            "high_confidence_misses": int(

                high_confidence_misses.sum()

            )

        })

        records.append(record)

    return records


# =========================================================
# 15. CONFIDENCE AND ABSTENTION ANALYSIS
# =========================================================

def calculate_confidence_analysis(

    y,

    predictions,

    probabilities,

    experiment_metadata

):

    confidence = probabilities.max(axis=1)

    records = []

    for threshold in CONFIDENCE_THRESHOLDS:

        accepted = confidence >= threshold

        accepted_count = int(accepted.sum())

        rejected_count = len(y) - accepted_count

        incorrect_accepted = int(

            np.sum(

                accepted

                & (predictions != y)

            )

        )

        record = dict(experiment_metadata)

        record.update({

            "confidence_threshold": threshold,

            "accepted_predictions": accepted_count,

            "abstained_predictions": rejected_count,

            "coverage": accepted_count / len(y),

            "abstention_rate": rejected_count / len(y),

            "incorrect_accepted": incorrect_accepted,

            "accepted_accuracy": (

                float(

                    np.mean(

                        predictions[accepted]

                        == y[accepted]

                    )

                )

                if accepted_count > 0

                else None

            ),

            "selective_error_rate": (

                incorrect_accepted / accepted_count

                if accepted_count > 0

                else None

            )

        })

        records.append(record)

    return records


# =========================================================
# 16. MISCLASSIFICATION ANALYSIS
# =========================================================

def calculate_misclassifications(

    y,

    predictions,

    disease_names,

    experiment_metadata

):

    matrix = confusion_matrix(

        y,

        predictions,

        labels=CLASS_IDS

    )

    records = []

    for actual in CLASS_IDS:

        for predicted in CLASS_IDS:

            if actual == predicted:

                continue

            count = int(matrix[actual, predicted])

            if count == 0:

                continue

            record = dict(experiment_metadata)

            record.update({

                "actual_disease": disease_names[actual],

                "predicted_disease": disease_names[predicted],

                "error_count": count,

                "actual_support": int(matrix[actual].sum())

            })

            records.append(record)

    return records


# =========================================================
# 17. TRIAL AGGREGATION
# =========================================================

def aggregate_trials(results):

    group_columns = [

        "model",

        "short_name",

        "algorithm",

        "variant",

        "experiment",

        "experiment_label",

        "experiment_type",

        "experiment_value"

    ]

    metric_columns = [

        "accuracy",

        "balanced_accuracy",

        "macro_f1",

        "weighted_f1",

        "top_3_accuracy",

        "top_5_accuracy",

        "log_loss",

        "brier_score",

        "expected_calibration_error",

        "mean_confidence",

        "mean_original_groups",

        "mean_retained_groups",

        "mean_evidence_fraction",

        "incorrect_predictions",

        "high_confidence_errors",

        "high_confidence_error_rate",

        "error_rate_among_high_confidence",

        "prediction_time_seconds"

    ]

    grouped = results.groupby(

        group_columns,

        sort=False,

        dropna=False

    )

    means = grouped[metric_columns].mean().reset_index()

    deviations = grouped[

        [

            "accuracy",

            "macro_f1",

            "top_3_accuracy"

        ]

    ].std(ddof=0).reset_index()

    deviations = deviations.rename(columns={

        "accuracy": "accuracy_std",

        "macro_f1": "macro_f1_std",

        "top_3_accuracy": "top_3_accuracy_std"

    })

    counts = grouped.size().reset_index(

        name="trials"

    )

    means = means.merge(

        deviations,

        on=group_columns

    )

    means = means.merge(

        counts,

        on=group_columns

    )

    baseline = means[

        means["experiment"] == "full_100"

    ][

        ["model", "accuracy", "macro_f1"]

    ].rename(columns={

        "accuracy": "baseline_accuracy",

        "macro_f1": "baseline_macro_f1"

    })

    means = means.merge(

        baseline,

        on="model",

        how="left"

    )

    means["accuracy_drop_pp"] = (

        means["baseline_accuracy"]

        - means["accuracy"]

    ) * 100

    means["macro_f1_drop_pp"] = (

        means["baseline_macro_f1"]

        - means["macro_f1"]

    ) * 100

    return means


# =========================================================
# 18. PRELIMINARY ROBUSTNESS RANKING
# =========================================================

def generate_robustness_ranking(comparison):

    # Prioritize early-stage symptom checker scenarios.
    # This is an experimental ranking, not clinical approval.

    early_experiments = [

        "initial_only",

        "count_2",

        "count_3",

        "count_5"

    ]

    subset = comparison[

        comparison["experiment"].isin(early_experiments)

    ]

    ranking = subset.groupby(

        ["model", "short_name"],

        as_index=False

    ).agg(

        early_macro_f1=("macro_f1", "mean"),

        early_accuracy=("accuracy", "mean"),

        early_top3_accuracy=("top_3_accuracy", "mean"),

        early_top5_accuracy=("top_5_accuracy", "mean"),

        early_log_loss=("log_loss", "mean"),

        early_ece=("expected_calibration_error", "mean"),

        early_high_confidence_error_rate=(

            "high_confidence_error_rate",

            "mean"

        )

    )

    ranking = ranking.sort_values(

        [

            "early_macro_f1",

            "early_top3_accuracy",

            "early_log_loss"

        ],

        ascending=[False, False, True]

    ).reset_index(drop=True)

    ranking.insert(

        0,

        "preliminary_rank",

        np.arange(1, len(ranking) + 1)

    )

    return ranking


# =========================================================
# 19. VISUALIZATION HELPERS
# =========================================================

def plot_experiment_metric(

    comparison,

    experiment_type,

    metric,

    title,

    ylabel,

    filename,

    report_dir,

    percentage=False

):

    subset = comparison[

        comparison["experiment_type"] == experiment_type

    ]

    plt.figure(figsize=(12, 7))

    for config, color in zip(MODEL_CONFIGS, COLORS):

        model_data = subset[

            subset["model"] == config["name"]

        ].sort_values("experiment_value")

        x = model_data["experiment_value"].to_numpy()

        values = model_data[metric].to_numpy()

        if experiment_type == "percentage":

            x = x * 100

        if percentage:

            values = values * 100

        plt.plot(

            x,

            values,

            marker="o",

            linewidth=2,

            color=color,

            label=config["short_name"]

        )

    plt.xlabel(

        "Requested evidence availability (%)"

        if experiment_type == "percentage"

        else "Maximum retained evidence groups"

    )

    plt.ylabel(ylabel)

    plt.title(title)

    plt.legend()

    save_figure(report_dir, filename)


# =========================================================
# 20. COMPARATIVE VISUALIZATIONS
# =========================================================

def generate_visualizations(

    comparison,

    diseases,

    emergency,

    confidence,

    ranking,

    report_dir

):

    print_section("GENERATING ROBUSTNESS VISUALIZATIONS")

    charts = [

        (

            "percentage",

            "accuracy",

            "Accuracy Under Partial Evidence",

            "Accuracy (%)",

            "accuracy_degradation.png",

            True

        ),

        (

            "percentage",

            "macro_f1",

            "Macro F1 Under Partial Evidence",

            "Macro F1 (%)",

            "macro_f1_degradation.png",

            True

        ),

        (

            "percentage",

            "top_3_accuracy",

            "Top-3 Accuracy Under Partial Evidence",

            "Top-3 Accuracy (%)",

            "top3_accuracy_comparison.png",

            True

        ),

        (

            "percentage",

            "mean_confidence",

            "Confidence Under Partial Evidence",

            "Mean Confidence (%)",

            "confidence_comparison.png",

            True

        ),

        (

            "percentage",

            "expected_calibration_error",

            "Calibration Error Under Partial Evidence",

            "Expected Calibration Error",

            "calibration_degradation.png",

            False

        ),

        (

            "percentage",

            "high_confidence_error_rate",

            "High-Confidence Incorrect Predictions",

            "Percentage of All Cases",

            "high_confidence_errors.png",

            True

        ),

        (

            "count",

            "accuracy",

            "Performance by Evidence Group Budget",

            "Accuracy (%)",

            "symptom_count_performance.png",

            True

        ),

        (

            "count",

            "top_3_accuracy",

            "Top-3 Accuracy by Evidence Group Budget",

            "Top-3 Accuracy (%)",

            "symptom_count_top3.png",

            True

        ),

        (

            "count",

            "macro_f1",

            "Macro F1 by Evidence Group Budget",

            "Macro F1 (%)",

            "symptom_count_macro_f1.png",

            True

        )

    ]

    for (

        experiment_type,

        metric,

        title,

        ylabel,

        filename,

        percentage

    ) in charts:

        plot_experiment_metric(

            comparison,

            experiment_type,

            metric,

            title,

            ylabel,

            filename,

            report_dir,

            percentage

        )

    # Disease robustness with up to three evidence groups.

    subset = diseases[

        diseases["experiment"] == "count_3"

    ]

    pivot = subset.pivot_table(

        index="disease",

        columns="short_name",

        values="recall",

        aggfunc="mean"

    )

    pivot = pivot.loc[

        pivot.mean(axis=1).sort_values().index

    ]

    plt.figure(figsize=(13, 19))

    sns.heatmap(

        pivot,

        cmap="RdYlGn",

        vmin=0,

        vmax=1,

        annot=True,

        fmt=".2f",

        linewidths=0.3

    )

    plt.title("Disease Recall With Up to Three Evidence Groups")

    save_figure(

        report_dir,

        "disease_robustness_heatmap.png"

    )

    # Emergency-related disease recall heatmap.

    emergency_subset = emergency[

        emergency["experiment"] == "count_3"

    ]

    if not emergency_subset.empty:

        pivot = emergency_subset.pivot_table(

            index="disease",

            columns="short_name",

            values="top_1_recall",

            aggfunc="mean"

        )

        plt.figure(

            figsize=(12, max(5, len(pivot) * 0.7))

        )

        sns.heatmap(

            pivot,

            annot=True,

            fmt=".2f",

            cmap="RdYlGn",

            vmin=0,

            vmax=1

        )

        plt.title(

            "Monitored Disease Recall With Three Evidence Groups"

        )

        save_figure(

            report_dir,

            "emergency_disease_recall.png"

        )

    # Coverage versus selective error.

    subset = confidence[

        confidence["experiment"] == "count_3"

    ]

    selective = subset.groupby(

        ["short_name", "confidence_threshold"],

        as_index=False

    ).agg(

        coverage=("coverage", "mean"),

        incorrect_accepted=("incorrect_accepted", "sum"),

        accepted_predictions=("accepted_predictions", "sum")

    )

    selective["selective_error_rate"] = (

        selective["incorrect_accepted"]

        / selective["accepted_predictions"].replace(0, np.nan)

    )

    plt.figure(figsize=(11, 7))

    for config, color in zip(MODEL_CONFIGS, COLORS):

        model_data = selective[

            selective["short_name"] == config["short_name"]

        ].sort_values("coverage")

        plt.plot(

            model_data["coverage"] * 100,

            model_data["selective_error_rate"] * 100,

            marker="o",

            color=color,

            label=config["short_name"]

        )

    plt.xlabel("Prediction coverage (%)")

    plt.ylabel("Error among accepted predictions (%)")

    plt.title("Experimental Confidence-Based Abstention")

    plt.legend()

    save_figure(

        report_dir,

        "coverage_risk_comparison.png"

    )

    # Preliminary early-stage ranking.

    plt.figure(figsize=(11, 6))

    plt.barh(

        ranking["short_name"],

        ranking["early_macro_f1"] * 100,

        color="#168779"

    )

    plt.gca().invert_yaxis()

    plt.xlabel("Mean early-stage Macro F1 (%)")

    plt.title("Preliminary Partial Evidence Robustness Ranking")

    save_figure(

        report_dir,

        "robustness_ranking.png"

    )

    print("Visualizations generated successfully.")


# =========================================================
# 21. MAIN EVALUATION PIPELINE
# =========================================================

def main():

    args = parse_arguments()

    total_start = time.perf_counter()

    report_dir = (

        REPORT_ROOT / "quick"

        if args.quick

        else REPORT_ROOT

    )

    report_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    summary_path = report_dir / "evaluation_summary.json"

    if summary_path.exists():

        summary_path.unlink()

    print_section(

        "AROGYAMITRA AI - PARTIAL SYMPTOM EVALUATION"

    )

    print("Phase: 12.6.1")

    print(f"Quick mode: {args.quick}")

    print(f"Random trials: {args.trials}")

    print("Model retraining: Disabled")

    print("Reserved test access: Disabled")

    X, y, feature_names, disease_names = (

        load_validation_dataset()

    )

    (

        feature_to_group,

        evidence_to_group,

        group_to_evidence

    ) = build_evidence_groups(feature_names)

    (

        initial_groups,

        original_indices,

        alignment_summary

    ) = align_initial_evidence(

        X,

        y,

        feature_names,

        disease_names,

        feature_to_group,

        evidence_to_group

    )

    save_json(

        alignment_summary,

        report_dir / "alignment_summary.json"

    )

    X, y, initial_groups, original_indices = (

        select_evaluation_cases(

            X,

            y,

            initial_groups,

            original_indices,

            args.quick

        )

    )

    np.save(

        report_dir / "evaluation_original_row_indices.npy",

        original_indices

    )

    patient_groups, original_group_counts = (

        get_patient_groups(

            X,

            feature_to_group

        )

    )

    mapping = load_json(

        PROCESSED_DIR / "disease_mapping.json"

    )

    training_counts = mapping["training_class_counts"]

    emergency_classes = identify_emergency_classes(

        disease_names

    )

    print_section("MONITORED EMERGENCY-RELATED CLASSES")

    for class_id, disease in emergency_classes.items():

        print(f"{class_id}: {disease}")

    save_json(

        {

            str(class_id): disease

            for class_id, disease in emergency_classes.items()

        },

        report_dir / "monitored_disease_classes.json"

    )

    # Load models once to avoid repeated disk access.

    loaded_models = []

    print_section("LOADING SIX TRAINED MODELS")

    for config in MODEL_CONFIGS:

        model, bundle = load_model(

            config,

            feature_names,

            disease_names

        )

        loaded_models.append(

            (config, model, bundle)

        )

    all_results = []

    all_diseases = []

    all_emergency = []

    all_confidence = []

    all_errors = []

    all_masking = []

    baseline_verification = []

    completed_runs = 0

    total_runs = (

        1 + (len(EXPERIMENTS) - 1) * args.trials

    ) * len(MODEL_CONFIGS)

    for trial in range(args.trials):

        print_section(

            f"RANDOM TRIAL {trial + 1}/{args.trials}"

        )

        patient_orders = generate_trial_order(

            patient_groups,

            initial_groups,

            trial

        )

        for experiment in EXPERIMENTS:

            # Full evidence does not require random trials.

            if (

                experiment["id"] == "full_100"

                and trial > 0

            ):

                continue

            print_section(

                f"EXPERIMENT: {experiment['label']}"

            )

            masking_start = time.perf_counter()

            masked_X, retained_counts = mask_evidence(

                X,

                feature_to_group,

                patient_orders,

                original_group_counts,

                experiment

            )

            verified = verify_masking(

                X,

                masked_X,

                initial_groups,

                feature_to_group,

                retained_counts

            )

            masking_time = (

                time.perf_counter() - masking_start

            )

            all_masking.append({

                "experiment": experiment["id"],

                "trial": trial + 1,

                "seed": RANDOM_STATE + trial,

                "verified": verified,

                "mean_original_groups": float(

                    original_group_counts.mean()

                ),

                "mean_retained_groups": float(

                    retained_counts.mean()

                ),

                "mean_evidence_fraction": float(

                    np.mean(

                        retained_counts

                        / original_group_counts

                    )

                ),

                "masking_time_seconds": masking_time

            })

            print(

                f"Mean retained evidence groups: "

                f"{retained_counts.mean():.2f}"

            )

            print("Masking verification: PASSED")

            for config, model, bundle in loaded_models:

                completed_runs += 1

                print(

                    f"\n[{completed_runs}/{total_runs}] "

                    f"{config['name']}"

                )

                prepared_X = prepare_model_input(

                    masked_X,

                    config,

                    bundle

                )

                (

                    predictions,

                    probabilities,

                    prediction_time

                ) = predict_probabilities(

                    model,

                    prepared_X

                )

                if (

                    experiment["id"] == "full_100"

                    and not args.quick

                ):

                    verification = verify_saved_predictions(

                        config,

                        y,

                        probabilities

                    )

                    verification["model"] = config["name"]

                    baseline_verification.append(

                        verification

                    )

                metadata = {

                    "model": config["name"],

                    "short_name": config["short_name"],

                    "algorithm": config["algorithm"],

                    "variant": config["variant"],

                    "experiment": experiment["id"],

                    "experiment_label": experiment["label"],

                    "experiment_type": experiment["type"],

                    "experiment_value": experiment["value"],

                    "trial": trial + 1,

                    "seed": RANDOM_STATE + trial

                }

                metrics = calculate_metrics(

                    y,

                    predictions,

                    probabilities,

                    original_group_counts,

                    retained_counts

                )

                metrics.update(metadata)

                metrics["prediction_time_seconds"] = (

                    prediction_time

                )

                all_results.append(metrics)

                all_diseases.extend(

                    calculate_disease_metrics(

                        y,

                        predictions,

                        probabilities,

                        disease_names,

                        training_counts,

                        metadata

                    )

                )

                all_emergency.extend(

                    calculate_emergency_metrics(

                        y,

                        predictions,

                        probabilities,

                        emergency_classes,

                        disease_names,

                        metadata

                    )

                )

                all_confidence.extend(

                    calculate_confidence_analysis(

                        y,

                        predictions,

                        probabilities,

                        metadata

                    )

                )

                all_errors.extend(

                    calculate_misclassifications(

                        y,

                        predictions,

                        disease_names,

                        metadata

                    )

                )

                print(

                    f"Accuracy: {metrics['accuracy']:.4%} | "

                    f"Macro F1: {metrics['macro_f1']:.4%}"

                )

                print(

                    f"Top-3: {metrics['top_3_accuracy']:.4%} | "

                    f"Top-5: {metrics['top_5_accuracy']:.4%}"

                )

                print(

                    f"High-confidence errors: "

                    f"{metrics['high_confidence_errors']:,}"

                )

                del prepared_X

                del predictions

                del probabilities

            # Checkpoint completed experiment results.
            # An interrupted run can still be inspected.

            pd.DataFrame(all_results).to_csv(

                report_dir / "trial_results.csv",

                index=False

            )

            pd.DataFrame(all_masking).to_csv(

                report_dir / "masking_verification.csv",

                index=False

            )

            del masked_X

            del retained_counts

            gc.collect()

        del patient_orders

    # =====================================================
    # CONSOLIDATED REPORT GENERATION
    # =====================================================

    print_section("GENERATING CONSOLIDATED ROBUSTNESS REPORTS")

    results = pd.DataFrame(all_results)

    diseases = pd.DataFrame(all_diseases)

    emergency = pd.DataFrame(all_emergency)

    confidence = pd.DataFrame(all_confidence)

    errors = pd.DataFrame(all_errors)

    comparison = aggregate_trials(results)

    ranking = generate_robustness_ranking(comparison)

    comparison.to_csv(

        report_dir / "all_experiment_comparison.csv",

        index=False

    )

    comparison[

        comparison["experiment_type"] == "percentage"

    ].to_csv(

        report_dir / "partial_symptom_comparison.csv",

        index=False

    )

    comparison[

        comparison["experiment_type"] == "count"

    ].to_csv(

        report_dir / "symptom_count_comparison.csv",

        index=False

    )

    comparison[[

        "model",

        "experiment",

        "experiment_label",

        "accuracy",

        "baseline_accuracy",

        "accuracy_drop_pp",

        "macro_f1",

        "baseline_macro_f1",

        "macro_f1_drop_pp"

    ]].to_csv(

        report_dir / "accuracy_degradation.csv",

        index=False

    )

    diseases.to_csv(

        report_dir / "disease_robustness.csv",

        index=False

    )

    diseases[

        diseases["rare_class"]

    ].to_csv(

        report_dir / "rare_disease_robustness.csv",

        index=False

    )

    emergency.to_csv(

        report_dir / "emergency_disease_analysis.csv",

        index=False

    )

    confidence.to_csv(

        report_dir / "confidence_analysis.csv",

        index=False

    )

    errors.to_csv(

        report_dir / "misclassification_analysis.csv",

        index=False

    )

    ranking.to_csv(

        report_dir / "robustness_ranking.csv",

        index=False

    )

    if baseline_verification:

        pd.DataFrame(baseline_verification).to_csv(

            report_dir / "baseline_verification.csv",

            index=False

        )

    generate_visualizations(

        comparison,

        diseases,

        emergency,

        confidence,

        ranking,

        report_dir

    )

    # =====================================================
    # FINAL SUMMARY
    # =====================================================

    elapsed = time.perf_counter() - total_start

    summary = {

        "project": "ArogyaMitra AI",

        "phase": "12.6.1",

        "status": "completed",

        "dataset": "DDXPlus",

        "evaluation_date": datetime.now().isoformat(),

        "quick_mode": args.quick,

        "models_evaluated": len(MODEL_CONFIGS),

        "evaluation_cases": int(len(y)),

        "feature_count": EXPECTED_FEATURES,

        "disease_classes": EXPECTED_CLASSES,

        "evidence_groups": len(group_to_evidence),

        "experiments": len(EXPERIMENTS),

        "random_trials": args.trials,

        "model_evaluation_runs": completed_runs,

        "expected_model_evaluation_runs": total_runs,

        "random_seed": RANDOM_STATE,

        "initial_symptom_preserved": True,

        "demographics_preserved": True,

        "evidence_groups_preserved": True,

        "all_masks_verified": bool(

            all(item["verified"] for item in all_masking)

        ),

        "full_baseline_verified": (

            len(baseline_verification) == len(MODEL_CONFIGS)

            and all(

                item["verified"]

                for item in baseline_verification

            )

        ),

        "alignment": alignment_summary,

        "mean_original_evidence_groups": float(

            original_group_counts.mean()

        ),

        "monitored_disease_classes": list(

            emergency_classes.values()

        ),

        "high_confidence_threshold": (

            HIGH_CONFIDENCE_THRESHOLD

        ),

        "confidence_thresholds": CONFIDENCE_THRESHOLDS,

        "models_retrained": False,

        "test_dataset_used": False,

        "final_model_selected": False,

        "preliminary_robustness_leader": (

            ranking.iloc[0]["model"]

        ),

        "ranking_method": (

            "Mean macro F1 across one, two, three and "

            "five evidence-group budgets; followed by "

            "mean top-3 accuracy and log loss."

        ),

        "evaluation_time_seconds": elapsed,

        "limitations": [

            "DDXPlus contains simulated patient cases.",

            "Random evidence masking is not clinical validation.",

            "Recorded evidence groups are not equivalent to individual symptoms.",

            "Percentage budgets use ceiling rounding.",

            "Fixed budgets are capped by available evidence.",

            "Age, sex and initial evidence are always retained.",

            "Random masking does not reproduce real patient reporting behavior.",

            "Trial variation measures masking variability, not clinical uncertainty.",

            "Monitored disease classes are an experimental subset, not a complete emergency triage system.",

            "Confidence thresholds are experimental and not approved for patient decisions.",

            "Probabilities remain uncalibrated.",

            "The reserved test dataset has not been accessed.",

            "Final model selection remains pending."

        ]

    }

    require(

        completed_runs == total_runs,

        "Some model evaluation runs are missing."

    )

    save_json(

        summary,

        summary_path

    )

    print_section("PRELIMINARY ROBUSTNESS RANKING")

    print(

        ranking[[

            "preliminary_rank",

            "short_name",

            "early_accuracy",

            "early_macro_f1",

            "early_top3_accuracy",

            "early_log_loss"

        ]].to_string(

            index=False,

            float_format=lambda value: f"{value:.6f}"

        )

    )

    print_section("PARTIAL SYMPTOM EVALUATION COMPLETED")

    print(f"Models evaluated: {len(MODEL_CONFIGS)}")

    print(f"Validation cases: {len(y):,}")

    print(f"Experiments: {len(EXPERIMENTS)}")

    print(f"Random trials: {args.trials}")

    print(f"Evaluation runs: {completed_runs}")

    print(f"Duration: {elapsed / 60:.2f} minutes")

    print("Model retraining: NO")

    print("Reserved test access: NO")

    print(

        "Preliminary robustness leader: "

        f"{ranking.iloc[0]['model']}"

    )

    print("Final model selection: PENDING")

    print(f"Reports: {report_dir}")


if __name__ == "__main__":

    main()
