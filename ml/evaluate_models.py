
"""
ArogyaMitra AI
Phase 12.6 - Comprehensive Model Evaluation

Dataset: DDXPlus
Evaluation: Overlap-controlled validation dataset

This script does not train models or access the test dataset.
"""

import gc
import json
import time
import platform
from pathlib import Path
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
import sklearn
import xgboost

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import load_npz
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    top_k_accuracy_score,
    log_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc
)


# =========================================================
# 1. CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

CONTROLLED_DIR = PROCESSED_DIR / "overlap_controlled"

MODEL_DIR = BASE_DIR / "trained_models"

REPORT_DIR = BASE_DIR / "reports" / "model_evaluation"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_FEATURES = 990

EXPECTED_CLASSES = 49

EXPECTED_VALIDATION_CASES = 127977

RANDOM_STATE = 42

BATCH_SIZE = 10000

BENCHMARK_REPEATS = 5

BENCHMARK_BATCH_SIZE = 1000

RARE_DISEASE_THRESHOLD = 1000

CALIBRATION_BINS = 15

CLASS_IDS = np.arange(EXPECTED_CLASSES)

COLORS = [
    "#168779",
    "#65B8A6",
    "#2563EB",
    "#93C5FD",
    "#7C3AED",
    "#C4B5FD"
]

sns.set_theme(style="whitegrid")

MODEL_CONFIGS = [

    {
        "id": "rf_weighted",
        "name": "Random Forest Weighted",
        "short_name": "RF Weighted",
        "algorithm": "random_forest",
        "variant": "weighted",
        "file": "random_forest_weighted.joblib"
    },

    {
        "id": "rf_unweighted",
        "name": "Random Forest Unweighted",
        "short_name": "RF Unweighted",
        "algorithm": "random_forest",
        "variant": "unweighted",
        "file": "random_forest_unweighted.joblib"
    },

    {
        "id": "xgb_weighted",
        "name": "XGBoost Weighted",
        "short_name": "XGB Weighted",
        "algorithm": "xgboost",
        "variant": "weighted",
        "file": "xgboost_weighted.ubj"
    },

    {
        "id": "xgb_unweighted",
        "name": "XGBoost Unweighted",
        "short_name": "XGB Unweighted",
        "algorithm": "xgboost",
        "variant": "unweighted",
        "file": "xgboost_unweighted.ubj"
    },

    {
        "id": "lr_weighted",
        "name": "Logistic Regression Weighted",
        "short_name": "LR Weighted",
        "algorithm": "logistic_regression",
        "variant": "weighted",
        "file": "logistic_regression_weighted.joblib"
    },

    {
        "id": "lr_unweighted",
        "name": "Logistic Regression Unweighted",
        "short_name": "LR Unweighted",
        "algorithm": "logistic_regression",
        "variant": "unweighted",
        "file": "logistic_regression_unweighted.joblib"
    }

]


# =========================================================
# 2. UTILITY FUNCTIONS
# =========================================================

def print_section(title):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)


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


def save_figure(filename):

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / filename,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close()


def require(condition, message):

    if not condition:

        raise ValueError(message)


def format_duration(seconds):

    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)

    minutes, seconds = divmod(remainder, 60)

    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


# =========================================================
# 3. DATASET LOADING AND VERIFICATION
# =========================================================

def load_validation_dataset():

    print_section("LOADING VALIDATION DATASET")

    required_files = [

        CONTROLLED_DIR / "X_validation.npz",

        CONTROLLED_DIR / "y_validation.npy",

        CONTROLLED_DIR / "overlap_summary.json",

        PROCESSED_DIR / "feature_names.json",

        PROCESSED_DIR / "disease_mapping.json"

    ]

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(path)

    X = load_npz(
        CONTROLLED_DIR / "X_validation.npz"
    ).tocsr().astype(np.float32)

    X.sum_duplicates()

    X.eliminate_zeros()

    X.sort_indices()

    y = np.load(
        CONTROLLED_DIR / "y_validation.npy",
        allow_pickle=False
    )

    feature_names = load_json(
        PROCESSED_DIR / "feature_names.json"
    )

    disease_mapping = load_json(
        PROCESSED_DIR / "disease_mapping.json"
    )

    disease_names = [

        disease_mapping["id_to_disease"][str(i)]

        for i in CLASS_IDS

    ]

    require(
        X.shape == (
            EXPECTED_VALIDATION_CASES,
            EXPECTED_FEATURES
        ),
        f"Unexpected validation shape: {X.shape}"
    )

    require(
        y.shape == (X.shape[0],),
        "Validation label shape mismatch."
    )

    require(
        np.array_equal(np.unique(y), CLASS_IDS),
        "Validation disease classes mismatch."
    )

    require(
        len(feature_names) == EXPECTED_FEATURES,
        "Feature mapping length mismatch."
    )

    require(
        len(set(feature_names)) == EXPECTED_FEATURES,
        "Duplicate feature names detected."
    )

    require(
        feature_names[0] == "AGE",
        "AGE must be the first feature."
    )

    require(
        np.isfinite(X.data).all(),
        "Non-finite feature values detected."
    )

    print(f"Validation cases : {X.shape[0]:,}")

    print(f"Features         : {X.shape[1]}")

    print(f"Disease classes  : {len(disease_names)}")

    print("Dataset verification: PASSED")

    return X, y, feature_names, disease_names


# =========================================================
# 4. MODEL LOADING
# =========================================================

def load_model(config, feature_names, disease_names):

    model_path = MODEL_DIR / config["file"]

    if not model_path.exists():

        raise FileNotFoundError(model_path)

    require(
        model_path.stat().st_size > 0,
        f"Empty model file: {model_path}"
    )

    if config["algorithm"] == "xgboost":

        metadata_path = (
            MODEL_DIR
            / f"{model_path.stem}_metadata.json"
        )

        metadata = load_json(metadata_path)

        model = XGBClassifier(n_jobs=4)

        model.load_model(str(model_path))

        bundle = metadata

        require(
            metadata.get("explicit_age_encoding") is True,
            "XGBoost AGE encoding metadata mismatch."
        )

        require(
            int(model.best_iteration)
            == int(metadata["best_iteration"]),
            "XGBoost best iteration mismatch."
        )

    else:

        bundle = joblib.load(model_path)

        model = bundle["model"]

        if config["algorithm"] == "random_forest":

            model.set_params(n_jobs=4)

    require(
        bundle.get("quick_mode") is False,
        "Quick model cannot be used for full evaluation."
    )

    require(
        list(bundle["feature_names"]) == list(feature_names),
        "Model feature order mismatch."
    )

    require(
        list(bundle["disease_names"]) == list(disease_names),
        "Model disease mapping mismatch."
    )

    require(
        model.n_features_in_ == EXPECTED_FEATURES,
        "Model feature count mismatch."
    )

    require(
        np.array_equal(model.classes_, CLASS_IDS),
        "Model class order mismatch."
    )

    expected_weighted = config["variant"] == "weighted"

    if config["algorithm"] == "random_forest":

        expected_class_weight = (
            "balanced_subsample"
            if expected_weighted
            else None
        )

        require(
            model.class_weight == expected_class_weight,
            "Random Forest weighting mismatch."
        )

    else:

        require(
            bundle.get("weighted") == expected_weighted,
            "Model weighting mismatch."
        )

    if config["algorithm"] == "logistic_regression":

        require(
            bundle.get("converged") is True,
            "Logistic Regression did not converge."
        )

    print(f"Loaded model: {config['name']}")

    print(f"Features    : {model.n_features_in_}")

    print(f"Classes     : {len(model.classes_)}")

    print(
        f"Model size  : "
        f"{model_path.stat().st_size / 1024**2:.4f} MiB"
    )

    return model, bundle


# =========================================================
# 5. MODEL-SPECIFIC FEATURE TRANSFORMATION
# =========================================================

def prepare_xgboost_matrix(X):

    """
    Preserve explicit AGE values, including age zero.

    Other implicit sparse entries retain the missing-value
    representation used during XGBoost training.
    """

    X = X.tocsr().astype(np.float32, copy=True)

    X.sum_duplicates()

    X.eliminate_zeros()

    X.sort_indices()

    ages = X[:, 0].toarray().ravel()

    rows = np.arange(X.shape[0])

    age_column = sp.csr_matrix(

        (
            ages,
            (
                rows,
                np.zeros(X.shape[0], dtype=np.int32)
            )
        ),

        shape=(X.shape[0], 1),

        dtype=np.float32

    )

    result = sp.hstack(

        [age_column, X[:, 1:]],

        format="csr",

        dtype=np.float32

    )

    result.sort_indices()

    return result


def prepare_model_input(X, config, bundle):

    algorithm = config["algorithm"]

    if algorithm == "random_forest":

        return X

    if algorithm == "xgboost":

        return prepare_xgboost_matrix(X)

    if algorithm == "logistic_regression":

        scale = np.asarray(
            bundle["feature_scale"],
            dtype=np.float32
        )

        require(
            scale.shape == (EXPECTED_FEATURES,),
            "Invalid Logistic Regression feature scale."
        )

        require(
            np.isfinite(scale).all()
            and np.all(scale > 0),
            "Invalid feature scaling values."
        )

        result = X.copy().astype(np.float32)

        result.data /= scale[result.indices]

        return result

    raise ValueError(f"Unknown algorithm: {algorithm}")


# =========================================================
# 6. INDEPENDENT MODEL PREDICTION
# =========================================================

def predict_in_batches(model, X):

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

        print(
            f"\rPredicted {end:,}/{X.shape[0]:,} cases",
            end="",
            flush=True
        )

    print()

    elapsed = time.perf_counter() - start_time

    require(
        np.isfinite(probabilities).all(),
        "Invalid probability values."
    )

    require(
        np.all(probabilities >= 0)
        and np.all(probabilities <= 1),
        "Probabilities outside the valid range."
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
# 7. SAVED PREDICTION VERIFICATION
# =========================================================

def verify_saved_predictions(config, y, probabilities):

    original_dir = (

        BASE_DIR
        / "reports"
        / config["algorithm"]
        / config["variant"]

    )

    saved_labels = np.load(

        original_dir / "validation_labels.npy",

        allow_pickle=False

    )

    saved_probabilities = np.load(

        original_dir / "validation_probabilities.npy",

        allow_pickle=False

    )

    require(
        np.array_equal(saved_labels, y),
        "Saved validation label order mismatch."
    )

    require(
        saved_probabilities.shape == probabilities.shape,
        "Saved probability shape mismatch."
    )

    require(
        np.isfinite(saved_probabilities).all(),
        "Saved probabilities contain invalid values."
    )

    difference = np.abs(
        probabilities - saved_probabilities
    )

    max_difference = float(difference.max())

    mean_difference = float(difference.mean())

    agreement = float(

        np.mean(

            np.argmax(probabilities, axis=1)

            == np.argmax(saved_probabilities, axis=1)

        )

    )

    verified = bool(

        np.allclose(

            probabilities,

            saved_probabilities,

            atol=1e-5,

            rtol=1e-4

        )

        and agreement == 1.0

    )

    print(f"Prediction agreement: {agreement:.6%}")

    print(f"Maximum probability difference: {max_difference:.8f}")

    require(
        verified,
        f"Saved prediction verification failed: {config['name']}"
    )

    return {

        "verified": verified,

        "prediction_agreement": agreement,

        "maximum_probability_difference": max_difference,

        "mean_probability_difference": mean_difference

    }


# =========================================================
# 8. CALIBRATION ANALYSIS
# =========================================================

def calculate_calibration(y, predictions, probabilities):

    confidence = probabilities.max(axis=1)

    correct = (predictions == y).astype(np.float64)

    boundaries = np.linspace(
        0.0,
        1.0,
        CALIBRATION_BINS + 1
    )

    ece = 0.0

    mce = 0.0

    bin_records = []

    for index in range(CALIBRATION_BINS):

        lower = boundaries[index]

        upper = boundaries[index + 1]

        if index == CALIBRATION_BINS - 1:

            mask = (
                (confidence >= lower)
                & (confidence <= upper)
            )

        else:

            mask = (
                (confidence >= lower)
                & (confidence < upper)
            )

        count = int(mask.sum())

        if count == 0:

            continue

        bin_accuracy = float(correct[mask].mean())

        bin_confidence = float(confidence[mask].mean())

        gap = abs(bin_accuracy - bin_confidence)

        ece += (count / len(y)) * gap

        mce = max(mce, gap)

        bin_records.append({

            "bin": index + 1,

            "lower_bound": float(lower),

            "upper_bound": float(upper),

            "count": count,

            "accuracy": bin_accuracy,

            "confidence": bin_confidence,

            "calibration_gap": gap

        })

    # Multiclass Brier score:
    # Mean sum of squared probability errors per patient.

    true_class_probabilities = probabilities[
        np.arange(len(y)), y
    ]

    squared_sum = np.sum(
        probabilities.astype(np.float64) ** 2,
        axis=1
    )

    brier_score = float(

        np.mean(

            squared_sum

            - 2.0 * true_class_probabilities

            + 1.0

        )

    )

    incorrect_mask = predictions != y

    high_confidence_errors = int(

        np.sum(

            incorrect_mask

            & (confidence >= 0.90)

        )

    )

    metrics = {

        "brier_score": brier_score,

        "expected_calibration_error": float(ece),

        "maximum_calibration_error": float(mce),

        "mean_confidence": float(confidence.mean()),

        "mean_incorrect_confidence": (

            float(confidence[incorrect_mask].mean())

            if incorrect_mask.any()

            else None

        ),

        "high_confidence_errors": high_confidence_errors

    }

    return metrics, bin_records


# =========================================================
# 9. CLASSIFICATION METRICS
# =========================================================

def calculate_metrics(y, predictions, probabilities):

    metrics = {

        "accuracy": float(
            accuracy_score(y, predictions)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),

        "macro_precision": float(

            precision_score(

                y,
                predictions,
                average="macro",
                zero_division=0

            )

        ),

        "macro_recall": float(

            recall_score(

                y,
                predictions,
                average="macro",
                zero_division=0

            )

        ),

        "macro_f1": float(

            f1_score(

                y,
                predictions,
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

        "roc_auc_macro_ovr": float(

            roc_auc_score(

                y,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=CLASS_IDS

            )

        ),

        "roc_auc_weighted_ovr": float(

            roc_auc_score(

                y,
                probabilities,
                multi_class="ovr",
                average="weighted",
                labels=CLASS_IDS

            )

        ),

        "correct_predictions": int(
            np.sum(y == predictions)
        ),

        "incorrect_predictions": int(
            np.sum(y != predictions)
        ),

        "validation_cases": int(len(y))

    }

    calibration, bins = calculate_calibration(

        y,

        predictions,

        probabilities

    )

    metrics.update(calibration)

    return metrics, bins


# =========================================================
# 10. DISEASE-WISE PERFORMANCE
# =========================================================

def calculate_disease_performance(

    config,

    y,

    predictions,

    disease_names,

    training_counts

):

    report = classification_report(

        y,

        predictions,

        labels=CLASS_IDS,

        target_names=disease_names,

        output_dict=True,

        zero_division=0

    )

    records = []

    for disease in disease_names:

        values = report[disease]

        training_support = int(
            training_counts[disease]
        )

        records.append({

            "model": config["name"],

            "short_name": config["short_name"],

            "disease": disease,

            "precision": float(values["precision"]),

            "recall": float(values["recall"]),

            "f1_score": float(values["f1-score"]),

            "validation_support": int(values["support"]),

            "training_support": training_support,

            "rare_disease": (
                training_support < RARE_DISEASE_THRESHOLD
            )

        })

    return records


# =========================================================
# 11. MISCLASSIFICATION ANALYSIS
# =========================================================

def analyze_misclassifications(

    config,

    y,

    predictions,

    disease_names

):

    matrix = confusion_matrix(

        y,

        predictions,

        labels=CLASS_IDS

    )

    records = []

    for actual in CLASS_IDS:

        support = int(matrix[actual].sum())

        for predicted in CLASS_IDS:

            if actual == predicted:

                continue

            count = int(matrix[actual, predicted])

            if count == 0:

                continue

            records.append({

                "model": config["name"],

                "actual_disease": disease_names[actual],

                "predicted_disease": disease_names[predicted],

                "error_count": count,

                "actual_disease_support": support,

                "error_rate": count / support

            })

    model_report_dir = REPORT_DIR / config["id"]

    model_report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(

        matrix,

        index=disease_names,

        columns=disease_names

    ).to_csv(
        model_report_dir / "confusion_matrix.csv"
    )

    normalized = matrix / np.maximum(
        matrix.sum(axis=1, keepdims=True),
        1
    )

    plt.figure(figsize=(18, 15))

    sns.heatmap(

        normalized,

        cmap="Blues",

        vmin=0,

        vmax=1,

        xticklabels=disease_names,

        yticklabels=disease_names

    )

    plt.title(
        f"{config['name']} - Normalized Confusion Matrix"
    )

    plt.xlabel("Predicted disease")

    plt.ylabel("Actual disease")

    plt.xticks(rotation=90, fontsize=7)

    plt.yticks(rotation=0, fontsize=7)

    save_figure(
        f"{config['id']}/confusion_matrix.png"
    )

    return records


# =========================================================
# 12. INFERENCE SPEED BENCHMARK
# =========================================================

def benchmark_inference(model, X, config, bundle):

    rng = np.random.default_rng(RANDOM_STATE)

    indices = rng.choice(

        X.shape[0],

        size=BENCHMARK_BATCH_SIZE,

        replace=False

    )

    sample = X[indices]

    single_patient = sample[:1]

    prepared = prepare_model_input(
        sample,
        config,
        bundle
    )

    prepared_single = prepare_model_input(
        single_patient,
        config,
        bundle
    )

    # Warm-up calls excluded from timing.

    model.predict_proba(prepared)

    model.predict_proba(prepared_single)

    batch_times = []

    single_times = []

    end_to_end_times = []

    for _ in range(BENCHMARK_REPEATS):

        start = time.perf_counter()

        model.predict_proba(prepared)

        batch_times.append(
            time.perf_counter() - start
        )

        start = time.perf_counter()

        for _ in range(20):

            model.predict_proba(prepared_single)

        single_times.append(

            (time.perf_counter() - start) / 20

        )

        start = time.perf_counter()

        transformed = prepare_model_input(

            single_patient,

            config,

            bundle

        )

        model.predict_proba(transformed)

        end_to_end_times.append(
            time.perf_counter() - start
        )

    median_batch = float(np.median(batch_times))

    return {

        "model": config["name"],

        "short_name": config["short_name"],

        "batch_size": BENCHMARK_BATCH_SIZE,

        "repeats": BENCHMARK_REPEATS,

        "batch_inference_ms": median_batch * 1000,

        "single_patient_ms": float(
            np.median(single_times) * 1000
        ),

        "single_patient_end_to_end_ms": float(
            np.median(end_to_end_times) * 1000
        ),

        "patients_per_second": (

            BENCHMARK_BATCH_SIZE / median_batch

        )

    }


# =========================================================
# 13. ROC CURVE GENERATION
# =========================================================

def calculate_macro_roc(y, probabilities):

    common_fpr = np.linspace(0, 1, 1001)

    mean_tpr = np.zeros_like(common_fpr)

    for class_id in CLASS_IDS:

        binary_labels = (y == class_id).astype(np.int8)

        fpr, tpr, _ = roc_curve(

            binary_labels,

            probabilities[:, class_id]

        )

        mean_tpr += np.interp(

            common_fpr,

            fpr,

            tpr

        )

    mean_tpr /= EXPECTED_CLASSES

    mean_tpr[-1] = 1.0

    return common_fpr, mean_tpr


# =========================================================
# 14. ORIGINAL TRAINING INFORMATION
# =========================================================

def get_training_information(config):

    path = (

        BASE_DIR

        / "reports"

        / config["algorithm"]

        / config["variant"]

        / "training_summary.json"

    )

    summary = load_json(path)

    require(
        summary.get("status") == "completed",
        "Original training summary is incomplete."
    )

    require(
        summary.get("test_dataset_used") is False,
        "Original training summary reports test usage."
    )

    if config["algorithm"] == "xgboost":

        fitting_cases = summary.get(
            "model_fitting_cases"
        )

    else:

        fitting_cases = summary.get(
            "training_cases"
        )

    model_path = MODEL_DIR / config["file"]

    metadata_path = (

        MODEL_DIR

        / f"{model_path.stem}_metadata.json"

    )

    metadata_bytes = (

        metadata_path.stat().st_size

        if metadata_path.exists()

        else 0

    )

    return {

        "training_time_seconds": summary.get(
            "training_time_seconds"
        ),

        "model_fitting_cases": fitting_cases,

        "early_stopping_cases": summary.get(
            "early_stopping_cases",
            0
        ),

        "model_size_mib": (

            model_path.stat().st_size / 1024**2

        ),

        "model_and_metadata_mib": (

            (
                model_path.stat().st_size
                + metadata_bytes
            ) / 1024**2

        ),

        "report_recovered": summary.get(
            "report_recovered",
            False
        )

    }


# =========================================================
# 15. COMPARATIVE BAR CHARTS
# =========================================================

def plot_metric(

    dataframe,

    column,

    title,

    filename,

    higher_is_better=True,

    percentage=False

):

    data = dataframe.sort_values(

        column,

        ascending=not higher_is_better

    ).copy()

    values = data[column].to_numpy()

    if percentage:

        values = values * 100

    fig, ax = plt.subplots(figsize=(11, 6))

    bars = ax.barh(

        data["short_name"],

        values,

        color=COLORS

    )

    ax.invert_yaxis()

    ax.set_title(title, fontsize=15, fontweight="bold")

    ax.set_xlim(left=0)

    for bar, value in zip(bars, values):

        label = (

            f"{value:.4f}%"

            if percentage

            else f"{value:.6g}"

        )

        ax.annotate(

            label,

            (

                bar.get_width(),

                bar.get_y() + bar.get_height() / 2

            ),

            xytext=(5, 0),

            textcoords="offset points",

            va="center",

            fontsize=9

        )

    ax.set_xlim(
        0,
        max(values.max() * 1.22, 1e-8)
    )

    save_figure(filename)


# =========================================================
# 16. COMPARATIVE VISUALIZATIONS
# =========================================================

def generate_visualizations(

    comparison,

    diseases,

    benchmarks,

    calibration_bins,

    roc_data

):

    print_section("GENERATING COMPARATIVE VISUALIZATIONS")

    chart_configs = [

        (
            "accuracy",
            "Model Accuracy Comparison",
            "accuracy_comparison.png",
            True,
            True
        ),

        (
            "macro_f1",
            "Macro F1-Score Comparison",
            "macro_f1_comparison.png",
            True,
            True
        ),

        (
            "balanced_accuracy",
            "Balanced Accuracy Comparison",
            "balanced_accuracy_comparison.png",
            True,
            True
        ),

        (
            "log_loss",
            "Multiclass Log Loss Comparison",
            "log_loss_comparison.png",
            False,
            False
        ),

        (
            "brier_score",
            "Multiclass Brier Score Comparison",
            "brier_score_comparison.png",
            False,
            False
        ),

        (
            "expected_calibration_error",
            "Top-Label Calibration Error Comparison",
            "calibration_error_comparison.png",
            False,
            False
        ),

        (
            "incorrect_predictions",
            "Incorrect Predictions Comparison",
            "prediction_errors_comparison.png",
            False,
            False
        ),

        (
            "model_size_mib",
            "Model File Size (MiB)",
            "model_size_comparison.png",
            False,
            False
        ),

        (
            "roc_auc_macro_ovr",
            "Macro One-vs-Rest ROC-AUC",
            "roc_auc_comparison.png",
            True,
            False
        )

    ]

    for column, title, filename, higher, percent in chart_configs:

        plot_metric(

            comparison,

            column,

            title,

            filename,

            higher,

            percent

        )

    plot_metric(

        benchmarks,

        "single_patient_end_to_end_ms",

        "Single Patient Inference Latency (ms)",

        "inference_speed_comparison.png",

        False

    )

    plot_metric(

        benchmarks,

        "patients_per_second",

        "Batch Prediction Throughput (Patients/Second)",

        "throughput_comparison.png",

        True

    )

    # Disease-wise F1 heatmap.

    pivot = diseases.pivot(

        index="disease",

        columns="short_name",

        values="f1_score"

    )

    pivot = pivot.loc[
        pivot.mean(axis=1).sort_values().index
    ]

    plt.figure(figsize=(13, 19))

    sns.heatmap(

        pivot,

        annot=True,

        fmt=".3f",

        cmap="RdYlGn",

        vmin=0,

        vmax=1,

        linewidths=0.3

    )

    plt.title("Disease-wise F1-Score Comparison")

    plt.xlabel("Model")

    plt.ylabel("Disease")

    save_figure("disease_performance_heatmap.png")

    # Calibration curves.

    plt.figure(figsize=(10, 8))

    plt.plot(

        [0, 1],

        [0, 1],

        "--",

        color="gray",

        label="Perfect calibration"

    )

    for config, color in zip(MODEL_CONFIGS, COLORS):

        subset = calibration_bins[

            calibration_bins["model"] == config["name"]

        ].sort_values("confidence")

        plt.plot(

            subset["confidence"],

            subset["accuracy"],

            marker="o",

            markersize=4,

            color=color,

            label=config["short_name"]

        )

    plt.xlabel("Mean predicted confidence")

    plt.ylabel("Observed accuracy")

    plt.title("Top-Label Reliability Diagram")

    plt.xlim(0, 1)

    plt.ylim(0, 1)

    plt.legend()

    save_figure("calibration_curves.png")

    # Macro ROC curves.

    plt.figure(figsize=(10, 8))

    for config, color in zip(MODEL_CONFIGS, COLORS):

        fpr, tpr = roc_data[config["id"]]

        plt.plot(

            fpr,

            tpr,

            color=color,

            label=config["short_name"]

        )

    plt.plot(

        [0, 1],

        [0, 1],

        "--",

        color="gray"

    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("Macro-Averaged One-vs-Rest ROC Curves")

    plt.legend(loc="lower right")

    save_figure("roc_curves.png")

    # Rare disease recall.

    rare = diseases[diseases["rare_disease"]]

    if not rare.empty:

        plt.figure(figsize=(12, 7))

        sns.barplot(

            data=rare,

            x="disease",

            y="recall",

            hue="short_name",

            errorbar=None

        )

        plt.ylim(0, 1.05)

        plt.title("Rare Disease Recall Comparison")

        plt.xticks(rotation=25, ha="right")

        plt.ylabel("Recall")

        save_figure("rare_disease_recall.png")

    print("Comparative visualizations generated.")


# =========================================================
# 17. MODEL RANKING
# =========================================================

def generate_model_ranking(comparison):

    ranking = comparison.copy()

    ranking["accuracy_rank"] = ranking[
        "accuracy"
    ].rank(
        ascending=False,
        method="min"
    ).astype(int)

    ranking["macro_f1_rank"] = ranking[
        "macro_f1"
    ].rank(
        ascending=False,
        method="min"
    ).astype(int)

    ranking["log_loss_rank"] = ranking[
        "log_loss"
    ].rank(
        ascending=True,
        method="min"
    ).astype(int)

    ranking["brier_score_rank"] = ranking[
        "brier_score"
    ].rank(
        ascending=True,
        method="min"
    ).astype(int)

    ranking["model_size_rank"] = ranking[
        "model_size_mib"
    ].rank(
        ascending=True,
        method="min"
    ).astype(int)

    ranking = ranking.sort_values(

        ["macro_f1", "log_loss"],

        ascending=[False, True]

    )

    ranking.insert(

        0,

        "preliminary_rank",

        np.arange(1, len(ranking) + 1)

    )

    ranking.to_csv(

        REPORT_DIR / "model_ranking.csv",

        index=False

    )

    return ranking


# =========================================================
# 18. MAIN EVALUATION PIPELINE
# =========================================================

def main():

    total_start = time.perf_counter()

    summary_path = REPORT_DIR / "evaluation_summary.json"

    # Remove old completion marker before a new evaluation.

    if summary_path.exists():

        summary_path.unlink()

    print_section(
        "AROGYAMITRA AI - COMPREHENSIVE MODEL EVALUATION"
    )

    print("Phase: 12.6")

    print("Models: 6")

    print("Dataset: Overlap-controlled validation")

    print("Model retraining: Disabled")

    print("Test dataset access: Disabled")

    X, y, feature_names, disease_names = (
        load_validation_dataset()
    )

    disease_mapping = load_json(

        PROCESSED_DIR / "disease_mapping.json"

    )

    training_counts = disease_mapping[
        "training_class_counts"
    ]

    all_metrics = []

    all_diseases = []

    all_errors = []

    all_benchmarks = []

    all_calibration_bins = []

    all_verification = []

    roc_data = {}

    for index, config in enumerate(MODEL_CONFIGS, start=1):

        print_section(

            f"MODEL {index}/6 - {config['name'].upper()}"

        )

        model, bundle = load_model(

            config,

            feature_names,

            disease_names

        )

        start = time.perf_counter()

        prepared_X = prepare_model_input(

            X,

            config,

            bundle

        )

        preparation_time = time.perf_counter() - start

        predictions, probabilities, prediction_time = (
            predict_in_batches(model, prepared_X)
        )

        verification = verify_saved_predictions(

            config,

            y,

            probabilities

        )

        verification["model"] = config["name"]

        all_verification.append(verification)

        metrics, bins = calculate_metrics(

            y,

            predictions,

            probabilities

        )

        metrics.update({

            "model": config["name"],

            "short_name": config["short_name"],

            "algorithm": config["algorithm"],

            "variant": config["variant"],

            "preparation_time_seconds": preparation_time,

            "validation_prediction_seconds": prediction_time,

            "prediction_verified": verification["verified"]

        })

        metrics.update(
            get_training_information(config)
        )

        all_metrics.append(metrics)

        diseases = calculate_disease_performance(

            config,

            y,

            predictions,

            disease_names,

            training_counts

        )

        all_diseases.extend(diseases)

        errors = analyze_misclassifications(

            config,

            y,

            predictions,

            disease_names

        )

        all_errors.extend(errors)

        benchmark = benchmark_inference(

            model,

            X,

            config,

            bundle

        )

        all_benchmarks.append(benchmark)

        for record in bins:

            record["model"] = config["name"]

            all_calibration_bins.append(record)

        roc_data[config["id"]] = calculate_macro_roc(

            y,

            probabilities

        )

        model_report_dir = REPORT_DIR / config["id"]

        save_json(

            metrics,

            model_report_dir / "evaluation_metrics.json"

        )

        pd.DataFrame(diseases).to_csv(

            model_report_dir / "disease_performance.csv",

            index=False

        )

        print(f"Accuracy       : {metrics['accuracy']:.6%}")

        print(f"Macro F1       : {metrics['macro_f1']:.6%}")

        print(f"Log loss       : {metrics['log_loss']:.8f}")

        print(f"Brier score    : {metrics['brier_score']:.8f}")

        print(

            f"Calibration ECE: "

            f"{metrics['expected_calibration_error']:.8f}"

        )

        print(

            f"Incorrect cases: "

            f"{metrics['incorrect_predictions']:,}"

        )

        print(

            f"Single patient : "

            f"{benchmark['single_patient_end_to_end_ms']:.4f} ms"

        )

        print("Model evaluation: COMPLETED")

        del model

        del bundle

        del prepared_X

        del probabilities

        del predictions

        gc.collect()

    # =====================================================
    # CONSOLIDATED REPORTS
    # =====================================================

    print_section("GENERATING CONSOLIDATED REPORTS")

    comparison = pd.DataFrame(all_metrics)

    diseases = pd.DataFrame(all_diseases)

    errors = pd.DataFrame(all_errors)

    benchmarks = pd.DataFrame(all_benchmarks)

    calibration_bins = pd.DataFrame(all_calibration_bins)

    verification_df = pd.DataFrame(all_verification)

    comparison.to_csv(

        REPORT_DIR / "comprehensive_model_comparison.csv",

        index=False

    )

    diseases.to_csv(

        REPORT_DIR / "disease_wise_comparison.csv",

        index=False

    )

    if not errors.empty:

        errors = errors.sort_values(

            "error_count",

            ascending=False

        )

    errors.to_csv(

        REPORT_DIR / "misclassification_analysis.csv",

        index=False

    )

    benchmarks.to_csv(

        REPORT_DIR / "inference_benchmark.csv",

        index=False

    )

    verification_df.to_csv(

        REPORT_DIR / "prediction_verification.csv",

        index=False

    )

    calibration_bins.to_csv(

        REPORT_DIR / "calibration_bins.csv",

        index=False

    )

    calibration_columns = [

        "model",

        "log_loss",

        "brier_score",

        "expected_calibration_error",

        "maximum_calibration_error",

        "mean_confidence",

        "mean_incorrect_confidence",

        "high_confidence_errors"

    ]

    comparison[calibration_columns].to_csv(

        REPORT_DIR / "calibration_comparison.csv",

        index=False

    )

    rare_diseases = diseases[
        diseases["rare_disease"]
    ].copy()

    rare_diseases.to_csv(

        REPORT_DIR / "rare_disease_analysis.csv",

        index=False

    )

    rare_summary = rare_diseases.groupby(

        "model",

        as_index=False

    ).agg(

        rare_disease_count=("disease", "count"),

        rare_macro_f1=("f1_score", "mean"),

        rare_macro_recall=("recall", "mean"),

        minimum_rare_recall=("recall", "min")

    )

    rare_summary.to_csv(

        REPORT_DIR / "rare_disease_summary.csv",

        index=False

    )

    ranking = generate_model_ranking(comparison)

    generate_visualizations(

        comparison,

        diseases,

        benchmarks,

        calibration_bins,

        roc_data

    )

    # =====================================================
    # CATEGORY LEADERS
    # =====================================================

    leaders = {

        "highest_accuracy": comparison.loc[

            comparison["accuracy"].idxmax(),

            "model"

        ],

        "highest_macro_f1": comparison.loc[

            comparison["macro_f1"].idxmax(),

            "model"

        ],

        "highest_balanced_accuracy": comparison.loc[

            comparison["balanced_accuracy"].idxmax(),

            "model"

        ],

        "lowest_log_loss": comparison.loc[

            comparison["log_loss"].idxmin(),

            "model"

        ],

        "lowest_brier_score": comparison.loc[

            comparison["brier_score"].idxmin(),

            "model"

        ],

        "lowest_calibration_error": comparison.loc[

            comparison["expected_calibration_error"].idxmin(),

            "model"

        ],

        "smallest_model": comparison.loc[

            comparison["model_size_mib"].idxmin(),

            "model"

        ],

        "fastest_single_patient_inference": benchmarks.loc[

            benchmarks["single_patient_end_to_end_ms"].idxmin(),

            "model"

        ]

    }

    elapsed = time.perf_counter() - total_start

    summary = {

        "project": "ArogyaMitra AI",

        "phase": "12.6",

        "dataset": "DDXPlus",

        "status": "completed",

        "evaluation_date": datetime.now().isoformat(),

        "models_evaluated": len(MODEL_CONFIGS),

        "validation_cases": int(len(y)),

        "feature_count": EXPECTED_FEATURES,

        "disease_classes": EXPECTED_CLASSES,

        "validation_dataset": "overlap_controlled",

        "test_dataset_used": False,

        "models_retrained": False,

        "all_predictions_verified": bool(

            verification_df["verified"].all()

        ),

        "rare_disease_definition": (

            "Fewer than 1000 cases in the training dataset"

        ),

        "calibration_bins": CALIBRATION_BINS,

        "ranking_method": (

            "Descending macro F1, followed by ascending log loss"

        ),

        "preliminary_leader": ranking.iloc[0]["model"],

        "final_model_selected": False,

        "category_leaders": leaders,

        "evaluation_time_seconds": elapsed,

        "evaluation_duration": format_duration(elapsed),

        "python_version": platform.python_version(),

        "sklearn_version": sklearn.__version__,

        "xgboost_version": xgboost.__version__,

        "limitations": [

            "DDXPlus contains simulated patient cases.",

            "Results do not establish clinical reliability.",

            "Full-evidence validation may overestimate symptom checker performance.",

            "Partial symptom evaluation remains pending.",

            "Probabilities have not been calibrated.",

            "XGBoost uses a smaller fitting subset for early stopping.",

            "Weighted Logistic Regression training duration is unavailable.",

            "Rare disease threshold is an experimental project definition.",

            "Inference benchmarks depend on local hardware and thread settings.",

            "Top-label ECE is bin-dependent and does not measure all class-wise calibration.",

            "Final model selection requires further evaluation."

        ]

    }

    save_json(summary, summary_path)

    # =====================================================
    # TERMINAL SUMMARY
    # =====================================================

    print_section("FINAL VALIDATION LEADERBOARD")

    display_columns = [

        "preliminary_rank",

        "short_name",

        "accuracy",

        "macro_f1",

        "log_loss",

        "brier_score",

        "expected_calibration_error",

        "incorrect_predictions"

    ]

    print(

        ranking[display_columns].to_string(

            index=False,

            float_format=lambda value: f"{value:.6f}"

        )

    )

    print_section("CATEGORY LEADERS")

    for category, model_name in leaders.items():

        print(f"{category}: {model_name}")

    print_section("COMPREHENSIVE EVALUATION COMPLETED")

    print(f"Models evaluated : {len(MODEL_CONFIGS)}")

    print(f"Validation cases : {len(y):,}")

    print("Predictions verified: YES")

    print("Model retraining: NO")

    print("Test dataset used: NO")

    print(f"Total duration: {format_duration(elapsed)}")

    print(f"Reports: {REPORT_DIR}")

    print(

        f"Preliminary leader: "

        f"{ranking.iloc[0]['model']}"

    )

    print("Final model selection: PENDING")


if __name__ == "__main__":

    main()
