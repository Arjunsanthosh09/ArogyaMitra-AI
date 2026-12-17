
import argparse
import json
import time
import platform
import warnings
import gc

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import joblib
import sklearn

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from scipy.sparse import load_npz

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
    log_loss
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

CONTROLLED_DIR = PROCESSED_DIR / "overlap_controlled"

MODEL_DIR = BASE_DIR / "trained_models"

REPORT_DIR = BASE_DIR / "reports" / "logistic_regression"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

EXPECTED_FEATURES = 990

EXPECTED_CLASSES = 49

PREDICTION_BATCH_SIZE = 10000

PRIMARY_COLOR = "#168779"

SECONDARY_COLOR = "#103e43"


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def print_section(title):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)


def format_duration(seconds):

    seconds = int(seconds)

    hours, remainder = divmod(seconds, 3600)

    minutes, seconds = divmod(remainder, 60)

    if hours:

        return f"{hours}h {minutes}m {seconds}s"

    return f"{minutes}m {seconds}s"


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )


def save_figure(fig, path):

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# COMMAND LINE ARGUMENTS
# ==========================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "ArogyaMitra AI Logistic Regression Training"
        )
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Train using a 100,000-case sample."
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--compare-unweighted",
        action="store_true",
        help="Train weighted and unweighted models."
    )

    group.add_argument(
        "--unweighted-only",
        action="store_true",
        help="Train only the unweighted model."
    )

    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Override maximum solver iterations."
    )

    parser.add_argument(
        "--c",
        type=float,
        default=1.0,
        help="Inverse regularisation strength."
    )

    args = parser.parse_args()

    if args.max_iter is not None:

        if args.max_iter < 1:

            parser.error(
                "--max-iter must be at least 1."
            )

    if not np.isfinite(args.c) or args.c <= 0:

        parser.error("--c must be positive and finite.")

    return args


# ==========================================
# VERIFY DATASET FILES
# ==========================================

def verify_files():

    print_section("1. VERIFYING DATASET FILES")

    required_files = [

        PROCESSED_DIR / "X_train.npz",

        PROCESSED_DIR / "y_train.npy",

        PROCESSED_DIR / "feature_names.json",

        PROCESSED_DIR / "disease_mapping.json",

        PROCESSED_DIR / "evidence_mapping.json",

        PROCESSED_DIR / "preprocessing_summary.json",

        CONTROLLED_DIR / "X_validation.npz",

        CONTROLLED_DIR / "y_validation.npy",

        CONTROLLED_DIR / "overlap_summary.json"

    ]

    for path in required_files:

        if not path.is_file():

            raise FileNotFoundError(
                f"Missing required file: {path}"
            )

        print(f"[FOUND] {path.name}")

    preprocessing = load_json(
        PROCESSED_DIR / "preprocessing_summary.json"
    )

    if preprocessing.get("status") != "completed":

        raise ValueError(
            "Dataset preprocessing is incomplete."
        )

    overlap = load_json(
        CONTROLLED_DIR / "overlap_summary.json"
    )

    if overlap["validation"]["missing_class_ids"]:

        raise ValueError(
            "Validation dataset is missing disease classes."
        )


# ==========================================
# LOAD PROCESSED DATASETS
# ==========================================

def load_datasets():

    print_section("2. LOADING PROCESSED DATASETS")

    X_train = load_npz(
        PROCESSED_DIR / "X_train.npz"
    ).tocsr().astype(np.float32, copy=False)

    y_train = np.load(
        PROCESSED_DIR / "y_train.npy",
        allow_pickle=False
    )

    X_val = load_npz(
        CONTROLLED_DIR / "X_validation.npz"
    ).tocsr().astype(np.float32, copy=False)

    y_val = np.load(
        CONTROLLED_DIR / "y_validation.npy",
        allow_pickle=False
    )

    feature_names = load_json(
        PROCESSED_DIR / "feature_names.json"
    )

    disease_mapping = load_json(
        PROCESSED_DIR / "disease_mapping.json"
    )

    class_ids = np.arange(EXPECTED_CLASSES)

    disease_names = [

        disease_mapping["id_to_disease"][str(i)]

        for i in class_ids

    ]

    if len(feature_names) != EXPECTED_FEATURES:

        raise ValueError(
            "Incorrect number of feature names."
        )

    if len(set(feature_names)) != len(feature_names):

        raise ValueError("Duplicate feature names.")

    if feature_names[0] != "AGE":

        raise ValueError(
            "AGE must be the first input feature."
        )

    for name, X, y in [

        ("Training", X_train, y_train),

        ("Validation", X_val, y_val)

    ]:

        X.sum_duplicates()

        X.eliminate_zeros()

        X.sort_indices()

        if X.shape[0] != len(y):

            raise ValueError(
                f"{name}: Feature-label mismatch."
            )

        if X.shape[1] != EXPECTED_FEATURES:

            raise ValueError(
                f"{name}: Incorrect feature count."
            )

        if not np.isfinite(X.data).all():

            raise ValueError(
                f"{name}: Invalid feature values."
            )

        if not np.array_equal(
            np.unique(y),
            class_ids
        ):

            raise ValueError(
                f"{name}: Invalid disease classes."
            )

        print(f"\n{name} dataset:")

        print(f"Feature shape: {X.shape}")

        print(f"Label shape: {y.shape}")

        print(f"Stored values: {X.nnz:,}")

        print(f"Data type: {X.dtype}")

    return (

        X_train,

        y_train,

        X_val,

        y_val,

        feature_names,

        disease_names

    )


# ==========================================
# QUICK TRAINING DATASET
# ==========================================

def prepare_quick_dataset(X, y):

    print_section("PREPARING QUICK TRAINING DATASET")

    sample_size = min(100000, len(y))

    if sample_size == len(y):

        return X, y

    indices, _ = train_test_split(

        np.arange(len(y)),

        train_size=sample_size,

        stratify=y,

        random_state=RANDOM_STATE

    )

    X_sample = X[indices]

    y_sample = y[indices]

    if len(np.unique(y_sample)) != EXPECTED_CLASSES:

        raise ValueError(
            "Quick training sample is missing classes."
        )

    print(
        f"Quick training cases: {len(y_sample):,}"
    )

    return X_sample, y_sample


# ==========================================
# SPARSE FEATURE SCALING
# ==========================================

def fit_feature_scaler(X_train):

    print_section("3. FITTING FEATURE SCALER")

    # Scale AGE only.
    # Other evidence indicators remain binary.
    # No mean centering is applied.

    age_column = X_train[:, 0]

    age_scaler = StandardScaler(
        with_mean=False,
        with_std=True
    )

    age_scaler.fit(age_column)

    feature_scale = np.ones(
        X_train.shape[1],
        dtype=np.float32
    )

    feature_scale[0] = age_scaler.scale_[0]

    if not np.isfinite(feature_scale).all():

        raise ValueError(
            "Invalid feature scaling values."
        )

    if np.any(feature_scale <= 0):

        raise ValueError(
            "Feature scaling values must be positive."
        )

    print(
        f"AGE scaling factor: "
        f"{feature_scale[0]:.6f}"
    )

    print(
        "Binary evidence indicators remain unchanged."
    )

    print(
        "Scaler fitted using training data only."
    )

    return age_scaler, feature_scale


def transform_features(X, feature_scale):

    """
    Preserve the sparse matrix representation.

    This transformation must also be used
    during future Flask inference.
    """

    X = X.tocsr().astype(
        np.float32,
        copy=True
    )

    if X.shape[1] != len(feature_scale):

        raise ValueError(
            "Feature scaling dimension mismatch."
        )

    # Divide each stored value by its
    # corresponding feature scaling factor.

    X.data /= feature_scale[X.indices]

    if not np.isfinite(X.data).all():

        raise ValueError(
            "Non-finite values after scaling."
        )

    return X


# ==========================================
# MODEL PARAMETERS
# ==========================================

def get_model_parameters(args, weighted):

    max_iter = args.max_iter

    if max_iter is None:

        max_iter = 50 if args.quick else 200

    return {

        "solver": "saga",

        "C": args.c,

        "tol": 0.001,

        "max_iter": max_iter,

        "fit_intercept": True,

        "class_weight": (
            "balanced" if weighted else None
        ),

        "random_state": RANDOM_STATE,

        "verbose": 1,

        "warm_start": False

    }

    # Default regularisation is L2.
    # SAGA uses multinomial classification
    # for this multiclass problem.
    #
    # Avoid deprecated multi_class arguments
    # for newer scikit-learn versions.


# ==========================================
# TRAIN LOGISTIC REGRESSION
# ==========================================

def train_model(X_train, y_train, parameters):

    print_section("4. TRAINING LOGISTIC REGRESSION")

    model = LogisticRegression(
        **parameters
    )

    print(
        f"Solver: {parameters['solver']}"
    )

    print(
        f"Maximum iterations: "
        f"{parameters['max_iter']}"
    )

    print(
        f"Class weighting: "
        f"{parameters['class_weight']}"
    )

    print(
        f"Training cases: {len(y_train):,}"
    )

    start_time = time.time()

    with warnings.catch_warnings(
        record=True
    ) as captured_warnings:

        warnings.simplefilter(
            "always",
            ConvergenceWarning
        )

        model.fit(
            X_train,
            y_train
        )

    training_time = (
        time.time() - start_time
    )

    convergence_messages = [

        str(item.message)

        for item in captured_warnings

        if issubclass(
            item.category,
            ConvergenceWarning
        )

    ]

    # Do not silently discard other warnings.

    for item in captured_warnings:

        if not issubclass(
            item.category,
            ConvergenceWarning
        ):

            warnings.warn(
                item.message,
                item.category
            )

    iterations = int(
        np.max(model.n_iter_)
    )

    converged = (

        not convergence_messages

        and iterations < parameters["max_iter"]

    )

    convergence = {

        "converged": bool(converged),

        "iterations_completed": iterations,

        "maximum_iterations": parameters[
            "max_iter"
        ],

        "warnings": convergence_messages

    }

    print_section("TRAINING COMPLETED")

    print(
        f"Iterations completed: {iterations}"
    )

    print(
        f"Convergence achieved: {converged}"
    )

    print(
        f"Training duration: "
        f"{format_duration(training_time)}"
    )

    if not converged:

        print(
            "\n[WARNING] Solver convergence "
            "was not confirmed."
        )

        print(
            "Review the results and consider "
            "increasing --max-iter."
        )

    for message in convergence_messages:

        print(f"[WARNING] {message}")

    return model, training_time, convergence


# ==========================================
# BATCH PREDICTION
# ==========================================

def predict_in_batches(model, X):

    total_rows = X.shape[0]

    probabilities = np.empty(

        (
            total_rows,
            len(model.classes_)
        ),

        dtype=np.float32

    )

    for start in range(
        0,
        total_rows,
        PREDICTION_BATCH_SIZE
    ):

        end = min(

            start + PREDICTION_BATCH_SIZE,

            total_rows

        )

        probabilities[start:end] = (
            model.predict_proba(
                X[start:end]
            )
        )

        print(
            f"Predicted {end:,}/{total_rows:,} cases",
            end="\r",
            flush=True
        )

    print()

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Invalid prediction probabilities."
        )

    if not np.allclose(

        probabilities.sum(axis=1),

        1.0,

        atol=1e-5

    ):

        raise ValueError(
            "Prediction probabilities do not sum to one."
        )

    predictions = model.classes_[

        np.argmax(
            probabilities,
            axis=1
        )

    ]

    return predictions, probabilities


# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate_model(
    model,
    X_val,
    y_val,
    disease_names
):

    print_section("5. EVALUATING MODEL")

    start_time = time.time()

    y_pred, probabilities = predict_in_batches(
        model,
        X_val
    )

    class_ids = np.arange(EXPECTED_CLASSES)

    metrics = {

        "accuracy": float(
            accuracy_score(y_val, y_pred)
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(y_val, y_pred)
        ),

        "macro_precision": float(
            precision_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_recall": float(
            recall_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "macro_f1": float(
            f1_score(
                y_val,
                y_pred,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_precision": float(
            precision_score(
                y_val,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "weighted_recall": float(
            recall_score(
                y_val,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_val,
                y_pred,
                average="weighted",
                zero_division=0
            )
        ),

        "top_3_accuracy": float(
            top_k_accuracy_score(
                y_val,
                probabilities,
                k=3,
                labels=class_ids
            )
        ),

        "top_5_accuracy": float(
            top_k_accuracy_score(
                y_val,
                probabilities,
                k=5,
                labels=class_ids
            )
        ),

        "log_loss": float(
            log_loss(
                y_val,
                probabilities,
                labels=class_ids
            )
        ),

        "correct_predictions": int(
            np.sum(y_pred == y_val)
        ),

        "incorrect_predictions": int(
            np.sum(y_pred != y_val)
        ),

        "validation_cases": int(len(y_val))

    }

    report = classification_report(

        y_val,

        y_pred,

        labels=class_ids,

        target_names=disease_names,

        output_dict=True,

        zero_division=0

    )

    matrix = confusion_matrix(

        y_val,

        y_pred,

        labels=class_ids

    )

    metrics["evaluation_time_seconds"] = (
        time.time() - start_time
    )

    for name, value in metrics.items():

        if name in [

            "validation_cases",

            "correct_predictions",

            "incorrect_predictions"

        ]:

            print(f"{name}: {value:,}")

        else:

            print(f"{name}: {value:.6f}")

    return metrics, report, matrix, probabilities


# ==========================================
# VALIDATION PERFORMANCE CHART
# ==========================================

def plot_metrics(metrics, output_dir):

    selected = {

        "Accuracy": metrics["accuracy"],

        "Balanced accuracy": metrics[
            "balanced_accuracy"
        ],

        "Macro precision": metrics[
            "macro_precision"
        ],

        "Macro recall": metrics["macro_recall"],

        "Macro F1": metrics["macro_f1"],

        "Weighted F1": metrics["weighted_f1"],

        "Top-3 accuracy": metrics[
            "top_3_accuracy"
        ],

        "Top-5 accuracy": metrics[
            "top_5_accuracy"
        ]

    }

    names = list(selected.keys())

    values = np.array(
        list(selected.values())
    ) * 100

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    bars = ax.barh(
        names,
        values,
        color=PRIMARY_COLOR
    )

    ax.invert_yaxis()

    ax.set_xlim(0, 110)

    ax.set_xlabel("Score (%)")

    ax.set_title(
        "Logistic Regression - Validation Performance",
        fontsize=15,
        fontweight="bold"
    )

    for bar, value in zip(bars, values):

        ax.text(

            value + 1,

            bar.get_y() + bar.get_height() / 2,

            f"{value:.2f}%",

            va="center"

        )

    ax.grid(axis="x", alpha=0.2)

    save_figure(
        fig,
        output_dir / "validation_performance.png"
    )


# ==========================================
# CONFUSION MATRIX
# ==========================================

def plot_confusion_matrix(
    matrix,
    disease_names,
    output_dir
):

    row_totals = matrix.sum(
        axis=1,
        keepdims=True
    )

    normalized = np.divide(

        matrix,

        row_totals,

        out=np.zeros_like(
            matrix,
            dtype=float
        ),

        where=row_totals != 0

    )

    fig, ax = plt.subplots(
        figsize=(21, 18)
    )

    sns.heatmap(

        normalized,

        cmap="YlGnBu",

        vmin=0,

        vmax=1,

        xticklabels=disease_names,

        yticklabels=disease_names,

        ax=ax

    )

    ax.set_xlabel("Predicted disease")

    ax.set_ylabel("Actual disease")

    ax.set_title(

        "Logistic Regression - Normalized Confusion Matrix",

        fontsize=17,

        fontweight="bold"

    )

    ax.tick_params(
        axis="x",
        labelrotation=90,
        labelsize=8
    )

    ax.tick_params(
        axis="y",
        labelrotation=0,
        labelsize=8
    )

    save_figure(

        fig,

        output_dir / "confusion_matrix.png"

    )

    pd.DataFrame(

        matrix,

        index=disease_names,

        columns=disease_names

    ).to_csv(

        output_dir / "confusion_matrix.csv"

    )


# ==========================================
# FEATURE COEFFICIENT ANALYSIS
# ==========================================

def generate_feature_analysis(

    model,

    feature_names,

    disease_names,

    output_dir

):

    print_section("ANALYSING FEATURE COEFFICIENTS")

    coefficients = model.coef_

    # Multinomial coefficients are relative
    # across disease classes.
    # Center across classes for a descriptive
    # comparison of coefficient magnitudes.

    centered = coefficients - coefficients.mean(
        axis=0,
        keepdims=True
    )

    mean_absolute = np.mean(

        np.abs(centered),

        axis=0

    )

    maximum_absolute = np.max(

        np.abs(centered),

        axis=0

    )

    importance = pd.DataFrame({

        "feature": feature_names,

        "mean_absolute_coefficient": mean_absolute,

        "max_absolute_coefficient": maximum_absolute

    }).sort_values(

        "mean_absolute_coefficient",

        ascending=False

    )

    importance.to_csv(

        output_dir / "feature_importance.csv",

        index=False

    )

    coefficient_frame = pd.DataFrame(

        coefficients,

        index=disease_names,

        columns=feature_names

    )

    coefficient_frame.index.name = "disease"

    coefficient_frame.to_csv(

        output_dir / "disease_feature_coefficients.csv"

    )

    top_features = importance.head(25)

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    ax.barh(

        top_features["feature"],

        top_features["mean_absolute_coefficient"],

        color=PRIMARY_COLOR

    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Mean absolute centered coefficient"
    )

    ax.set_title(

        "Logistic Regression - Top 25 Features",

        fontsize=15,

        fontweight="bold"

    )

    save_figure(

        fig,

        output_dir / "feature_importance.png"

    )

    # Save disease-specific positive and
    # negative coefficients.

    rows = []

    for class_id, disease in enumerate(
        disease_names
    ):

        class_coefficients = centered[class_id]

        positive_indices = np.argsort(
            class_coefficients
        )[::-1][:10]

        negative_indices = np.argsort(
            class_coefficients
        )[:10]

        for index in positive_indices:

            if class_coefficients[index] <= 0:

                continue

            rows.append({

                "disease": disease,

                "feature": feature_names[index],

                "coefficient": float(
                    class_coefficients[index]
                ),

                "direction": "positive"

            })

        for index in negative_indices:

            if class_coefficients[index] >= 0:

                continue

            rows.append({

                "disease": disease,

                "feature": feature_names[index],

                "coefficient": float(
                    class_coefficients[index]
                ),

                "direction": "negative"

            })

    pd.DataFrame(rows).to_csv(

        output_dir / "disease_top_features.csv",

        index=False

    )


# ==========================================
# DISEASE-WISE PERFORMANCE
# ==========================================

def plot_disease_performance(

    report,

    disease_names,

    output_dir

):

    rows = []

    for disease in disease_names:

        result = report[disease]

        rows.append({

            "disease": disease,

            "precision": result["precision"],

            "recall": result["recall"],

            "f1_score": result["f1-score"],

            "support": int(result["support"])

        })

    frame = pd.DataFrame(rows)

    frame.to_csv(

        output_dir / "disease_performance.csv",

        index=False

    )

    frame = frame.sort_values(

        "f1_score",

        ascending=False

    )

    fig, ax = plt.subplots(
        figsize=(13, 17)
    )

    ax.barh(

        frame["disease"],

        frame["f1_score"] * 100,

        color=PRIMARY_COLOR

    )

    ax.invert_yaxis()

    ax.set_xlim(0, 100)

    ax.set_xlabel("F1-score (%)")

    ax.set_title(

        "Logistic Regression - Disease-wise Performance",

        fontsize=16,

        fontweight="bold"

    )

    save_figure(

        fig,

        output_dir / "disease_performance.png"

    )


# ==========================================
# CONVERGENCE REPORT
# ==========================================

def generate_convergence_chart(

    convergence,

    output_dir

):

    completed = convergence[
        "iterations_completed"
    ]

    maximum = convergence[
        "maximum_iterations"
    ]

    fig, ax = plt.subplots(
        figsize=(10, 3)
    )

    ax.barh(

        ["Solver iterations"],

        [maximum],

        color="#d9efea"

    )

    ax.barh(

        ["Solver iterations"],

        [completed],

        color=PRIMARY_COLOR

    )

    ax.set_xlim(
        0,
        maximum * 1.15
    )

    ax.set_xlabel("Iterations")

    status = (

        "Converged"

        if convergence["converged"]

        else "Convergence not confirmed"

    )

    ax.set_title(

        f"Logistic Regression - {status}",

        fontsize=14,

        fontweight="bold"

    )

    ax.text(

        completed,

        0,

        f" {completed}/{maximum}",

        va="center"

    )

    save_figure(

        fig,

        output_dir / "convergence_status.png"

    )


# ==========================================
# SAVE MODEL AND REPORTS
# ==========================================

def save_results(

    model,

    age_scaler,

    feature_scale,

    feature_names,

    disease_names,

    parameters,

    metrics,

    report,

    matrix,

    probabilities,

    y_val,

    training_cases,

    training_time,

    convergence,

    run_name,

    quick,

    weighted

):

    print_section("6. SAVING MODEL AND REPORTS")

    output_dir = REPORT_DIR / run_name

    output_dir.mkdir(

        parents=True,

        exist_ok=True

    )

    model_path = MODEL_DIR / (

        f"logistic_regression_{run_name}.joblib"

    )

    metadata_path = MODEL_DIR / (

        f"logistic_regression_{run_name}_metadata.json"

    )

    # Store model and preprocessing together.

    bundle = {

        "model": model,

        "model_type": "LogisticRegression",

        "age_scaler": age_scaler,

        "feature_scale": feature_scale,

        "scaling_method": "age_only_no_centering",

        "feature_names": feature_names,

        "disease_names": disease_names,

        "classes": model.classes_,

        "feature_count": len(feature_names),

        "quick_mode": quick,

        "weighted": weighted,

        "converged": convergence["converged"],

        "sklearn_version": sklearn.__version__,

        "created_at": datetime.now().isoformat()

    }

    joblib.dump(

        bundle,

        model_path,

        compress=3

    )

    metadata = {

        "project": "ArogyaMitra AI",

        "model_type": "LogisticRegression",

        "model_file": model_path.name,

        "feature_count": len(feature_names),

        "disease_classes": len(disease_names),

        "feature_names": feature_names,

        "disease_names": disease_names,

        "class_ids": model.classes_.tolist(),

        "input_format": "CSR",

        "scaling_method": "age_only_no_centering",

        "age_scale": float(feature_scale[0]),

        "feature_scale": feature_scale.tolist(),

        "quick_mode": quick,

        "weighted": weighted,

        "convergence": convergence,

        "sklearn_version": sklearn.__version__,

        "created_at": datetime.now().isoformat()

    }

    save_json(
        metadata,
        metadata_path
    )

    save_json(

        parameters,

        output_dir / "model_parameters.json"

    )

    save_json(

        metrics,

        output_dir / "validation_metrics.json"

    )

    save_json(

        report,

        output_dir / "classification_report.json"

    )

    save_json(

        convergence,

        output_dir / "convergence_report.json"

    )

    pd.DataFrame(report).transpose().to_csv(

        output_dir / "classification_report.csv"

    )

    np.save(

        output_dir / "validation_probabilities.npy",

        probabilities,

        allow_pickle=False

    )

    np.save(

        output_dir / "validation_labels.npy",

        y_val,

        allow_pickle=False

    )

    plot_metrics(
        metrics,
        output_dir
    )

    plot_confusion_matrix(

        matrix,

        disease_names,

        output_dir

    )

    generate_feature_analysis(

        model,

        feature_names,

        disease_names,

        output_dir

    )

    plot_disease_performance(

        report,

        disease_names,

        output_dir

    )

    generate_convergence_chart(

        convergence,

        output_dir

    )

    summary = {

        "project": "ArogyaMitra AI",

        "dataset": "DDXPlus",

        "model": "Logistic Regression",

        "run_name": run_name,

        "status": "completed",

        "quick_mode": quick,

        "weighted": weighted,

        "training_cases": int(training_cases),

        "validation_cases": int(len(y_val)),

        "feature_count": len(feature_names),

        "disease_classes": len(disease_names),

        "validation_dataset": "overlap_controlled",

        "test_dataset_used": False,

        "scaling_method": "age_only_no_centering",

        "age_scale": float(feature_scale[0]),

        "convergence": convergence,

        "training_time_seconds": training_time,

        "training_duration": format_duration(
            training_time
        ),

        "model_path": str(model_path),

        "model_size_mib": (
            model_path.stat().st_size / 1024 ** 2
        ),

        "python_version": platform.python_version(),

        "sklearn_version": sklearn.__version__,

        "parameters": parameters,

        "metrics": metrics,

        "limitation": (

            "Academic model trained on simulated "

            "patient cases. Not clinically validated. "

            "Probabilities are not calibrated."

        )

    }

    save_json(

        summary,

        output_dir / "training_summary.json"

    )

    print(f"Model saved: {model_path}")

    print(f"Metadata saved: {metadata_path}")

    print(f"Reports saved: {output_dir}")

    return summary


# ==========================================
# MODEL COMPARISON
# ==========================================

def generate_comparison(quick):

    rows = []

    prefix = "quick_" if quick else ""

    for name in ["weighted", "unweighted"]:

        path = (

            REPORT_DIR

            / f"{prefix}{name}"

            / "training_summary.json"

        )

        if not path.is_file():

            continue

        summary = load_json(path)

        if summary.get("status") != "completed":

            continue

        metrics = summary["metrics"]

        convergence = summary["convergence"]

        rows.append({

            "model": summary["run_name"],

            "accuracy": metrics["accuracy"],

            "balanced_accuracy": metrics[
                "balanced_accuracy"
            ],

            "macro_f1": metrics["macro_f1"],

            "weighted_f1": metrics["weighted_f1"],

            "top_3_accuracy": metrics[
                "top_3_accuracy"
            ],

            "log_loss": metrics["log_loss"],

            "converged": convergence["converged"],

            "iterations": convergence[
                "iterations_completed"
            ],

            "training_time_seconds": summary[
                "training_time_seconds"
            ]

        })

    if not rows:

        return

    comparison = pd.DataFrame(rows)

    comparison = comparison.sort_values(

        "macro_f1",

        ascending=False

    )

    filename = (

        "quick_model_comparison.csv"

        if quick

        else "model_comparison.csv"

    )

    comparison.to_csv(

        REPORT_DIR / filename,

        index=False

    )

    print_section(
        "LOGISTIC REGRESSION MODEL COMPARISON"
    )

    print(
        comparison.to_string(index=False)
    )


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    args = parse_arguments()

    start_time = time.time()

    print_section(

        "AROGYAMITRA AI - LOGISTIC REGRESSION TRAINING"

    )

    print(
        f"Python version: {platform.python_version()}"
    )

    print(
        f"Scikit-learn version: {sklearn.__version__}"
    )

    print(f"Quick mode: {args.quick}")

    verify_files()

    (

        X_train,

        y_train,

        X_val,

        y_val,

        feature_names,

        disease_names

    ) = load_datasets()

    if args.quick:

        X_train, y_train = prepare_quick_dataset(

            X_train,

            y_train

        )

    age_scaler, feature_scale = fit_feature_scaler(
        X_train
    )

    X_train = transform_features(

        X_train,

        feature_scale

    )

    X_val = transform_features(

        X_val,

        feature_scale

    )

    gc.collect()

    print(
        f"Scaled training shape: {X_train.shape}"
    )

    print(
        f"Scaled validation shape: {X_val.shape}"
    )

    if args.unweighted_only:

        configurations = [

            ("unweighted", False)

        ]

    elif args.compare_unweighted:

        configurations = [

            ("weighted", True),

            ("unweighted", False)

        ]

    else:

        configurations = [

            ("weighted", True)

        ]

    for name, weighted in configurations:

        run_name = (

            f"quick_{name}"

            if args.quick

            else name

        )

        print_section(

            f"STARTING MODEL: {run_name.upper()}"

        )

        summary_path = (

            REPORT_DIR

            / run_name

            / "training_summary.json"

        )

        # Remove the previous completion marker
        # before retraining.

        summary_path.unlink(
            missing_ok=True
        )

        parameters = get_model_parameters(

            args,

            weighted

        )

        (

            model,

            training_time,

            convergence

        ) = train_model(

            X_train,

            y_train,

            parameters

        )

        (

            metrics,

            report,

            matrix,

            probabilities

        ) = evaluate_model(

            model,

            X_val,

            y_val,

            disease_names

        )

        save_results(

            model,

            age_scaler,

            feature_scale,

            feature_names,

            disease_names,

            parameters,

            metrics,

            report,

            matrix,

            probabilities,

            y_val,

            len(y_train),

            training_time,

            convergence,

            run_name,

            args.quick,

            weighted

        )

        del model

        del probabilities

        gc.collect()

    generate_comparison(args.quick)

    print_section(

        "LOGISTIC REGRESSION TRAINING COMPLETED"

    )

    print(

        f"Total execution time: "

        f"{format_duration(time.time() - start_time)}"

    )

    print(

        "Test dataset remains reserved "

        "for final evaluation."

    )


if __name__ == "__main__":

    main()
