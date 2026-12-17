
import argparse
import json
import time
import platform

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import xgboost as xgb

from scipy.sparse import (
    load_npz,
    csr_matrix,
    hstack
)

from sklearn.model_selection import train_test_split

from sklearn.utils.class_weight import (
    compute_sample_weight
)

# Reuse the existing Random Forest utilities.

from train_random_forest import (
    format_duration,
    print_section,
    evaluate_model,
    plot_metrics,
    plot_confusion_matrix,
    generate_feature_importance,
    plot_disease_performance
)


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = BASE_DIR / "datasets" / "processed"

CONTROLLED_DIR = PROCESSED_DIR / "overlap_controlled"

MODEL_DIR = BASE_DIR / "trained_models"

REPORT_DIR = BASE_DIR / "reports" / "xgboost"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

EXPECTED_FEATURES = 990

EXPECTED_CLASSES = 49

PRIMARY_COLOR = "#168779"

SECONDARY_COLOR = "#103e43"


# ==========================================
# JSON UTILITIES
# ==========================================

def load_json(path):

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def save_json(data, path):

    with open(
        path,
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
# COMMAND LINE ARGUMENTS
# ==========================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="ArogyaMitra AI XGBoost Training"
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run preliminary training."
    )

    parser.add_argument(
        "--compare-unweighted",
        action="store_true",
        help="Train weighted and unweighted models."
    )

    parser.add_argument(
        "--unweighted-only",
        action="store_true",
        help="Train only the unweighted model."
    )

    parser.add_argument(
        "--jobs",
        type=int,
        default=4
    )

    parser.add_argument(
        "--rounds",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.jobs < 1:

        parser.error("--jobs must be at least 1.")

    if args.rounds is not None and args.rounds < 1:

        parser.error("--rounds must be at least 1.")

    if (
        args.compare_unweighted
        and args.unweighted_only
    ):

        parser.error(
            "Choose only one comparison option."
        )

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

    summary = load_json(
        PROCESSED_DIR / "preprocessing_summary.json"
    )

    if summary.get("status") != "completed":

        raise ValueError(
            "Preprocessing is incomplete."
        )

    overlap_summary = load_json(
        CONTROLLED_DIR / "overlap_summary.json"
    )

    if overlap_summary["validation"]["missing_class_ids"]:

        raise ValueError(
            "Validation dataset is missing classes."
        )


# ==========================================
# SPARSE FEATURE HANDLING
# ==========================================

def prepare_xgboost_matrix(X):

    """
    Preserve the sparse evidence representation.

    Explicitly store AGE for every patient,
    including patients whose age is zero.

    This transformation must also be applied
    during future XGBoost inference.
    """

    X = X.tocsr().astype(
        np.float32,
        copy=False
    )

    X.sum_duplicates()

    X.eliminate_zeros()

    X.sort_indices()

    rows = X.shape[0]

    age_values = np.asarray(
        X[:, 0].toarray(),
        dtype=np.float32
    ).ravel()

    # Store one age value for every row,
    # including explicit zeros.

    age_column = csr_matrix(

        (
            age_values,

            np.zeros(
                rows,
                dtype=np.int32
            ),

            np.arange(
                rows + 1,
                dtype=np.int32
            )
        ),

        shape=(rows, 1)

    )

    remaining_features = X[:, 1:]

    result = hstack(

        [
            age_column,
            remaining_features
        ],

        format="csr",

        dtype=np.float32

    )

    result.sort_indices()

    # Verify that AGE is explicitly present
    # as the first stored feature in every row.

    if not np.all(
        result.indices[result.indptr[:-1]] == 0
    ):

        raise ValueError(
            "Explicit age encoding failed."
        )

    return result


# ==========================================
# LOAD DATASETS
# ==========================================

def load_datasets():

    print_section("2. LOADING DATASETS")

    X_train = load_npz(
        PROCESSED_DIR / "X_train.npz"
    ).tocsr()

    y_train = np.load(

        PROCESSED_DIR / "y_train.npy",

        allow_pickle=False

    )

    X_val = load_npz(
        CONTROLLED_DIR / "X_validation.npz"
    ).tocsr()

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

    class_ids = np.arange(
        EXPECTED_CLASSES
    )

    disease_names = [

        disease_mapping["id_to_disease"][
            str(class_id)
        ]

        for class_id in class_ids

    ]

    if len(feature_names) != EXPECTED_FEATURES:

        raise ValueError(
            "Incorrect feature mapping size."
        )

    if feature_names[0] != "AGE":

        raise ValueError(
            "AGE must be the first feature."
        )

    if len(set(feature_names)) != len(feature_names):

        raise ValueError(
            "Duplicate feature names."
        )

    for name, X, y in [

        ("Training", X_train, y_train),

        ("Validation", X_val, y_val)

    ]:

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
                f"{name}: Invalid disease labels."
            )

        print(f"\n{name} dataset:")

        print(f"Feature shape: {X.shape}")

        print(f"Label shape: {y.shape}")

        print(f"Non-zero values: {X.nnz:,}")

    return (

        X_train,

        y_train,

        X_val,

        y_val,

        feature_names,

        disease_names

    )


# ==========================================
# QUICK TRAINING SAMPLE
# ==========================================

def prepare_quick_dataset(X, y):

    print_section("PREPARING QUICK DATASET")

    sample_size = min(
        100000,
        len(y)
    )

    if sample_size == len(y):

        return X, y

    selected_indices, _ = train_test_split(

        np.arange(len(y)),

        train_size=sample_size,

        stratify=y,

        random_state=RANDOM_STATE

    )

    X_sample = X[selected_indices]

    y_sample = y[selected_indices]

    print(
        f"Quick training pool: "
        f"{len(y_sample):,} cases"
    )

    return X_sample, y_sample


# ==========================================
# EARLY STOPPING DATASET
# ==========================================

def prepare_training_split(X, y):

    print_section("3. PREPARING EARLY STOPPING SPLIT")

    fit_indices, stop_indices = train_test_split(

        np.arange(len(y)),

        test_size=0.10,

        stratify=y,

        random_state=RANDOM_STATE

    )

    X_fit = X[fit_indices]

    y_fit = y[fit_indices]

    X_stop = X[stop_indices]

    y_stop = y[stop_indices]

    expected = np.arange(
        EXPECTED_CLASSES
    )

    if not np.array_equal(
        np.unique(y_fit),
        expected
    ):

        raise ValueError(
            "Training split is missing classes."
        )

    if not np.array_equal(
        np.unique(y_stop),
        expected
    ):

        raise ValueError(
            "Early stopping split is missing classes."
        )

    print(f"Model fitting cases: {len(y_fit):,}")

    print(f"Early stopping cases: {len(y_stop):,}")

    print(
        "Preparing XGBoost sparse representation..."
    )

    X_fit = prepare_xgboost_matrix(X_fit)

    X_stop = prepare_xgboost_matrix(X_stop)

    return (

        X_fit,

        y_fit,

        X_stop,

        y_stop

    )


# ==========================================
# MODEL PARAMETERS
# ==========================================

def get_parameters(args):

    rounds = args.rounds

    if rounds is None:

        rounds = 30 if args.quick else 200

    return {

        "objective": "multi:softprob",

        "num_class": EXPECTED_CLASSES,

        "n_estimators": rounds,

        "learning_rate": 0.1,

        "max_depth": 4 if args.quick else 6,

        "min_child_weight": 5,

        "subsample": 0.8,

        "colsample_bytree": 0.8,

        "reg_alpha": 0.1,

        "reg_lambda": 1.0,

        "gamma": 0.0,

        "max_bin": 128,

        "tree_method": "hist",

        "device": "cpu",

        "eval_metric": "mlogloss",

        "early_stopping_rounds": (
            5 if args.quick else 20
        ),

        "random_state": RANDOM_STATE,

        "n_jobs": args.jobs,

        "missing": np.nan,

        "verbosity": 1

    }


# ==========================================
# SAMPLE WEIGHT CALCULATION
# ==========================================

def calculate_weights(y):

    print_section("CALCULATING CLASS SAMPLE WEIGHTS")

    weights = compute_sample_weight(

        class_weight="balanced",

        y=y

    ).astype(np.float32)

    print(
        f"Minimum weight: {weights.min():.6f}"
    )

    print(
        f"Maximum weight: {weights.max():.6f}"
    )

    print(
        f"Average weight: {weights.mean():.6f}"
    )

    return weights


# ==========================================
# TRAIN XGBOOST MODEL
# ==========================================

def train_model(

    X_fit,

    y_fit,

    X_stop,

    y_stop,

    parameters,

    weighted

):

    print_section("4. TRAINING XGBOOST MODEL")

    model = xgb.XGBClassifier(
        **parameters
    )

    sample_weights = (

        calculate_weights(y_fit)

        if weighted

        else None

    )

    print(f"Weighted model: {weighted}")

    print(
        f"Maximum rounds: "
        f"{parameters['n_estimators']}"
    )

    start_time = time.time()

    model.fit(

        X_fit,

        y_fit,

        sample_weight=sample_weights,

        eval_set=[

            (X_stop, y_stop)

        ],

        verbose=5

    )

    training_time = (
        time.time() - start_time
    )

    history = model.evals_result()

    best_iteration = int(
        model.best_iteration
    )

    best_score = float(
        model.best_score
    )

    print_section("XGBOOST TRAINING COMPLETED")

    print(
        f"Best boosting round: "
        f"{best_iteration + 1}"
    )

    print(
        f"Best early stopping log loss: "
        f"{best_score:.6f}"
    )

    print(
        f"Training duration: "
        f"{format_duration(training_time)}"
    )

    return (

        model,

        training_time,

        history

    )


# ==========================================
# LEARNING CURVE
# ==========================================

def plot_learning_curve(
    history,
    best_iteration,
    output_dir
):

    losses = history[
        "validation_0"
    ]["mlogloss"]

    rounds = np.arange(
        1,
        len(losses) + 1
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.plot(

        rounds,

        losses,

        color=PRIMARY_COLOR,

        linewidth=2,

        label="Early stopping log loss"

    )

    ax.axvline(

        best_iteration + 1,

        color="#dc3545",

        linestyle="--",

        label="Best boosting round"

    )

    ax.set_xlabel("Boosting round")

    ax.set_ylabel("Multiclass log loss")

    ax.set_title(

        "XGBoost - Learning Curve",

        fontsize=16,

        fontweight="bold"

    )

    ax.legend()

    ax.grid(alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        output_dir / "learning_curve.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)

    pd.DataFrame({

        "round": rounds,

        "early_stopping_log_loss": losses

    }).to_csv(

        output_dir / "learning_curve.csv",

        index=False

    )


# ==========================================
# UPDATE REUSED CHART TITLES
# ==========================================

def generate_xgboost_charts(

    model,

    metrics,

    report,

    matrix,

    feature_names,

    disease_names,

    output_dir

):

    """
    Generate XGBoost-specific performance charts.
    """

    # Validation performance

    selected_metrics = {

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

    names = list(selected_metrics.keys())

    values = np.array(
        list(selected_metrics.values())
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

        "XGBoost - Validation Performance",

        fontweight="bold",

        fontsize=15

    )

    for bar, value in zip(bars, values):

        ax.text(

            value + 1,

            bar.get_y() + bar.get_height() / 2,

            f"{value:.2f}%",

            va="center"

        )

    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    fig.savefig(

        output_dir / "validation_performance.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)

    # Confusion matrix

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

    image = ax.imshow(

        normalized,

        cmap="YlGnBu",

        vmin=0,

        vmax=1

    )

    ax.set_xticks(
        np.arange(len(disease_names))
    )

    ax.set_yticks(
        np.arange(len(disease_names))
    )

    ax.set_xticklabels(

        disease_names,

        rotation=90,

        fontsize=8

    )

    ax.set_yticklabels(

        disease_names,

        fontsize=8

    )

    ax.set_xlabel("Predicted disease")

    ax.set_ylabel("Actual disease")

    ax.set_title(

        "XGBoost - Normalized Confusion Matrix",

        fontsize=17,

        fontweight="bold"

    )

    fig.colorbar(

        image,

        ax=ax,

        label="Fraction of actual class"

    )

    fig.tight_layout()

    fig.savefig(

        output_dir / "confusion_matrix.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)

    pd.DataFrame(

        matrix,

        index=disease_names,

        columns=disease_names

    ).to_csv(

        output_dir / "confusion_matrix.csv"

    )

    # Feature importance using average gain

    booster = model.get_booster()

    # Exclude trees beyond the best iteration.

    selected_booster = booster[
        :model.best_iteration + 1
    ]

    gain_scores = selected_booster.get_score(
        importance_type="gain"
    )

    importance = pd.DataFrame({

        "feature": feature_names,

        "gain": [

            gain_scores.get(f"f{i}", 0.0)

            for i in range(len(feature_names))

        ]

    }).sort_values(

        "gain",

        ascending=False

    )

    importance.to_csv(

        output_dir / "feature_importance.csv",

        index=False

    )

    top_features = importance.head(25)

    fig, ax = plt.subplots(
        figsize=(12, 10)
    )

    ax.barh(

        top_features["feature"],

        top_features["gain"],

        color=PRIMARY_COLOR

    )

    ax.invert_yaxis()

    ax.set_xlabel("Average split gain")

    ax.set_title(

        "XGBoost - Top 25 Important Features",

        fontsize=15,

        fontweight="bold"

    )

    fig.tight_layout()

    fig.savefig(

        output_dir / "feature_importance.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)

    # Disease-wise performance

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

        "XGBoost - Disease-wise Performance",

        fontsize=16,

        fontweight="bold"

    )

    fig.tight_layout()

    fig.savefig(

        output_dir / "disease_performance.png",

        dpi=200,

        bbox_inches="tight"

    )

    plt.close(fig)


# ==========================================
# SAVE TRAINED MODEL AND REPORTS
# ==========================================

def save_results(

    model,

    parameters,

    metrics,

    report,

    matrix,

    probabilities,

    history,

    feature_names,

    disease_names,

    y_val,

    training_time,

    fitting_cases,

    stopping_cases,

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
        f"xgboost_{run_name}.ubj"
    )

    metadata_path = MODEL_DIR / (
        f"xgboost_{run_name}_metadata.json"
    )

    # Native XGBoost model format.

    model.save_model(str(model_path))

    metadata = {

        "project": "ArogyaMitra AI",

        "model_type": "XGBClassifier",

        "model_format": "UBJSON",

        "model_file": model_path.name,

        "feature_count": len(feature_names),

        "disease_classes": len(disease_names),

        "feature_names": feature_names,

        "disease_names": disease_names,

        "class_ids": model.classes_.tolist(),

        "best_iteration": int(
            model.best_iteration
        ),

        "input_format": "CSR",

        "explicit_age_encoding": True,

        "implicit_sparse_entries": "missing",

        "quick_mode": quick,

        "weighted": weighted,

        "xgboost_version": xgb.__version__,

        "created_at": datetime.now().isoformat()

    }

    save_json(
        metadata,
        metadata_path
    )

    # JSON does not support NaN as a standard value.

    serializable_parameters = parameters.copy()

    serializable_parameters["missing"] = "NaN"

    save_json(

        serializable_parameters,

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

        history,

        output_dir / "training_history.json"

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

    generate_xgboost_charts(

        model,

        metrics,

        report,

        matrix,

        feature_names,

        disease_names,

        output_dir

    )

    plot_learning_curve(

        history,

        model.best_iteration,

        output_dir

    )

    summary = {

        "project": "ArogyaMitra AI",

        "dataset": "DDXPlus",

        "model": "XGBoost",

        "run_name": run_name,

        "status": "completed",

        "quick_mode": quick,

        "weighted": weighted,

        "training_pool_cases": (
            fitting_cases + stopping_cases
        ),

        "model_fitting_cases": fitting_cases,

        "early_stopping_cases": stopping_cases,

        "validation_cases": len(y_val),

        "feature_count": len(feature_names),

        "disease_classes": len(disease_names),

        "validation_dataset": "overlap_controlled",

        "test_dataset_used": False,

        "best_iteration": int(
            model.best_iteration
        ),

        "best_boosting_round": int(
            model.best_iteration + 1
        ),

        "actual_boosting_rounds": int(

            model.get_booster().num_boosted_rounds()

        ),

        "best_early_stopping_log_loss": float(
            model.best_score
        ),

        "training_time_seconds": training_time,

        "training_duration": format_duration(
            training_time
        ),

        "model_path": str(model_path),

        "model_size_mib": (
            model_path.stat().st_size / 1024 ** 2
        ),

        "python_version": platform.python_version(),

        "xgboost_version": xgb.__version__,

        "parameters": serializable_parameters,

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

            "best_boosting_round": summary[
                "best_boosting_round"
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

    print_section("XGBOOST MODEL COMPARISON")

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
        "AROGYAMITRA AI - XGBOOST TRAINING"
    )

    print(f"XGBoost version: {xgb.__version__}")

    print(f"Quick mode: {args.quick}")

    print(f"Parallel workers: {args.jobs}")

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

    (

        X_fit,

        y_fit,

        X_stop,

        y_stop

    ) = prepare_training_split(

        X_train,

        y_train

    )

    del X_train
    del y_train

    X_val = prepare_xgboost_matrix(X_val)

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

        parameters = get_parameters(args)

        # Remove old completion marker before retraining.

        summary_path = (

            REPORT_DIR

            / run_name

            / "training_summary.json"

        )

        summary_path.unlink(missing_ok=True)

        (

            model,

            training_time,

            history

        ) = train_model(

            X_fit,

            y_fit,

            X_stop,

            y_stop,

            parameters,

            weighted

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

            parameters,

            metrics,

            report,

            matrix,

            probabilities,

            history,

            feature_names,

            disease_names,

            y_val,

            training_time,

            len(y_fit),

            len(y_stop),

            run_name,

            args.quick,

            weighted

        )

        del model

        del probabilities

    generate_comparison(args.quick)

    print_section(
        "XGBOOST TRAINING COMPLETED"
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
