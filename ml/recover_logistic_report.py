
import json
from pathlib import Path

import joblib
import numpy as np

from train_logistic_regression import generate_comparison


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "trained_models"
    / "logistic_regression_weighted.joblib"
)

REPORT_DIR = (
    BASE_DIR
    / "reports"
    / "logistic_regression"
    / "weighted"
)

PROCESSED_DIR = (
    BASE_DIR
    / "datasets"
    / "processed"
)


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:

        return json.load(file)


def main():

    print("=" * 65)

    print("AROGYAMITRA AI - LOGISTIC REPORT RECOVERY")

    print("=" * 65)

    summary_path = REPORT_DIR / "training_summary.json"

    if summary_path.exists():

        print("Training summary already exists.")

        generate_comparison(quick=False)

        return

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]

    metrics = load_json(
        REPORT_DIR / "validation_metrics.json"
    )

    convergence = load_json(
        REPORT_DIR / "convergence_report.json"
    )

    parameters = load_json(
        REPORT_DIR / "model_parameters.json"
    )

    labels = np.load(
        REPORT_DIR / "validation_labels.npy",
        allow_pickle=False
    )

    probabilities = np.load(
        REPORT_DIR / "validation_probabilities.npy",
        allow_pickle=False
    )

    y_train = np.load(
        PROCESSED_DIR / "y_train.npy",
        allow_pickle=False
    )

    assert bundle["quick_mode"] is False

    assert bundle["weighted"] is True

    assert bundle["converged"] is True

    assert convergence["converged"] is True

    assert model.n_features_in_ == 990

    assert len(model.classes_) == 49

    assert probabilities.shape == (len(labels), 49)

    assert len(labels) == metrics["validation_cases"]

    assert np.isfinite(probabilities).all()

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-5
    )

    predictions = model.classes_[
        np.argmax(probabilities, axis=1)
    ]

    recovered_accuracy = float(
        np.mean(predictions == labels)
    )

    assert np.isclose(
        recovered_accuracy,
        metrics["accuracy"],
        atol=1e-10,
        rtol=0
    )

    summary = {

        "project": "ArogyaMitra AI",

        "dataset": "DDXPlus",

        "model": "Logistic Regression",

        "run_name": "weighted",

        "status": "completed",

        "report_recovered": True,

        "quick_mode": False,

        "weighted": True,

        "training_cases": int(len(y_train)),

        "validation_cases": int(len(labels)),

        "feature_count": int(model.n_features_in_),

        "disease_classes": len(model.classes_),

        "validation_dataset": "overlap_controlled",

        "test_dataset_used": False,

        "scaling_method": bundle["scaling_method"],

        "age_scale": float(bundle["feature_scale"][0]),

        "convergence": convergence,

        "training_time_seconds": None,

        "training_duration": "Unavailable",

        "model_path": str(MODEL_PATH),

        "model_size_mib": (
            MODEL_PATH.stat().st_size / 1024 ** 2
        ),

        "python_version": None,

        "sklearn_version": bundle["sklearn_version"],

        "parameters": parameters,

        "metrics": metrics,

        "recovery_note": (
            "Summary reconstructed from the existing "
            "model and validation reports without "
            "retraining. Training duration and original "
            "Python version were not available."
        ),

        "limitation": (
            "Academic model trained on simulated "
            "patient cases. Not clinically validated. "
            "Probabilities are not calibrated."
        )

    }

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nModel verification: PASSED")

    print("Probability verification: PASSED")

    print("Accuracy verification: PASSED")

    print("Convergence verification: PASSED")

    print(f"\nSummary recovered: {summary_path}")

    generate_comparison(quick=False)

    print("\nREPORT RECOVERY COMPLETED")

    print("No model retraining performed.")


if __name__ == "__main__":

    main()
