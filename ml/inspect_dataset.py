
import ast
import json
import time

from pathlib import Path
from collections import Counter

import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "ddxplus"

REPORT_DIR = BASE_DIR / "reports" / "dataset_inspection"

CHART_DIR = REPORT_DIR / "charts"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHART_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 25000


DATASET_FILES = {

    "train": DATASET_DIR / "release_train_patients.csv",

    "validation": DATASET_DIR / "release_validate_patients.csv",

    "test": DATASET_DIR / "release_test_patients.csv"

}


EVIDENCE_FILE = DATASET_DIR / "release_evidences.json"

CONDITION_FILE = DATASET_DIR / "release_conditions.json"


EXPECTED_COLUMNS = [

    "AGE",

    "SEX",

    "PATHOLOGY",

    "EVIDENCES",

    "INITIAL_EVIDENCE",

    "DIFFERENTIAL_DIAGNOSIS"

]


# ==========================================
# TERMINAL UTILITIES
# ==========================================

def print_section(title):

    print("\n" + "=" * 75)

    print(title)

    print("=" * 75)


# ==========================================
# VERIFY DATASET FILES
# ==========================================

def verify_files():

    print_section("1. DATASET FILE VERIFICATION")

    required_files = [

        *DATASET_FILES.values(),

        EVIDENCE_FILE,

        CONDITION_FILE

    ]

    missing_files = []

    for file_path in required_files:

        if file_path.is_file():

            size_mb = file_path.stat().st_size / (1024 ** 2)

            print(
                f"[FOUND] {file_path.name} "
                f"({size_mb:,.2f} MB)"
            )

        else:

            print(f"[MISSING] {file_path.name}")

            missing_files.append(file_path.name)

    if missing_files:

        raise FileNotFoundError(
            "Required dataset files are missing: "
            + ", ".join(missing_files)
        )

    print("\nAll required dataset files are available.")


# ==========================================
# LOAD JSON METADATA
# ==========================================

def load_metadata():

    print_section("2. DATASET METADATA")

    with open(EVIDENCE_FILE, "r", encoding="utf-8") as file:

        evidences = json.load(file)

    with open(CONDITION_FILE, "r", encoding="utf-8") as file:

        conditions = json.load(file)

    print(f"Evidence definitions: {len(evidences)}")

    print(f"Condition definitions: {len(conditions)}")

    evidence_types = Counter()

    for evidence_id, evidence_data in evidences.items():

        evidence_type = evidence_data.get(
            "data_type",
            "Unknown"
        )

        evidence_types[str(evidence_type)] += 1

    print("\nEvidence type distribution:")

    for evidence_type, count in evidence_types.items():

        print(f"  {evidence_type}: {count}")

    print("\nSample evidence definitions:")

    for evidence_id, evidence_data in list(
        evidences.items()
    )[:5]:

        print(
            json.dumps(
                {
                    "id": evidence_id,
                    "definition": evidence_data
                },
                indent=2,
                ensure_ascii=False
            )
        )

    print("\nSample condition definitions:")

    for condition_id, condition_data in list(
        conditions.items()
    )[:5]:

        print(
            condition_id,
            "->",
            condition_data.get(
                "condition_name",
                condition_id
            )
        )

    metadata_report = {

        "total_evidence_definitions": len(evidences),

        "total_condition_definitions": len(conditions),

        "evidence_types": dict(evidence_types)

    }

    with open(
        REPORT_DIR / "metadata_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    return evidences, conditions


# ==========================================
# PARSE EVIDENCE LIST
# ==========================================

def parse_evidence_list(value):

    if pd.isna(value):

        return None

    try:

        parsed = ast.literal_eval(str(value))

        if isinstance(parsed, list):

            return parsed

    except (
        ValueError,
        SyntaxError,
        TypeError,
        RecursionError
    ):

        pass

    return None


# ==========================================
# INSPECT INDIVIDUAL DATASET SPLIT
# ==========================================

def inspect_split(split_name, file_path, evidences):

    print_section(
        f"3. INSPECTING {split_name.upper()} DATASET"
    )

    preview = pd.read_csv(
        file_path,
        nrows=5
    )

    print("\nDataset columns:")

    for column in preview.columns:

        print(f"  - {column}")

    missing_columns = [

        column

        for column in EXPECTED_COLUMNS

        if column not in preview.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing columns in {split_name}: "
            + ", ".join(missing_columns)
        )

    print("\nSample data:")

    print(
        preview[
            [
                "AGE",
                "SEX",
                "PATHOLOGY",
                "INITIAL_EVIDENCE"
            ]
        ].to_string(index=False)
    )

    preview.to_csv(
        REPORT_DIR / f"{split_name}_sample.csv",
        index=False
    )

    total_rows = 0

    missing_values = Counter()

    disease_counts = Counter()

    sex_counts = Counter()

    age_counts = Counter()

    evidence_counts = Counter()

    evidence_token_counts = Counter()

    initial_evidence_counts = Counter()

    unknown_evidences = Counter()

    invalid_evidence_rows = 0

    empty_evidence_rows = 0

    invalid_evidence_items = 0

    invalid_age_rows = 0

    total_evidence_entries = 0

    valid_evidence_rows = 0

    evidence_lengths = Counter()

    initial_evidence_mismatches = 0

    missing_initial_evidence_rows = 0

    evidence_ids = set(evidences.keys())

    for chunk_number, chunk in enumerate(

        pd.read_csv(
            file_path,
            chunksize=CHUNK_SIZE
        ),

        start=1

    ):

        total_rows += len(chunk)

        # Missing values

        missing_values.update(
            {
                column: int(count)
                for column, count in
                chunk.isna().sum().items()
            }
        )

        # Disease distribution

        disease_counts.update(
            chunk["PATHOLOGY"]
            .dropna()
            .astype(str)
            .tolist()
        )

        # Sex distribution

        sex_counts.update(
            chunk["SEX"]
            .dropna()
            .astype(str)
            .tolist()
        )

        # Age distribution

        ages = pd.to_numeric(
            chunk["AGE"],
            errors="coerce"
        )

        valid_age_mask = (
            ages.notna()
            & ages.between(0, 120)
            & (ages % 1 == 0)
        )

        invalid_age_rows += int(
            (~valid_age_mask).sum()
        )

        valid_ages = ages[valid_age_mask]

        age_counts.update(
            valid_ages.astype(int).tolist()
        )

        # Initial presenting evidence

        initial_evidence_counts.update(
            chunk["INITIAL_EVIDENCE"]
            .dropna()
            .astype(str)
            .tolist()
        )

        # Inspect evidence representations

        for raw_evidence, initial_evidence in zip(

            chunk["EVIDENCES"],

            chunk["INITIAL_EVIDENCE"]

        ):

            parsed = parse_evidence_list(
                raw_evidence
            )

            if parsed is None:

                invalid_evidence_rows += 1

                continue

            valid_evidence_rows += 1

            evidence_lengths[len(parsed)] += 1

            total_evidence_entries += len(parsed)

            if not parsed:

                empty_evidence_rows += 1

            row_evidence_ids = set()

            row_tokens = set()

            for item in parsed:

                if not isinstance(item, str):

                    invalid_evidence_items += 1

                    continue

                token = item.strip()

                if not token:

                    invalid_evidence_items += 1

                    continue

                # DDXPlus may represent evidence as:
                # E_123
                # E_123_@_V_456
                #
                # Preserve the complete token while
                # also inspecting its base evidence ID.

                evidence_id = token.split(
                    "_@_",
                    1
                )[0]

                row_tokens.add(token)

                row_evidence_ids.add(evidence_id)

                if evidence_id not in evidence_ids:

                    unknown_evidences[evidence_id] += 1

            # Count patients containing each evidence,
            # rather than counting repeated entries.

            evidence_counts.update(row_evidence_ids)

            evidence_token_counts.update(row_tokens)

            if pd.isna(initial_evidence):

                missing_initial_evidence_rows += 1

            else:

                initial_id = str(
                    initial_evidence
                ).strip().split("_@_", 1)[0]

                if initial_id not in row_evidence_ids:

                    initial_evidence_mismatches += 1

        print(
            f"[{split_name.upper()}] "
            f"Chunk {chunk_number} | "
            f"Processed {total_rows:,} rows"
        )

    # Calculate age statistics

    valid_age_count = sum(age_counts.values())

    average_age = (

        sum(
            age * count
            for age, count in age_counts.items()
        ) / valid_age_count

        if valid_age_count else None

    )

    average_evidences = (

        total_evidence_entries / valid_evidence_rows

        if valid_evidence_rows else None

    )

    summary = {

        "split": split_name,

        "total_rows": total_rows,

        "total_columns": len(preview.columns),

        "unique_diseases": len(disease_counts),

        "unique_base_evidences": len(evidence_counts),

        "unique_evidence_tokens": len(
            evidence_token_counts
        ),

        "missing_values": dict(missing_values),

        "sex_distribution": dict(sex_counts),

        "minimum_age": (
            min(age_counts) if age_counts else None
        ),

        "maximum_age": (
            max(age_counts) if age_counts else None
        ),

        "average_age": average_age,

        "invalid_age_rows": invalid_age_rows,

        "average_evidence_entries": average_evidences,

        "minimum_evidence_entries": (
            min(evidence_lengths)
            if evidence_lengths else None
        ),

        "maximum_evidence_entries": (
            max(evidence_lengths)
            if evidence_lengths else None
        ),

        "invalid_evidence_rows": invalid_evidence_rows,

        "empty_evidence_rows": empty_evidence_rows,

        "invalid_evidence_items": invalid_evidence_items,

        "unknown_evidence_ids": dict(unknown_evidences),

        "missing_initial_evidence_rows":
            missing_initial_evidence_rows,

        "initial_evidence_mismatches":
            initial_evidence_mismatches

    }

    print("\nInspection summary:")

    print(
        json.dumps(
            summary,
            indent=4,
            ensure_ascii=False
        )
    )

    # Save summary

    with open(

        REPORT_DIR / f"{split_name}_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Save detailed distributions

    distributions = {

        "disease_distribution": disease_counts,

        "sex_distribution": sex_counts,

        "age_distribution": age_counts,

        "evidence_distribution": evidence_counts,

        "evidence_token_distribution":
            evidence_token_counts,

        "initial_evidence_distribution":
            initial_evidence_counts,

        "evidence_length_distribution":
            evidence_lengths,

        "missing_values": missing_values

    }

    for name, counts in distributions.items():

        dataframe = pd.DataFrame(

            counts.most_common(),

            columns=["value", "count"]

        )

        dataframe.to_csv(

            REPORT_DIR / f"{split_name}_{name}.csv",

            index=False

        )

    return {

        "summary": summary,

        "disease_counts": disease_counts,

        "sex_counts": sex_counts,

        "age_counts": age_counts,

        "evidence_counts": evidence_counts,

        "evidence_lengths": evidence_lengths

    }


# ==========================================
# GENERATE VISUALISATIONS
# ==========================================

def generate_charts(results):

    print_section("4. GENERATING DATASET CHARTS")

    train = results["train"]

    plt.rcParams.update({

        "font.size": 11,

        "axes.spines.top": False,

        "axes.spines.right": False,

        "figure.facecolor": "white"

    })

    # Chart 1: Dataset split distribution

    split_names = list(results.keys())

    split_sizes = [

        results[name]["summary"]["total_rows"]

        for name in split_names

    ]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(

        split_names,

        split_sizes,

        color=["#168779", "#4AA99C", "#A3D8CC"]

    )

    ax.set_title(
        "DDXPlus Dataset Split Distribution"
    )

    ax.set_ylabel("Number of patient cases")

    ax.bar_label(
        bars,
        fmt="%d",
        padding=4
    )

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        CHART_DIR / "dataset_split_distribution.png",
        dpi=200
    )

    plt.close(fig)

    # Chart 2: Training disease distribution

    diseases = train["disease_counts"].most_common()

    if diseases:

        names, counts = zip(*reversed(diseases))

        fig, ax = plt.subplots(

            figsize=(12, max(7, len(names) * 0.32))

        )

        ax.barh(
            names,
            counts,
            color="#168779"
        )

        ax.set_title(
            "Training Dataset Disease Distribution"
        )

        ax.set_xlabel("Number of patient cases")

        fig.tight_layout()

        fig.savefig(
            CHART_DIR / "disease_distribution.png",
            dpi=200
        )

        plt.close(fig)

    # Chart 3: Age distribution

    age_data = sorted(
        train["age_counts"].items()
    )

    if age_data:

        ages, counts = zip(*age_data)

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.bar(
            ages,
            counts,
            color="#168779"
        )

        ax.set_title(
            "Training Dataset Age Distribution"
        )

        ax.set_xlabel("Age")

        ax.set_ylabel("Number of patient cases")

        fig.tight_layout()

        fig.savefig(
            CHART_DIR / "age_distribution.png",
            dpi=200
        )

        plt.close(fig)

    # Chart 4: Sex distribution

    sex_data = train["sex_counts"].most_common()

    if sex_data:

        labels, counts = zip(*sex_data)

        fig, ax = plt.subplots(figsize=(7, 6))

        ax.pie(

            counts,

            labels=labels,

            autopct="%1.1f%%",

            startangle=90

        )

        ax.set_title(
            "Training Dataset Sex Distribution"
        )

        fig.tight_layout()

        fig.savefig(
            CHART_DIR / "sex_distribution.png",
            dpi=200
        )

        plt.close(fig)

    # Chart 5: Most frequent evidences

    top_evidences = train[
        "evidence_counts"
    ].most_common(20)

    if top_evidences:

        labels, counts = zip(
            *reversed(top_evidences)
        )

        fig, ax = plt.subplots(figsize=(11, 8))

        ax.barh(
            labels,
            counts,
            color="#168779"
        )

        ax.set_title(
            "Top 20 Training Evidence IDs"
        )

        ax.set_xlabel(
            "Number of patients containing evidence"
        )

        fig.tight_layout()

        fig.savefig(
            CHART_DIR / "top_20_evidences.png",
            dpi=200
        )

        plt.close(fig)

    # Chart 6: Evidence entries per patient

    length_data = sorted(
        train["evidence_lengths"].items()
    )

    if length_data:

        lengths, counts = zip(*length_data)

        fig, ax = plt.subplots(figsize=(11, 5))

        ax.bar(
            lengths,
            counts,
            color="#168779"
        )

        ax.set_title(
            "Evidence Entries per Training Patient"
        )

        ax.set_xlabel("Number of evidence entries")

        ax.set_ylabel("Number of patient cases")

        fig.tight_layout()

        fig.savefig(
            CHART_DIR / "evidence_length_distribution.png",
            dpi=200
        )

        plt.close(fig)

    print("Dataset charts generated successfully.")


# ==========================================
# COMPARE DATASET SPLITS
# ==========================================

def compare_splits(results):

    print_section("5. DATASET SPLIT COMPARISON")

    train_diseases = set(
        results["train"]["disease_counts"]
    )

    comparison = {}

    for split_name in ["validation", "test"]:

        split_diseases = set(
            results[split_name]["disease_counts"]
        )

        unseen_diseases = sorted(
            split_diseases - train_diseases
        )

        absent_diseases = sorted(
            train_diseases - split_diseases
        )

        comparison[split_name] = {

            "unseen_diseases": unseen_diseases,

            "training_diseases_absent_from_split":
                absent_diseases

        }

        print(
            f"\n{split_name.upper()}:"
        )

        print(
            f"Unseen diseases: {unseen_diseases}"
        )

        print(
            f"Absent diseases: {absent_diseases}"
        )

    with open(

        REPORT_DIR / "split_comparison.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            comparison,
            file,
            indent=4
        )


# ==========================================
# GENERATE FINAL REPORT
# ==========================================

def generate_final_report(results, evidences, conditions):

    print_section("6. FINAL DATASET REPORT")

    total_patients = sum(

        result["summary"]["total_rows"]

        for result in results.values()

    )

    all_diseases = set()

    for result in results.values():

        all_diseases.update(
            result["disease_counts"].keys()
        )

    train_counts = results[
        "train"
    ]["disease_counts"]

    imbalance_ratio = (

        max(train_counts.values())
        / min(train_counts.values())

        if train_counts else None

    )

    final_report = {

        "dataset": "DDXPlus",

        "project": "ArogyaMitra AI",

        "total_patients": total_patients,

        "total_unique_diseases": len(all_diseases),

        "metadata_conditions": len(conditions),

        "metadata_evidences": len(evidences),

        "training_class_imbalance_ratio":
            imbalance_ratio,

        "dataset_splits": {

            name: result["summary"]

            for name, result in results.items()

        },

        "prediction_target": "PATHOLOGY",

        "candidate_input_features": [

            "AGE",

            "SEX",

            "EVIDENCES",

            "INITIAL_EVIDENCE"

        ],

        "excluded_input_features": [

            "PATHOLOGY",

            "DIFFERENTIAL_DIAGNOSIS"

        ],

        "dataset_limitation":

            "Simulated patient cases. "

            "Not clinically validated for deployment."

    }

    with open(

        REPORT_DIR / "dataset_summary.json",

        "w",

        encoding="utf-8"

    ) as file:

        json.dump(
            final_report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Total patient cases: {total_patients:,}")

    print(f"Unique diseases: {len(all_diseases)}")

    print(f"Evidence definitions: {len(evidences)}")

    print(f"Condition definitions: {len(conditions)}")

    if imbalance_ratio is not None:

        print(
            f"Training class imbalance ratio: "
            f"{imbalance_ratio:.2f}"
        )

    print("\nDataset split summary:")

    for name, result in results.items():

        count = result["summary"]["total_rows"]

        percentage = (

            count / total_patients * 100

            if total_patients else 0

        )

        print(
            f"{name.capitalize():12} "
            f"{count:>12,} "
            f"({percentage:.2f}%)"
        )

    print(f"\nReports saved to: {REPORT_DIR}")


# ==========================================
# MAIN EXECUTION
# ==========================================

def main():

    start_time = time.time()

    print_section(
        "AROGYAMITRA AI - DDXPLUS DATASET INSPECTION"
    )

    verify_files()

    evidences, conditions = load_metadata()

    results = {}

    for split_name, file_path in DATASET_FILES.items():

        results[split_name] = inspect_split(

            split_name,

            file_path,

            evidences

        )

    compare_splits(results)

    generate_charts(results)

    generate_final_report(
        results,
        evidences,
        conditions
    )

    elapsed = time.time() - start_time

    print_section("DATASET INSPECTION COMPLETED")

    print(f"Execution time: {elapsed:.2f} seconds")

    print("Review the reports before preprocessing.")


if __name__ == "__main__":

    main()
