
import json
from pathlib import Path
from collections import Counter

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "ddxplus"


# Load evidence metadata

with open(
    DATASET_DIR / "release_evidences.json",
    encoding="utf-8"
) as file:

    evidences = json.load(file)


# Display metadata fields

print("\nEVIDENCE METADATA FIELDS")

fields = Counter()

for definition in evidences.values():
    fields.update(definition.keys())

print(dict(fields))


# Inspect each evidence type

for evidence_type in ["B", "C", "M"]:

    print("\n" + "=" * 70)

    print(f"EVIDENCE TYPE: {evidence_type}")

    print("=" * 70)

    examples = [

        (key, value)

        for key, value in evidences.items()

        if value.get("data_type") == evidence_type

    ]

    print(f"Total definitions: {len(examples)}")

    for key, value in examples[:2]:

        print(f"\nEvidence ID: {key}")

        print(
            json.dumps(
                value,
                indent=4,
                ensure_ascii=False
            )
        )


# Inspect condition metadata

with open(
    DATASET_DIR / "release_conditions.json",
    encoding="utf-8"
) as file:

    conditions = json.load(file)


print("\n" + "=" * 70)

print("SAMPLE CONDITION DEFINITION")

print("=" * 70)

condition_id, definition = next(
    iter(conditions.items())
)

print(f"Condition ID: {condition_id}")

print(
    json.dumps(
        definition,
        indent=4,
        ensure_ascii=False
    )
)


# Inspect actual patient evidence tokens

print("\n" + "=" * 70)

print("SAMPLE PATIENT EVIDENCE")

print("=" * 70)

patients = pd.read_csv(
    DATASET_DIR / "release_train_patients.csv",
    nrows=5
)

for index, patient in patients.iterrows():

    print(f"\nPatient {index + 1}")

    print("Age:", patient["AGE"])

    print("Sex:", patient["SEX"])

    print("Pathology:", patient["PATHOLOGY"])

    print("Initial evidence:", patient["INITIAL_EVIDENCE"])

    print("Evidences:", patient["EVIDENCES"])


# Inspect disease imbalance

distribution = pd.read_csv(

    BASE_DIR
    / "reports"
    / "dataset_inspection"
    / "train_disease_distribution.csv"

)

print("\n" + "=" * 70)

print("TOP 10 MOST FREQUENT DISEASES")

print("=" * 70)

print(
    distribution.nlargest(
        10, "count"
    ).to_string(index=False)
)


print("\n" + "=" * 70)

print("TOP 10 LEAST FREQUENT DISEASES")

print("=" * 70)

print(
    distribution.nsmallest(
        10, "count"
    ).to_string(index=False)
)

print("\nDetailed evidence inspection completed.")
