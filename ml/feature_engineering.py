
import ast
import json

from pathlib import Path
from collections import defaultdict

import numpy as np

from scipy.sparse import csr_matrix


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "datasets" / "ddxplus"


# ==========================================
# EVIDENCE ENCODER
# ==========================================

class EvidenceEncoder:

    def __init__(self, metadata):

        self.metadata = metadata

        self.feature_names = [
            "AGE",
            "SEX_M",
            "SEX_F"
        ]

        self.evidence_mapping = {}

        for evidence_id in sorted(metadata):

            definition = metadata[evidence_id]

            evidence_type = definition["data_type"]

            if evidence_type == "B":

                feature_name = (
                    f"{evidence_id}__PRESENT"
                )

                index = self.add_feature(feature_name)

                self.evidence_mapping[evidence_id] = {
                    "type": "B",
                    "presence_index": index
                }

            elif evidence_type in ("C", "M"):

                possible_values = definition.get(
                    "possible-values",
                    definition.get("possible_values")
                )

                if not isinstance(possible_values, list):
                    raise ValueError(
                        f"Missing possible values for "
                        f"{evidence_id}"
                    )

                if not possible_values:
                    raise ValueError(
                        f"Empty possible values for "
                        f"{evidence_id}"
                    )

                observed_index = self.add_feature(
                    f"{evidence_id}__OBSERVED"
                )

                value_indices = {}

                for value in possible_values:

                    value = str(value)

                    if value in value_indices:
                        raise ValueError(
                            f"Duplicate metadata value: "
                            f"{evidence_id}: {value}"
                        )

                    feature_name = (
                        f"{evidence_id}__VALUE__{value}"
                    )

                    value_indices[value] = (
                        self.add_feature(feature_name)
                    )

                self.evidence_mapping[evidence_id] = {
                    "type": evidence_type,
                    "observed_index": observed_index,
                    "value_indices": value_indices,
                    "default_value": definition.get(
                        "default_value"
                    )
                }

            else:

                raise ValueError(
                    f"Unsupported evidence type: "
                    f"{evidence_type}"
                )

        self.feature_count = len(
            self.feature_names
        )


    # ======================================
    # ADD FEATURE
    # ======================================

    def add_feature(self, name):

        index = len(self.feature_names)

        self.feature_names.append(name)

        return index


    # ======================================
    # LOAD METADATA
    # ======================================

    @classmethod
    def from_json(cls, file_path):

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)

        return cls(metadata)


    # ======================================
    # PARSE EVIDENCE
    # ======================================

    @staticmethod
    def parse_evidences(evidences):

        if isinstance(evidences, str):

            evidences = ast.literal_eval(evidences)

        if not isinstance(evidences, list):

            raise ValueError(
                "Evidences must be a list."
            )

        if not all(
            isinstance(token, str) and token.strip()
            for token in evidences
        ):

            raise ValueError(
                "Invalid evidence token."
            )

        return evidences


    # ======================================
    # ENCODE ONE PATIENT
    # ======================================

    def encode_patient(self, age, sex, evidences):

        features = {}

        age = float(age)

        if not np.isfinite(age) or not 0 <= age <= 120:

            raise ValueError("Invalid patient age.")

        if age != int(age):

            raise ValueError("Age must be a whole number.")

        if age != 0:

            features[0] = age

        sex = str(sex).strip().upper()

        if sex == "M":

            features[1] = 1.0

        elif sex == "F":

            features[2] = 1.0

        else:

            raise ValueError(
                f"Unsupported dataset sex value: {sex}"
            )

        tokens = self.parse_evidences(evidences)

        recorded_values = defaultdict(set)

        for token in tokens:

            token = token.strip()

            parts = token.split("_@_", 1)

            evidence_id = parts[0]

            value = (
                parts[1]
                if len(parts) == 2
                else None
            )

            if evidence_id not in self.evidence_mapping:

                raise ValueError(
                    f"Unknown evidence: {evidence_id}"
                )

            mapping = self.evidence_mapping[
                evidence_id
            ]

            evidence_type = mapping["type"]

            if evidence_type == "B":

                if value is not None:

                    raise ValueError(
                        f"Unexpected binary value: {token}"
                    )

                features[
                    mapping["presence_index"]
                ] = 1.0

            else:

                if value is None:

                    raise ValueError(
                        f"Missing evidence value: {token}"
                    )

                value_indices = mapping[
                    "value_indices"
                ]

                if value not in value_indices:

                    raise ValueError(
                        f"Unknown evidence value: {token}"
                    )

                recorded_values[evidence_id].add(value)

                if (
                    evidence_type == "C"
                    and len(
                        recorded_values[evidence_id]
                    ) > 1
                ):

                    raise ValueError(
                        f"Multiple categorical values: "
                        f"{evidence_id}"
                    )

                features[
                    mapping["observed_index"]
                ] = 1.0

                features[
                    value_indices[value]
                ] = 1.0

        return features


    # ======================================
    # TRANSFORM PATIENT BATCH
    # ======================================

    def transform(self, patients):

        data = []

        indices = []

        indptr = [0]

        row_count = 0

        for age, sex, evidences in patients:

            features = self.encode_patient(
                age,
                sex,
                evidences
            )

            for index in sorted(features):

                indices.append(index)

                data.append(features[index])

            indptr.append(len(data))

            row_count += 1

        matrix = csr_matrix(

            (
                np.asarray(data, dtype=np.float32),

                np.asarray(indices, dtype=np.int32),

                np.asarray(indptr, dtype=np.int32)
            ),

            shape=(
                row_count,
                self.feature_count
            ),

            dtype=np.float32
        )

        return matrix


    # ======================================
    # SAVE FEATURE MAPPINGS
    # ======================================

    def save_mappings(self, output_dir):

        output_dir = Path(output_dir)

        output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        with open(
            output_dir / "feature_names.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.feature_names,
                file,
                indent=4
            )

        with open(
            output_dir / "evidence_mapping.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.evidence_mapping,
                file,
                indent=4,
                ensure_ascii=False
            )


# ==========================================
# TEST ENCODER
# ==========================================

def main():

    import pandas as pd

    encoder = EvidenceEncoder.from_json(
        DATASET_DIR / "release_evidences.json"
    )

    print("=" * 65)

    print("AROGYAMITRA AI - FEATURE ENGINEERING")

    print("=" * 65)

    print(
        f"Evidence definitions: "
        f"{len(encoder.metadata)}"
    )

    print(
        f"Generated features: "
        f"{encoder.feature_count}"
    )

    sample = pd.read_csv(
        DATASET_DIR / "release_train_patients.csv",
        nrows=5
    )

    patients = sample[
        ["AGE", "SEX", "EVIDENCES"]
    ].itertuples(
        index=False,
        name=None
    )

    matrix = encoder.transform(patients)

    print(f"\nMatrix shape: {matrix.shape}")

    print(f"Matrix data type: {matrix.dtype}")

    print(f"Non-zero values: {matrix.nnz}")

    print("\nFirst patient encoded features:")

    first_patient = matrix.getrow(0)

    for index, value in zip(
        first_patient.indices,
        first_patient.data
    ):

        print(
            encoder.feature_names[index],
            "=",
            value
        )

    print("\nFEATURE ENCODER TEST COMPLETED")


if __name__ == "__main__":

    main()
