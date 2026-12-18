"""Manual hospital directory bootstrap. Default = dry run (no DB write).

Usage from project root:
    python scripts/import_hospital_directory.py
    python scripts/import_hospital_directory.py --apply
    python scripts/import_hospital_directory.py --csv datasets/hospitals/other.csv --apply
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.services.hospital_directory_service import DirectoryValidationError, load_csv


def main():
    parser = argparse.ArgumentParser(description="Validate/import official hospital directory CSV.")
    parser.add_argument("--csv", type=Path, default=ROOT/"datasets/hospitals/kerala_hospital_directory.csv")
    parser.add_argument("--apply", action="store_true", help="Explicitly commit validated records to MySQL")
    args = parser.parse_args()
    try:
        rows = load_csv(args.csv)
    except DirectoryValidationError as exc:
        print("VALIDATION FAILED:", exc)
        return 1

    districts = Counter(row.district for row in rows)
    print("HOSPITAL DIRECTORY VALIDATION PASSED")
    print("Facilities:", len(rows))
    print("Districts:", len(districts))
    for district, count in sorted(districts.items()):
        print(f"  {district}: {count}")
    print("Coordinates and emergency services are not verified/imported.")
    if not args.apply:
        print("DRY RUN: no database changes. Use --apply after creating the directory table.")
        return 0

    # Load just the existing Flask config; do not boot ML or external AI services.
    from flask import Flask
    from app.config import Config
    from app.models.hospital_directory import HospitalDirectoryStore, DirectoryStorageError
    app = Flask(__name__)
    app.config.from_object(Config)
    try:
        with app.app_context():
            store = HospitalDirectoryStore()
            result = store.import_records(rows)
            total = store.count()
    except DirectoryStorageError:
        print("IMPORT FAILED: check MySQL connection and hospital_directory_facilities table.")
        return 1
    print("IMPORT COMPLETED")
    for key, count in result.items():
        print(f"{key}: {count}")
    print("Active directory records:", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
