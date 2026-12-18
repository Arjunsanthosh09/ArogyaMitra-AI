"""Local administrator coordinate review. No network or automatic approvals.
--export creates a new review sheet; --check is read-only; --apply explicitly writes.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    parser=argparse.ArgumentParser(description="Export, inspect or apply manual hospital coordinate reviews.")
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export",action="store_true")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--apply",action="store_true")
    parser.add_argument("--csv",type=Path,default=ROOT/"datasets/hospitals/coordinate_review.csv")
    args=parser.parse_args()
    from flask import Flask
    from app.config import Config
    from app.models.hospital_directory import DirectoryStorageError
    from app.models.hospital_coordinate import HospitalCoordinateStore
    from app.services.hospital_directory_service import DirectoryValidationError
    from app.services.hospital_coordinate_service import load_decisions,write_review_csv
    app=Flask(__name__)
    app.config.from_object(Config)
    store=HospitalCoordinateStore()
    try:
        with app.app_context():
            if args.export:
                count=write_review_csv(args.csv,store.export_rows())
                print(f"Exported {count} eligible facility rows to {args.csv}")
                print("All decisions pending. Independently check the facility identity and coordinates.")
                return 0
            decisions,pending=load_decisions(args.csv)
            result=store.review(decisions,apply=args.apply)
            print("COORDINATE REVIEW "+("APPLIED" if args.apply else "CHECK PASSED (read-only)"))
            print(json.dumps({**result,"pending":pending},indent=2))
            if not decisions:
                print("No review decisions supplied. No coordinates changed.")
            if args.apply:
                try:
                    counts=store.reviewed_payload()
                    print("Current eligible reviewed locations:",counts["reviewed_count"])
                except DirectoryStorageError:
                    print("Review transaction committed; counts query failed. Verify in phpMyAdmin.")
                    return 1
    except FileExistsError:
        print("Review CSV already exists. Choose a different --csv path to preserve your review.")
        return 1
    except (DirectoryStorageError,DirectoryValidationError,OSError) as exc:
        print("REVIEW BLOCKED:",exc)
        return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())
