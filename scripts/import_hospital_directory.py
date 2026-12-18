"""Phase 20.1.1 directory import. Default: dry run. No network or model loading."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def load_validation_module():
    # Dry-run validation must not import app/__init__.py or depend on Flask/ML.
    name = "_arogya_hospital_directory_validation"
    spec = importlib.util.spec_from_file_location(name,ROOT/"app/services/hospital_directory_service.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

def main():
    parser = argparse.ArgumentParser(description="Validate and optionally import the V2 hospital dataset.")
    parser.add_argument("--csv",type=Path,default=ROOT/"datasets/hospitals/kerala_hospital_directory_v2.csv")
    parser.add_argument("--queue",type=Path,help="Default: geocoding_queue.csv beside the dataset.")
    parser.add_argument("--dedupe-log",type=Path,help="Default: dedupe_log.csv beside the dataset.")
    parser.add_argument("--apply",action="store_true",help="Commit validated records to MySQL.")
    args = parser.parse_args()
    queue = args.queue or args.csv.parent/"geocoding_queue.csv"
    log = args.dedupe_log or args.csv.parent/"dedupe_log.csv"
    validation = load_validation_module()
    try:
        rows = validation.load_csv(args.csv)
        summary = validation.audit_summary(rows)
        summary.update(validation.validate_review_files(rows,queue,log))
    except validation.DirectoryValidationError as exc:
        print("VALIDATION FAILED:",exc)
        return 1
    print("HOSPITAL DIRECTORY V2 VALIDATION PASSED")
    print(json.dumps(summary,indent=2))
    if not args.apply:
        print("DRY RUN: no MySQL changes. Run the manual V2 SQL upgrade before --apply.")
        return 0

    validated_raw = [row.raw for row in rows]
    # Reload with the actual application package to preserve matching class identities.
    from flask import Flask
    from app.config import Config
    from app.services import hospital_directory_service as svc
    from app.models.hospital_directory import HospitalDirectoryStore,DirectoryStorageError
    app = Flask(__name__)
    app.config.from_object(Config)
    try:
        rows = svc.load_csv(args.csv)
        svc.validate_review_files(rows,queue,log)
        if [row.raw for row in rows] != validated_raw:
            raise svc.DirectoryValidationError("Dataset changed during import preparation.")
        with app.app_context():
            store = HospitalDirectoryStore()
            result = store.import_records(rows)
    except svc.DirectoryValidationError as exc:
        print("IMPORT BLOCKED:",exc)
        return 1
    except DirectoryStorageError:
        print("IMPORT FAILED: check MySQL settings and the V2 table schema.")
        return 1

    print("IMPORT COMPLETED (committed)")
    print(json.dumps(result,indent=2))
    try:
        with app.app_context():
            print("Database totals:",json.dumps(store.counts()))
    except DirectoryStorageError:
        print("Import committed, but the separate totals query failed. Verify totals in phpMyAdmin.")
        return 1
    print("Candidate coordinates were not promoted; duplicate-review rows are excluded from public search.")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
