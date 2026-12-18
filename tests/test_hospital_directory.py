"""Portable directory tests; no production MySQL, patient records, or network."""
import csv
from contextlib import closing
from dataclasses import replace
from datetime import date, timedelta
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
# Avoid the project's app factory and runtime model loading.
PKG = "_hospital_directory_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
svc = importlib.import_module(PKG + ".services.hospital_directory_service")
model = importlib.import_module(PKG + ".models.hospital_directory")
CSV = ROOT / "datasets/hospitals/kerala_hospital_directory.csv"

class CursorAdapter:
    def __init__(self, cursor):
        self.cursor = cursor
    def execute(self, query, args=()):
        self.cursor.execute(query.replace("%s", "?").replace(" FOR UPDATE", ""),
                            tuple(str(a) if isinstance(a, date) else a for a in args))
    def fetchone(self):
        row = self.cursor.fetchone()
        return dict(row) if row is not None else None
    def fetchall(self):
        return [dict(row) for row in self.cursor.fetchall()]
    def close(self):
        self.cursor.close()

class ConnectionAdapter:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)
        self.connection.row_factory = sqlite3.Row
    def cursor(self, dictionary=True):
        return CursorAdapter(self.connection.cursor())
    def commit(self):
        self.connection.commit()
    def rollback(self):
        self.connection.rollback()
    def close(self):
        self.connection.close()

class ValidationTests(unittest.TestCase):
    def setUp(self):
        with CSV.open(encoding="utf-8-sig", newline="") as f:
            self.raw = list(csv.DictReader(f))
    def test_seed_coverage(self):
        rows = svc.load_csv(CSV)
        self.assertEqual(len(rows), 21)
        self.assertEqual({r.district for r in rows}, set(svc.DISTRICTS))
        self.assertEqual(sum(r.facility_type == "general_hospital" for r in rows), 18)
        self.assertTrue(all(r.directory_phone.startswith("+91") for r in rows))
    def test_invalid_source(self):
        for bad in ("javascript:alert(1)", "https://dhs.kerala.gov.in.evil.tld/a",
                    "https://dhs.kerala.gov.in@evil.tld/a", "http://dhs.kerala.gov.in/a"):
            with self.subTest(bad=bad), self.assertRaises(svc.DirectoryValidationError):
                svc.validate_row(dict(self.raw[0], source_url=bad))
    def test_invalid_date_and_district(self):
        for patch in (dict(source_checked_on="2099-01-01"),
                      dict(district="Unknown"), dict(source_checked_on="invalid")):
            with self.subTest(patch=patch), self.assertRaises(svc.DirectoryValidationError):
                svc.validate_row(dict(self.raw[0], **patch))
    def test_phone_validation(self):
        self.assertEqual(svc.normalize_phone("0471-2516000"), "+914712516000")
        self.assertEqual(svc.normalize_phone("+914712516000"), "+914712516000")
        self.assertIsNone(svc.normalize_phone(""))
        for invalid in ("112", "+1234567890", "0471+2516000", "not a phone"):
            with self.subTest(invalid=invalid), self.assertRaises(svc.DirectoryValidationError):
                svc.normalize_phone(invalid)
    def test_csv_duplicate(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dupes.csv"
            with path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=svc.FIELDS)
                writer.writeheader()
                writer.writerows([self.raw[0], self.raw[0]])
            with self.assertRaises(svc.DirectoryValidationError):
                svc.load_csv(path)
    def test_search_validation(self):
        for args in (dict(page="0"), dict(page="1.1"), dict(q="x"*101),
                     dict(district="London"), dict(facility_type="fictional")):
            with self.subTest(args=args), self.assertRaises(svc.DirectoryValidationError):
                svc.search_criteria(**args)
        self.assertEqual(svc.escape_like("!_%"), "!!!_!%")

class RepositoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "directory.sqlite"
        fields = ", ".join(f"{field} TEXT" for field in svc.FIELDS if field != "facility_key")
        self.execute(f"""CREATE TABLE {model.TABLE} (
            facility_key TEXT PRIMARY KEY, {fields}, is_active INTEGER DEFAULT 1,
            latitude REAL,longitude REAL,coordinate_source_url TEXT,coordinate_checked_on TEXT,
            emergency_status TEXT DEFAULT 'unknown',emergency_source_url TEXT,emergency_checked_on TEXT)""")
        self.store = model.HospitalDirectoryStore(lambda: ConnectionAdapter(self.path))
        self.rows = svc.load_csv(CSV)
    def execute(self, sql, args=()):
        # Explicit closure avoids the Windows SQLite tempfile lock.
        with closing(sqlite3.connect(self.path)) as conn:
            with conn:
                return conn.execute(sql, args).fetchall()
    def test_import_idempotent(self):
        self.assertEqual(self.store.import_records(self.rows)["inserted"], 21)
        self.assertEqual(self.store.import_records(self.rows)["unchanged"], 21)
        self.assertEqual(self.store.count(), 21)
    def test_search_pagination(self):
        self.store.import_records(self.rows)
        first = self.store.search(svc.search_criteria())
        second = self.store.search(svc.search_criteria(page=2))
        self.assertEqual(len(first["rows"]), 12)
        self.assertEqual(len(second["rows"]), 9)
        self.assertFalse({r["facility_key"] for r in first["rows"]} &
                         {r["facility_key"] for r in second["rows"]})
    def test_filters(self):
        self.store.import_records(self.rows)
        result = self.store.search(svc.search_criteria(district="Ernakulam"))
        self.assertEqual(result["total"], 2)
        self.assertEqual(self.store.search(svc.search_criteria(q="Muvattupuzha"))["total"], 1)
        self.assertEqual(self.store.search(svc.search_criteria(facility_type="district_hospital"))["total"], 3)
        for q in ("%", "_", "' OR 1=1 --"):
            self.assertEqual(self.store.search(svc.search_criteria(q=q))["total"], 0)
    def test_no_reactivation_and_stale_skip(self):
        row = self.rows[0]
        self.store.import_records([row])
        self.execute(f"UPDATE {model.TABLE} SET is_active=0")
        self.assertEqual(self.store.import_records([row])["unchanged"], 1)
        stale = replace(row, source_checked_on=row.source_checked_on-timedelta(days=1))
        self.assertEqual(self.store.import_records([stale])["skipped_stale"], 1)
        self.assertEqual(self.store.count(), 0)
    def test_identity_update_clears_unverified_claims(self):
        row = self.rows[0]
        self.store.import_records([row])
        self.execute(f"UPDATE {model.TABLE} SET latitude=9,longitude=76,emergency_status='listed_available'")
        self.assertEqual(self.store.import_records([replace(row, address="Updated test address")])["updated"], 1)
        self.assertEqual(self.execute(f"SELECT latitude,longitude,emergency_status FROM {model.TABLE}"),
                         [(None,None,"unknown")])
    def test_atomic_rollback(self):
        self.execute(f"""CREATE TRIGGER fail_insert BEFORE INSERT ON {model.TABLE}
            WHEN NEW.facility_key='{self.rows[1].facility_key}'
            BEGIN SELECT RAISE(ABORT, 'fixture failure'); END""")
        with self.assertRaises(model.DirectoryStorageError):
            self.store.import_records(self.rows[:2])
        self.assertEqual(self.store.count(), 0)

if __name__ == "__main__":
    unittest.main()
