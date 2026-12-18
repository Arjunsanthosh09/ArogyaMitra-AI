"""Phase 20.2 tests: existing V2 CSV, temporary SQLite, manual review safeguards."""
import csv
from contextlib import closing
from datetime import date,timedelta
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
ROOT=Path(__file__).resolve().parents[1]
PKG="_hospital_coordinate_fixture"
package=types.ModuleType(PKG); package.__path__=[str(ROOT/"app")];sys.modules[PKG]=package
svc=importlib.import_module(PKG+".services.hospital_coordinate_service")
directory=importlib.import_module(PKG+".services.hospital_directory_service")
repo=importlib.import_module(PKG+".models.hospital_coordinate")
model=importlib.import_module(PKG+".models.hospital_directory")
TODAY=date.today()
CSV=ROOT/"datasets/hospitals/kerala_hospital_directory_v2.csv"

class Cursor:
    def __init__(self,c):self.c=c
    def execute(self,sql,args=()):self.c.execute(sql.replace("%s","?").replace(" FOR UPDATE",""),tuple(str(x) if isinstance(x,date) else x for x in args))
    def fetchone(self):
        r=self.c.fetchone();return dict(r) if r is not None else None
    def fetchall(self):return [dict(x) for x in self.c.fetchall()]
    def close(self):self.c.close()
class Conn:
    def __init__(self,path):
        self.c=sqlite3.connect(path);self.c.row_factory=sqlite3.Row
    def cursor(self,dictionary=True):return Cursor(self.c.cursor())
    def commit(self):self.c.commit()
    def rollback(self):self.c.rollback()
    def close(self):self.c.close()

class ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records=directory.load_csv(CSV)
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"fixture.sqlite"
        fields=", ".join(f"{k} TEXT" for k in directory.DB_FIELDS if k not in ("facility_key","coordinate_status","dedupe_status"))
        self.sql(f"""CREATE TABLE {model.TABLE} (facility_key TEXT PRIMARY KEY,{fields},
            coordinate_status TEXT DEFAULT 'not_imported',dedupe_status TEXT DEFAULT 'unique',
            is_active INTEGER DEFAULT 1,latitude TEXT,longitude TEXT,
            coordinate_source_url TEXT,coordinate_checked_on TEXT,
            emergency_status TEXT DEFAULT 'unknown',emergency_source_url TEXT,emergency_checked_on TEXT)""")
        self.ds=model.HospitalDirectoryStore(lambda:Conn(self.path))
        self.store=repo.HospitalCoordinateStore(self.ds)
        self.ds.import_records(self.records)
    def sql(self,query,args=()):
        with closing(sqlite3.connect(self.path)) as c:
            with c:return c.execute(query,args).fetchall()
    def fixture_row(self,index=0,action="approve"):
        row=svc.make_review_row(self.store.export_rows()[index])
        row.update(decision=action,review_date=TODAY.isoformat(),review_note="SYNTHETIC TEST: manual decision fixture only.")
        if action=="approve":
            row.update(review_latitude="9.12345678",review_longitude="76.12345678",
                       review_source_url="https://dhs.kerala.gov.in/fixture.pdf")
        return row
    def decision(self,index=0,action="approve"):
        return svc.validate_review_row(self.fixture_row(index,action),TODAY)
    def write(self,path,rows):
        with path.open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=svc.REVIEW_FIELDS);w.writeheader();w.writerows(rows)
    def test_no_candidate_promoted(self):
        payload=self.store.reviewed_payload(TODAY)
        self.assertEqual(payload,{"facilities":[],"directory_count":493,"reviewed_count":0,"unavailable_count":493})
        self.assertEqual(self.sql(f"SELECT COUNT(*) FROM {model.TABLE} WHERE source_latitude IS NOT NULL"),[(359,)])
    def test_academic_payload_auto_enables_source_candidates(self):
        payload = self.store.academic_payload()
        self.assertTrue(payload["academic_demo"])
        self.assertEqual(payload["directory_count"], 493)
        self.assertEqual(payload["demo_enabled_count"], 358)
        self.assertEqual(payload["unavailable_count"], 135)
        self.assertEqual(len(payload["facilities"]), 358)
        for item in payload["facilities"]:
            self.assertTrue(item["academic_demo"])
            self.assertNotIn("phone", item)
            self.assertNotIn("review_source_url", item)
        # Demonstration reads leave actual verified status untouched.
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"], 0)
        self.assertEqual(self.sql(f"SELECT COUNT(*) FROM {model.TABLE} WHERE latitude IS NOT NULL"), [(0,)])

    def test_academic_payload_excludes_invalid_candidates(self):
        before = self.store.academic_payload()
        key = before["facilities"][0]["key"]
        self.sql(f"UPDATE {model.TABLE} SET source_latitude='999' WHERE facility_key=?", (key,))
        self.assertEqual(self.store.academic_payload()["demo_enabled_count"], 357)

    def test_academic_payload_excludes_inactive(self):
        key = self.store.academic_payload()["facilities"][0]["key"]
        self.sql(f"UPDATE {model.TABLE} SET is_active=0 WHERE facility_key=?", (key,))
        result = self.store.academic_payload()
        self.assertEqual(result["directory_count"], 492)
        self.assertEqual(result["demo_enabled_count"], 357)

    def test_export_and_pending_roundtrip(self):
        path=Path(self.temp.name)/"review.csv"
        self.assertEqual(svc.write_review_csv(path,self.store.export_rows()),493)
        self.assertEqual(svc.load_decisions(path,TODAY),([],493))
        with self.assertRaises(FileExistsError):svc.write_review_csv(path,self.store.export_rows())
    def test_approval_uses_rounded_existing_precision(self):
        decision=self.decision()
        self.assertEqual(decision.latitude,"9.123457")
        self.assertEqual(decision.longitude,"76.123457")
        self.assertEqual(self.store.review([decision],apply=False,today=TODAY)["approved"],1)
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"],0)
        self.assertEqual(self.store.review([decision],apply=True,today=TODAY)["approved"],1)
        payload=self.store.reviewed_payload(TODAY)
        self.assertEqual(payload["reviewed_count"],1)
        self.assertEqual(payload["facilities"][0]["lat"],9.123457)
        self.assertNotIn("source_latitude",payload["facilities"][0])
        self.assertNotIn("directory_phone_raw",payload["facilities"][0])
        self.assertEqual(self.store.review([decision],apply=True,today=TODAY)["unchanged"],1)
    def test_correction_and_revoke(self):
        d=self.decision()
        self.store.review([d],apply=True,today=TODAY)
        row=self.fixture_row()
        row["review_latitude"]="10.1"
        self.store.review([svc.validate_review_row(row,TODAY)],apply=True,today=TODAY)
        self.assertEqual(self.store.reviewed_payload(TODAY)["facilities"][0]["lat"],10.1)
        revoke=self.decision(action="revoke")
        self.store.review([revoke],apply=True,today=TODAY)
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"],0)
    def test_unsafe_or_invalid_review_rejected(self):
        for patch in ({"review_source_url":"https://dhs.kerala.gov.in.evil.test/x"},
                      {"review_source_url":"javascript:alert(1)"},
                      {"review_source_url":"https://www.openstreetmap.org/search?query=x"},
                      {"review_latitude":"0"},{"review_longitude":"NaN"},
                      {"review_date":"2099-01-01"},{"review_date":"2000-01-01"},
                      {"review_note":""},{"decision":"approved"}):
            with self.subTest(patch=patch),self.assertRaises(directory.DirectoryValidationError):
                svc.validate_review_row(dict(self.fixture_row(),**patch),TODAY)
        self.assertEqual(svc.review_source_url("https://www.openstreetmap.org/way/1234"),
                         "https://www.openstreetmap.org/way/1234")
    def test_review_csv_modified_identity_rejected(self):
        path=Path(self.temp.name)/"edit.csv"
        row=self.fixture_row()
        self.write(path,[row])
        decisions,pending=svc.load_decisions(path,TODAY)
        self.assertEqual(len(decisions),1);self.assertEqual(pending,0)
        row["name"]="Different facility"
        self.write(path,[row])
        with self.assertRaises(directory.DirectoryValidationError):svc.load_decisions(path,TODAY)
    def test_stale_identity_aborts_whole_batch(self):
        a,b=self.decision(0),self.decision(1)
        self.sql(f"UPDATE {model.TABLE} SET address='Changed identity' WHERE facility_key=?",(b.key,))
        with self.assertRaises(directory.DirectoryValidationError):self.store.review([a,b],apply=True,today=TODAY)
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"],0)
    def test_old_review_state_blocks_overwrite(self):
        a=self.decision()
        row=self.fixture_row()
        row["review_latitude"]="10.1"
        b=svc.validate_review_row(row,TODAY)
        self.store.review([a],apply=True,today=TODAY)
        with self.assertRaises(directory.DirectoryValidationError):self.store.review([b],apply=True,today=TODAY)
    def test_inactive_and_duplicate_excluded(self):
        a,b=self.decision(0),self.decision(1)
        self.store.review([a,b],apply=True,today=TODAY)
        self.sql(f"UPDATE {model.TABLE} SET is_active=0 WHERE facility_key=?",(a.key,))
        self.sql(f"UPDATE {model.TABLE} SET dedupe_status='possible_duplicate_review' WHERE facility_key=?",(b.key,))
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"],0)
        with self.assertRaises(directory.DirectoryValidationError):self.store.review([a],apply=True,today=TODAY)
    def test_expired_or_unsafe_database_review_excluded(self):
        a,b=self.decision(0),self.decision(1)
        self.store.review([a,b],apply=True,today=TODAY)
        self.sql(f"UPDATE {model.TABLE} SET coordinate_checked_on=? WHERE facility_key=?",((TODAY-timedelta(days=366)).isoformat(),a.key))
        self.sql(f"UPDATE {model.TABLE} SET coordinate_source_url='javascript:bad' WHERE facility_key=?",(b.key,))
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"],0)
    def test_sql_failure_rolls_back(self):
        a,b=self.decision(0),self.decision(1)
        last=sorted([a.key,b.key])[-1]
        self.sql(f"""CREATE TRIGGER fixture_fail BEFORE UPDATE ON {model.TABLE}
                    WHEN NEW.facility_key='{last}' BEGIN SELECT RAISE(ABORT,'fixture'); END""")
        with self.assertRaises(model.DirectoryStorageError):self.store.review([a,b],apply=True,today=TODAY)
        self.assertEqual(self.store.reviewed_payload(TODAY)["reviewed_count"],0)

if __name__=="__main__":unittest.main()
