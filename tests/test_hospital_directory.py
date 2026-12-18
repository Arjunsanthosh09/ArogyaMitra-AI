"""Portable V2 tests, including actual supplied CSV. No production database/network.
Replace the Phase 20.1 test with this file. SQLite only emulates repository SQL;
the MySQL ALTER and Flask page need verification in the local app.
"""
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

ROOT=Path(__file__).resolve().parents[1]
PKG="_hospital_directory_v2_fixture"
package=types.ModuleType(PKG)
package.__path__=[str(ROOT/"app")]
sys.modules[PKG]=package
svc=importlib.import_module(PKG+".services.hospital_directory_service")
model=importlib.import_module(PKG+".models.hospital_directory")
DIR=ROOT/"datasets/hospitals"
CSV=DIR/"kerala_hospital_directory_v2.csv"
QUEUE=DIR/"geocoding_queue.csv"
LOG=DIR/"dedupe_log.csv"

def raw_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def write_rows(path,fields,rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

class CursorAdapter:
    def __init__(self,cursor):
        self.cursor=cursor
    def execute(self,query,args=()):
        self.cursor.execute(query.replace("%s","?").replace(" FOR UPDATE",""),
            tuple(str(x) if isinstance(x,date) else x for x in args))
    def fetchone(self):
        row=self.cursor.fetchone()
        return dict(row) if row is not None else None
    def fetchall(self):
        return [dict(row) for row in self.cursor.fetchall()]
    def close(self):
        self.cursor.close()

class ConnectionAdapter:
    def __init__(self,path):
        self.connection=sqlite3.connect(path)
        self.connection.row_factory=sqlite3.Row
    def cursor(self,dictionary=True):
        return CursorAdapter(self.connection.cursor())
    def commit(self):
        self.connection.commit()
    def rollback(self):
        self.connection.rollback()
    def close(self):
        self.connection.close()

class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=svc.load_csv(CSV)
        cls.raw=raw_rows(CSV)

    def test_full_coverage(self):
        report=svc.audit_summary(self.rows)
        self.assertEqual(report["total_records"],507)
        self.assertEqual(report["district_count"],14)
        self.assertEqual(report["ownership"],{"government":362,"private":145})
        self.assertEqual(len(report["facility_types"]),17)
        self.assertEqual(report["public_eligible_records"],493)

    def test_coordinate_candidates_only(self):
        summary=svc.audit_summary(self.rows)
        self.assertEqual(summary["coordinate_status"],{
            "source_provided_unverified":358,"missing_needs_geocoding":148,"suspect_review_first":1})
        self.assertEqual(summary["verified_coordinates_imported"],0)
        self.assertNotIn("latitude",svc.DB_FIELDS)
        self.assertNotIn("longitude",svc.DB_FIELDS)

    def test_phones_and_optional_address(self):
        data=[r.as_dict() for r in self.rows]
        self.assertEqual(sum(r["directory_phone"] is None for r in data),11)
        self.assertEqual(sum(not r["address"] for r in data),17)
        self.assertEqual(sum(r["pincode"] is None for r in data),144)
        for r in data:
            if r["phone_status"]=="malformed":
                self.assertIsNone(r["directory_phone"])
                self.assertTrue(r["directory_phone_raw"])

    def test_source_whitelist(self):
        self.assertEqual(svc.source_url("https://sha.kerala.gov.in/?page_id=532"),
            "https://sha.kerala.gov.in/?page_id=532")
        for url in ("https://sha.kerala.gov.in.evil.test/?page_id=2",
                    "https://sha.kerala.gov.in@evil.test/?page_id=2",
                    "https://sha.kerala.gov.in/?page_id=2&redirect=evil",
                    "https://sha.kerala.gov.in/?s=anything",
                    "https://dhs.kerala.gov.in/a?redirect=evil",
                    "http://dhs.kerala.gov.in/a","javascript:alert(1)"):
            with self.subTest(url=url),self.assertRaises(svc.DirectoryValidationError):
                svc.source_url(url)

    def test_reject_invalid_status_and_fields(self):
        for patch in ({"source_checked_on":"2099-01-01"},{"district":"Unknown"},
                      {"facility_type":"unknown_type"},{"dedupe_status":"approved"},
                      {"phone_status":"anything"},{"pincode":"123ABC"},
                      {"latitude":"91"},{"longitude":"NaN"},{"latitude":""},
                      {"coordinate_status":"missing_needs_geocoding"},
                      {"address":""},{"directory_phone":"112"}):
            with self.subTest(patch=patch),self.assertRaises(svc.DirectoryValidationError):
                svc.validate_row(dict(self.raw[0],**patch))

    def test_phone_flags_are_conservative(self):
        row=svc.validate_row(dict(self.raw[0],phone_status="malformed")).as_dict()
        self.assertIsNone(row["directory_phone"])
        self.assertTrue(row["directory_phone_raw"])

    def test_duplicate_id_and_exact_identity(self):
        item=self.rows[0]
        with self.assertRaises(svc.DirectoryValidationError):
            svc.validate_batch([item,item])
        other=svc.validate_row(dict(item.raw_dict(),facility_key="different-key"))
        with self.assertRaises(svc.DirectoryValidationError):
            svc.validate_batch([item,other])

    def test_unflagged_shared_phone(self):
        a,b=self.raw[:2]
        second=svc.validate_row(dict(b,directory_phone=a["directory_phone"],
                                    phone_status=a["phone_status"]))
        with self.assertRaises(svc.DirectoryValidationError):
            svc.validate_batch([self.rows[0],second])

    def test_queue_and_log_match(self):
        result=svc.validate_review_files(self.rows,QUEUE,LOG)
        self.assertEqual(result["queue_records"],149)
        self.assertEqual(result["duplicate_log_rows"],17)
        self.assertEqual(result["duplicate_log_counts"]["possible_duplicate_not_merged"],7)

    def test_queue_tampering_detected(self):
        rows=raw_rows(QUEUE)
        rows[0]["district"]="Unknown"
        with tempfile.TemporaryDirectory() as temp:
            new=Path(temp)/"queue.csv"
            write_rows(new,svc.QUEUE_FIELDS,rows)
            with self.assertRaises(svc.DirectoryValidationError):
                svc.validate_review_files(self.rows,new,LOG)

    def test_old_schema_csv_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"old.csv"
            path.write_text("facility_key,name\na,b\n",encoding="utf-8")
            with self.assertRaises(svc.DirectoryValidationError):
                svc.load_csv(path)

    def test_filter_validation(self):
        for args in (dict(page="0"),dict(q="x"*101),dict(ownership="fake"),
                     dict(district="London"),dict(facility_type="fictional")):
            with self.subTest(args=args),self.assertRaises(svc.DirectoryValidationError):
                svc.search_criteria(**args)
        self.assertEqual(svc.escape_like("!_%"),"!!!_!%")

class RepositoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=svc.load_csv(CSV)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path=Path(self.temp.name)/"fixture.sqlite"
        fields=", ".join(f"{f} TEXT" for f in svc.DB_FIELDS if f not in
                         {"facility_key","coordinate_status","dedupe_status"})
        self.execute(f"""CREATE TABLE {model.TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT, facility_key TEXT NOT NULL UNIQUE,
            {fields}, is_active INTEGER DEFAULT 1,
            coordinate_status TEXT DEFAULT 'not_imported',dedupe_status TEXT DEFAULT 'unique',
            latitude REAL,longitude REAL,coordinate_source_url TEXT,coordinate_checked_on TEXT,
            emergency_status TEXT DEFAULT 'unknown',emergency_source_url TEXT,emergency_checked_on TEXT)""")
        self.store=model.HospitalDirectoryStore(lambda:ConnectionAdapter(self.path))

    def execute(self,sql,args=()):
        # Explicit close prevents WinError 32 on temporary SQLite files.
        with closing(sqlite3.connect(self.path)) as conn:
            with conn:
                return conn.execute(sql,args).fetchall()

    def test_initial_import_and_repeat(self):
        self.assertEqual(self.store.import_records(self.rows)["inserted"],507)
        self.assertEqual(self.store.counts(),{"stored":507,"searchable":493,"review_pending":14})
        self.assertEqual(self.store.import_records(self.rows)["unchanged"],507)
        self.assertEqual(self.execute(f"SELECT COUNT(*) FROM {model.TABLE} WHERE latitude IS NOT NULL OR longitude IS NOT NULL"),[(0,)])
        self.assertEqual(self.execute(f"SELECT COUNT(*) FROM {model.TABLE} WHERE source_latitude IS NOT NULL"),[(359,)])

    def test_migrated_21_preserve_ids_and_activation(self):
        # Simulate rows already inserted by Phase 20.1, before the ALTER.
        columns=svc.DB_FIELDS[:12]
        for r in self.rows[:21]:
            d=r.as_dict()
            args=tuple(str(d[k]) if isinstance(d[k],date) else d[k] for k in columns)
            self.execute(f"INSERT INTO {model.TABLE} ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",args)
        ids=self.execute(f"SELECT id,facility_key FROM {model.TABLE} ORDER BY id")
        self.execute(f"UPDATE {model.TABLE} SET is_active=0 WHERE id=1")
        result=self.store.import_records(self.rows)
        self.assertEqual(result["inserted"],486)
        self.assertEqual(result["updated"],21)
        self.assertEqual(self.execute(f"SELECT id,facility_key FROM {model.TABLE} WHERE id<=21 ORDER BY id"),ids)
        self.assertEqual(self.store.count(),492)
        self.assertEqual(self.execute(f"SELECT is_active FROM {model.TABLE} WHERE id=1"),[(0,)])

    def test_owned_filters_and_pagination(self):
        self.store.import_records(self.rows)
        first=self.store.search(svc.search_criteria())
        second=self.store.search(svc.search_criteria(page=2))
        self.assertEqual(first["total"],493)
        self.assertEqual(len(first["rows"]),12)
        self.assertFalse({r["facility_key"] for r in first["rows"]}&{r["facility_key"] for r in second["rows"]})
        result=self.store.search(svc.search_criteria(district="Ernakulam",ownership="private"))
        self.assertEqual(result["total"],27) # Two Ernakulam private records are held for review.
        self.assertTrue(all(r["ownership"]=="private" and r["district"]=="Ernakulam" for r in result["rows"]))
        self.assertGreater(self.store.search(svc.search_criteria(q="686001"))["total"],0)
        for q in ("%","_","' OR 1=1 --"):
            self.assertEqual(self.store.search(svc.search_criteria(q=q))["total"],0)

    def test_public_projection_omits_review_and_raw_values(self):
        self.store.import_records(self.rows)
        flagged=next(r for r in self.rows if r.as_dict()["dedupe_status"]=="possible_duplicate_review")
        query=self.store.search(svc.search_criteria(q=flagged.as_dict()["name"]))
        self.assertNotIn(flagged.facility_key,{r["facility_key"] for r in query["rows"]})
        public=self.store.search(svc.search_criteria())["rows"][0]
        for field in ("source_latitude","source_longitude","directory_phone_raw","directory_email","source_notes"):
            self.assertNotIn(field,public)

    def test_future_verified_claims_unchanged_import(self):
        row=self.rows[0]
        self.store.import_records([row])
        self.execute(f"UPDATE {model.TABLE} SET latitude=9,longitude=76,emergency_status='listed_available'")
        self.assertEqual(self.store.import_records([row])["unchanged"],1)
        self.assertEqual(self.execute(f"SELECT latitude,longitude,emergency_status FROM {model.TABLE}"),
                         [(9.,76.,"listed_available")])

    def test_identity_change_invalidates_old_claims(self):
        row=self.rows[0]
        self.store.import_records([row])
        self.execute(f"UPDATE {model.TABLE} SET latitude=9,longitude=76,emergency_status='listed_available'")
        changed=svc.validate_row(dict(row.raw_dict(),address="Updated fixture address"))
        self.assertEqual(self.store.import_records([changed])["updated"],1)
        self.assertEqual(self.execute(f"SELECT latitude,longitude,emergency_status FROM {model.TABLE}"),
                         [(None,None,"unknown")])

    def test_stale_and_inactive_unchanged(self):
        row=self.rows[0]
        self.store.import_records([row])
        self.execute(f"UPDATE {model.TABLE} SET is_active=0")
        older=(date.fromisoformat(row.raw_dict()["source_checked_on"])-timedelta(days=1)).isoformat()
        stale=svc.validate_row(dict(row.raw_dict(),source_checked_on=older))
        self.assertEqual(self.store.import_records([stale])["skipped_stale"],1)
        self.assertEqual(self.store.count(),0)

    def test_cross_batch_collision_rollback(self):
        row=self.rows[0]
        self.store.import_records([row])
        alternate=svc.validate_row(dict(row.raw_dict(),facility_key="another-key"))
        with self.assertRaises(svc.DirectoryValidationError):
            self.store.import_records([alternate])
        self.assertEqual(self.store.count(),1)

    def test_atomic_database_failure(self):
        fail=self.rows[1].facility_key
        self.execute(f"""CREATE TRIGGER fail_insert BEFORE INSERT ON {model.TABLE}
                     WHEN NEW.facility_key='{fail}'
                     BEGIN SELECT RAISE(ABORT,'fixture failure'); END""")
        with self.assertRaises(model.DirectoryStorageError):
            self.store.import_records(self.rows[:2])
        self.assertEqual(self.store.counts()["stored"],0)

if __name__=="__main__":
    unittest.main()
