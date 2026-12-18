"""MySQL repository for non-personal Kerala hospital directory records."""
from __future__ import annotations

from contextlib import contextmanager
from collections import defaultdict

from ..services.hospital_directory_service import (
    DB_FIELDS, PAGE_SIZE, DirectorySearch, escape_like,
    search_criteria, validate_batch, DirectoryValidationError,
)

TABLE = "hospital_directory_facilities"
PUBLIC_FIELDS = ("facility_key,name,district,locality,address,pincode,facility_type,ownership,"
                 "directory_phone,alt_phone,phone_status,address_quality,source_url,source_reference,"
                 "source_snapshot,source_checked_on")
UPDATE_FIELDS = DB_FIELDS[1:]
PUBLIC_PREDICATE = "is_active=1 AND dedupe_status='unique'"


class DirectoryStorageError(RuntimeError):
    pass


class HospitalDirectoryStore:
    def __init__(self, connection_factory=None):
        self.connection_factory = connection_factory or self._connect

    @staticmethod
    def _connect():
        # Same MySQL configuration already used by the assessment and chatbot.
        from flask import current_app
        from ..models.research_assessment import connection_settings
        import mysql.connector
        settings = connection_settings(current_app.config)
        settings["autocommit"] = False
        return mysql.connector.connect(**settings)

    @contextmanager
    def cursor(self, *, write=False):
        conn = cur = None
        try:
            conn = self.connection_factory()
            cur = conn.cursor(dictionary=True)
            yield cur
            if write:
                conn.commit()
        except Exception as exc:
            if conn is not None and write:
                try:
                    conn.rollback()
                except Exception:
                    pass
            if isinstance(exc, DirectoryValidationError):
                raise
            raise DirectoryStorageError("Hospital directory operation failed.") from exc
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def search(self, filters):
        if not isinstance(filters, DirectorySearch):
            raise ValueError("Invalid directory search")
        filters = search_criteria(filters.q, filters.district, filters.facility_type, filters.page, filters.ownership)
        where, args = [PUBLIC_PREDICATE], []
        if filters.district:
            where.append("district=%s")
            args.append(filters.district)
        if filters.facility_type:
            where.append("facility_type=%s")
            args.append(filters.facility_type)
        if filters.ownership:
            where.append("ownership=%s")
            args.append(filters.ownership)
        if filters.q:
            where.append("(name LIKE %s ESCAPE '!' OR locality LIKE %s ESCAPE '!' OR address LIKE %s ESCAPE '!' OR pincode LIKE %s ESCAPE '!')")
            term = "%" + escape_like(filters.q) + "%"
            args.extend([term] * 4)
        condition = " AND ".join(where)
        with self.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS total FROM {TABLE} WHERE {condition}", tuple(args))
            total = int(cur.fetchone()["total"])
            cur.execute(
                f"SELECT {PUBLIC_FIELDS} FROM {TABLE} WHERE {condition} "
                "ORDER BY district ASC,name ASC,facility_key ASC LIMIT %s OFFSET %s",
                tuple(args) + (PAGE_SIZE, (filters.page - 1) * PAGE_SIZE),
            )
            return {"total": total, "rows": cur.fetchall(),
                    "page": filters.page, "page_size": PAGE_SIZE}

    @staticmethod
    def _equal(old, incoming, field):
        # MySQL returns DECIMAL and DATE values; SQLite fixtures use strings.
        if field in {"source_checked_on", "source_latitude", "source_longitude"}:
            return str(old[field]) == str(incoming[field])
        return old[field] == incoming[field]

    @staticmethod
    def _check_projected(rows):
        """Reject exact duplicate keys/identities and unreviewed shared contacts
        across both incoming records and existing rows. No auto-merge."""
        identities, phones = set(), defaultdict(set)
        flagged = {r["facility_key"] for r in rows if r["dedupe_status"] == "possible_duplicate_review"}
        for row in rows:
            identity = tuple(row[k].casefold() for k in ("district", "name", "locality"))
            if identity in identities:
                raise DirectoryValidationError("Existing/incoming directory identity collision; review keys")
            identities.add(identity)
            for phone in {row["directory_phone"], row["alt_phone"]} - {None, ""}:
                phones[phone].add(row["facility_key"])
        if any(not keys <= flagged for keys in phones.values() if len(keys)>1):
            raise DirectoryValidationError("Shared directory contact requires duplicate review")

    def import_records(self, records):
        """Atomic V2 import, preserving IDs, manual activation, and independent
        verified location fields unless changed source identity/location invalidates them.
        Candidate coordinates are never inserted into verified latitude/longitude."""
        records = validate_batch(list(records))
        stats = {"inserted":0,"updated":0,"unchanged":0,"skipped_stale":0}
        with self.cursor(write=True) as cur:
            # Lock existing rows so batch validation sees a consistent directory.
            # Intended for one local administrator, not concurrent imports.
            cur.execute(f"SELECT {','.join(DB_FIELDS)} FROM {TABLE} FOR UPDATE")
            existing = {row["facility_key"]:row for row in cur.fetchall()}
            projected = dict(existing)
            pending = []
            for record in records:
                incoming = record.as_dict()
                key = record.facility_key
                old = existing.get(key)
                if old is not None and str(old["source_checked_on"]) > incoming["source_checked_on"].isoformat():
                    stats["skipped_stale"] += 1
                    continue
                projected[key] = incoming
                if old is not None and all(self._equal(old,incoming,k) for k in DB_FIELDS):
                    stats["unchanged"] += 1
                    continue
                pending.append((old,incoming))
            self._check_projected(list(projected.values()))

            for old,incoming in pending:
                if old is None:
                    placeholders = ",".join(["%s"]*len(DB_FIELDS))
                    cur.execute(f"INSERT INTO {TABLE} ({','.join(DB_FIELDS)}) VALUES ({placeholders})",
                                tuple(incoming[k] for k in DB_FIELDS))
                    stats["inserted"] += 1
                    continue
                # A material change invalidates separately reviewed claims.
                identity_changed = any(not self._equal(old,incoming,k) for k in
                    ("name","district","locality","address","pincode","facility_type","ownership"))
                coordinates_changed = any(not self._equal(old,incoming,k) for k in
                    ("source_latitude","source_longitude","coordinate_status"))
                assignments = ",".join(f"{k}=%s" for k in UPDATE_FIELDS)
                if identity_changed or coordinates_changed:
                    assignments += (",latitude=NULL,longitude=NULL,coordinate_source_url=NULL,"
                                    "coordinate_checked_on=NULL")
                if identity_changed:
                    assignments += (",emergency_status='unknown',emergency_source_url=NULL,"
                                    "emergency_checked_on=NULL")
                cur.execute(f"UPDATE {TABLE} SET {assignments} WHERE facility_key=%s",
                            tuple(incoming[k] for k in UPDATE_FIELDS)+(incoming["facility_key"],))
                stats["updated"] += 1
        return stats

    def count(self):
        """Count only public-eligible active entries."""
        with self.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS total FROM {TABLE} WHERE {PUBLIC_PREDICATE}")
            return int(cur.fetchone()["total"])

    def counts(self):
        with self.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS stored, "
                        f"COALESCE(SUM(CASE WHEN {PUBLIC_PREDICATE} THEN 1 ELSE 0 END),0) AS searchable,"
                        "COALESCE(SUM(CASE WHEN dedupe_status='possible_duplicate_review' THEN 1 ELSE 0 END),0) AS review_pending "
                        f"FROM {TABLE}")
            return {k:int(v) for k,v in cur.fetchone().items()}
