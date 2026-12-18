"""MySQL repository for non-personal Kerala hospital directory records."""
from __future__ import annotations

from contextlib import contextmanager

from ..services.hospital_directory_service import (
    FIELDS, PAGE_SIZE, FacilityInput, DirectorySearch, escape_like,
    search_criteria, validate_row,
)

TABLE = "hospital_directory_facilities"
PUBLIC_FIELDS = ("facility_key,name,district,locality,address,facility_type,ownership,"
                 "directory_phone,source_url,source_reference,source_snapshot,source_checked_on")
UPDATE_FIELDS = FIELDS[1:]


class DirectoryStorageError(RuntimeError):
    pass


class HospitalDirectoryStore:
    def __init__(self, connection_factory=None):
        self.connection_factory = connection_factory or self._connect

    @staticmethod
    def _connect():
        # Same MySQL configuration already used by the assessment and chatbot.
        from flask import current_app
        from .research_assessment import connection_settings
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
        filters = search_criteria(filters.q, filters.district, filters.facility_type, filters.page)
        where, args = ["is_active=1"], []
        if filters.district:
            where.append("district=%s")
            args.append(filters.district)
        if filters.facility_type:
            where.append("facility_type=%s")
            args.append(filters.facility_type)
        if filters.q:
            where.append("(name LIKE %s ESCAPE '!' OR locality LIKE %s ESCAPE '!' OR address LIKE %s ESCAPE '!')")
            term = "%" + escape_like(filters.q) + "%"
            args.extend([term] * 3)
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

    def import_records(self, records):
        """Atomic idempotent import; no deletes or activation changes.

        Rechecks data, rejects stale source dates, skips exact repeated rows.
        The initial importer does not accept any emergency or coordinate claims.
        Identity/address changes invalidate previous claims.
        """
        records = list(records)
        if not records or len(records) > 5000 or not all(isinstance(r, FacilityInput) for r in records):
            raise ValueError("Invalid directory import")
        seen, identities = set(), set()
        for row in records:
            data = dict(zip(FIELDS, row.values()))
            data["directory_phone"] = data["directory_phone"] or ""
            data["source_checked_on"] = data["source_checked_on"].isoformat()
            identity = (row.district.casefold(), row.name.casefold(), row.locality.casefold())
            if validate_row(data) != row or row.facility_key in seen or identity in identities:
                raise ValueError("Invalid or duplicate directory record")
            seen.add(row.facility_key)
            identities.add(identity)
        stats = {"inserted": 0, "updated": 0, "unchanged": 0, "skipped_stale": 0}
        with self.cursor(write=True) as cur:
            for record in records:
                incoming = dict(zip(FIELDS, record.values()))
                cur.execute(f"SELECT {','.join(FIELDS)} FROM {TABLE} WHERE facility_key=%s FOR UPDATE",
                            (record.facility_key,))
                old = cur.fetchone()
                if old is None:
                    placeholders = ",".join(["%s"] * len(FIELDS))
                    cur.execute(f"INSERT INTO {TABLE} ({','.join(FIELDS)}) VALUES ({placeholders})", record.values())
                    stats["inserted"] += 1
                    continue
                if str(old["source_checked_on"]) > record.source_checked_on.isoformat():
                    stats["skipped_stale"] += 1
                    continue
                equal = all((str(old[k]) == str(incoming[k]) if k == "source_checked_on"
                             else old[k] == incoming[k]) for k in FIELDS)
                if equal:
                    stats["unchanged"] += 1
                    continue
                # A changed public identity/address invalidates future location
                # and service checks. Never silently retain stale claims.
                changed_identity = any(old[k] != incoming[k] for k in
                                       ("name", "district", "locality", "address"))
                assignments = ",".join(f"{k}=%s" for k in UPDATE_FIELDS)
                if changed_identity:
                    assignments += (",latitude=NULL,longitude=NULL,coordinate_source_url=NULL,"
                                    "coordinate_checked_on=NULL,emergency_status='unknown',"
                                    "emergency_source_url=NULL,emergency_checked_on=NULL")
                cur.execute(f"UPDATE {TABLE} SET {assignments} WHERE facility_key=%s",
                            tuple(incoming[k] for k in UPDATE_FIELDS) + (record.facility_key,))
                stats["updated"] += 1
        return stats

    def count(self):
        with self.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) AS total FROM {TABLE} WHERE is_active=1")
            return int(cur.fetchone()["total"])
