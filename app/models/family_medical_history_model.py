"""Family-scoped repository using Phase 21.1's MySQL connection and transaction handling."""
from __future__ import annotations
import uuid
from .family_profile import (FamilyProfileStore, FamilyNotFound, FamilyConflict, FamilyLimit)
from ..services.family_profile_service import owner_id, valid_profile_id, MAX_VERSION
from ..services.family_medical_history_service import MAX_RECORDS, canonical_input

COLUMNS = ("record_id, profile_id, title, category, status, event_date, notes, "
           "version, created_at, updated_at")


class FamilyHistoryStore(FamilyProfileStore):
    """Use the parent store's connection/cursor helpers; do not reuse personal health history."""

    @staticmethod
    def _parent(cur, owner, profile_id, *, lock=False):
        if not valid_profile_id(profile_id):
            raise FamilyNotFound("Family profile not found.")
        # The owner check and record operations share a single transaction.
        cur.execute(
            "SELECT profile_id, display_name, relationship FROM family_health_profiles "
            "WHERE owner_user_id=%s AND profile_id=%s" + (" FOR UPDATE" if lock else ""),
            (owner_id(owner), profile_id),
        )
        profile = cur.fetchone()
        if profile is None:
            raise FamilyNotFound("Family profile not found.")
        return profile

    @staticmethod
    def _record_id(record_id):
        if not valid_profile_id(record_id):
            raise FamilyNotFound("History record not found.")
        return record_id

    @staticmethod
    def _history_values(record):
        item = canonical_input(record)
        return (item.title, item.category, item.status, item.event_date, item.notes)

    def list_records(self, owner, profile_id):
        with self._cursor() as cur:
            profile = self._parent(cur, owner, profile_id)
            cur.execute(
                f"SELECT {COLUMNS} FROM family_medical_history WHERE profile_id=%s "
                "ORDER BY event_date IS NULL, event_date DESC, created_at DESC, record_id DESC LIMIT %s",
                (profile_id, MAX_RECORDS),
            )
            return profile, cur.fetchall()

    def get_record(self, owner, profile_id, record_id):
        record_id = self._record_id(record_id)
        with self._cursor() as cur:
            profile = self._parent(cur, owner, profile_id)
            cur.execute(
                f"SELECT {COLUMNS} FROM family_medical_history WHERE profile_id=%s AND record_id=%s",
                (profile_id, record_id),
            )
            record = cur.fetchone()
            if record is None:
                raise FamilyNotFound("History record not found.")
            return profile, record

    def create_record(self, owner, profile_id, record):
        values = self._history_values(record)
        record_id = uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            # Serialize per-profile additions and deletion against the parent row.
            self._parent(cur, owner, profile_id, lock=True)
            cur.execute("SELECT COUNT(*) AS total FROM family_medical_history WHERE profile_id=%s", (profile_id,))
            if int(cur.fetchone()["total"]) >= MAX_RECORDS:
                raise FamilyLimit("Family history record limit reached.")
            cur.execute(
                "INSERT INTO family_medical_history "
                "(record_id,profile_id,title,category,status,event_date,notes) VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (record_id, profile_id, *values),
            )
        return record_id

    def update_record(self, owner, profile_id, record_id, version, record):
        record_id = self._record_id(record_id)
        version = self._version(version)
        if version == MAX_VERSION:
            raise FamilyConflict("Maximum record version reached.")
        values = self._history_values(record)
        with self._cursor(write=True) as cur:
            self._parent(cur, owner, profile_id, lock=True)
            cur.execute(
                "UPDATE family_medical_history SET title=%s,category=%s,status=%s,event_date=%s,notes=%s,"
                "version=version+1 WHERE profile_id=%s AND record_id=%s AND version=%s",
                (*values, profile_id, record_id, version),
            )
            if cur.rowcount != 1:
                raise FamilyConflict("Record changed or is no longer available.")

    def delete_record(self, owner, profile_id, record_id, version):
        record_id = self._record_id(record_id)
        version = self._version(version)
        with self._cursor(write=True) as cur:
            self._parent(cur, owner, profile_id, lock=True)
            cur.execute(
                "DELETE FROM family_medical_history WHERE profile_id=%s AND record_id=%s AND version=%s",
                (profile_id, record_id, version),
            )
            if cur.rowcount != 1:
                raise FamilyConflict("Record changed or is no longer available.")
