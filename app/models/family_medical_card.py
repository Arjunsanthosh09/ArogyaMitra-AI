"""Owner-scoped family card repository, sharing existing MySQL connection handling."""
from __future__ import annotations
from .family_profile import FamilyProfileStore, FamilyNotFound, FamilyConflict
from ..services.family_profile_service import owner_id, valid_profile_id, MAX_VERSION
from ..services.family_medical_card_service import CONTACT_FIELDS, canonical_contacts
from ..services.family_medical_history_service import MAX_RECORDS

CONTACT_COLUMNS = ", ".join(CONTACT_FIELDS)


class FamilyMedicalCardStore(FamilyProfileStore):
    @staticmethod
    def _parent(cur, owner, profile_id, *, lock=False):
        if not valid_profile_id(profile_id):
            raise FamilyNotFound("Family profile not found.")
        cur.execute(
            "SELECT profile_id,display_name,relationship,age_years,gender,blood_group "
            "FROM family_health_profiles WHERE owner_user_id=%s AND profile_id=%s"
            + (" FOR UPDATE" if lock else ""), (owner_id(owner), profile_id))
        profile = cur.fetchone()
        if profile is None:
            raise FamilyNotFound("Family profile not found.")
        return profile

    @staticmethod
    def _contacts(cur, profile_id):
        cur.execute(f"SELECT profile_id,{CONTACT_COLUMNS},version,updated_at "
                    "FROM family_medical_cards WHERE profile_id=%s", (profile_id,))
        return cur.fetchone()

    def get_contacts(self, owner, profile_id):
        with self._cursor() as cur:
            profile = self._parent(cur, owner, profile_id)
            return profile, self._contacts(cur, profile_id)

    def get_snapshot(self, owner, profile_id):
        with self._cursor() as cur:
            # All child records are selected only after checking ownership.
            profile = self._parent(cur, owner, profile_id)
            contacts = self._contacts(cur, profile_id)
            cur.execute(
                "SELECT profile_id,title,category,status,event_date FROM family_medical_history "
                "WHERE profile_id=%s ORDER BY event_date IS NULL,event_date DESC,created_at DESC,record_id DESC LIMIT %s",
                (profile_id, MAX_RECORDS))
            return profile, cur.fetchall(), contacts

    def save_contacts(self, owner, profile_id, version, contacts):
        if type(version) is not int or not 0 <= version < MAX_VERSION:
            raise FamilyConflict("Invalid or exhausted contact version.")
        contacts = canonical_contacts(contacts)
        values = tuple(getattr(contacts, field) for field in CONTACT_FIELDS)
        with self._cursor(write=True) as cur:
            self._parent(cur, owner, profile_id, lock=True)
            existing = self._contacts(cur, profile_id)
            if version == 0:
                if existing is not None:
                    raise FamilyConflict("Contact settings changed.")
                cur.execute(f"INSERT INTO family_medical_cards (profile_id,{CONTACT_COLUMNS}) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s)", (profile_id, *values))
            else:
                if existing is None or existing["version"] != version:
                    raise FamilyConflict("Contact settings changed.")
                setters = ",".join(f"{key}=%s" for key in CONTACT_FIELDS)
                cur.execute(f"UPDATE family_medical_cards SET {setters},version=version+1 "
                            "WHERE profile_id=%s AND version=%s", (*values, profile_id, version))
                if cur.rowcount != 1:
                    raise FamilyConflict("Contact settings changed.")
