"""Owner-scoped MySQL repository. No automatic DDL or patient-record changes."""
from __future__ import annotations

from contextlib import contextmanager
import uuid

from ..services.family_profile_service import (
    MAX_PROFILES, MAX_VERSION, canonical_input, owner_id, valid_profile_id,
)


class FamilyStorageError(RuntimeError):
    pass


class FamilyNotFound(FamilyStorageError):
    pass


class FamilyConflict(FamilyStorageError):
    pass


class FamilyLimit(FamilyStorageError):
    pass


COLUMNS = ("profile_id, display_name, relationship, age_years, gender, "
           "blood_group, version, created_at, updated_at")


class FamilyProfileStore:
    def __init__(self, connection_factory=None):
        self.connection_factory = connection_factory or self._connect

    @staticmethod
    def _connect():
        # Reuse the working DB configuration from the research assessment module.
        from flask import current_app
        from .research_assessment import connection_settings
        import mysql.connector
        settings = connection_settings(current_app.config)
        settings["autocommit"] = False
        return mysql.connector.connect(**settings)

    @contextmanager
    def _cursor(self, *, write=False):
        connection = cursor = None
        try:
            connection = self.connection_factory()
            cursor = connection.cursor(dictionary=True)
            yield cursor
            if write:
                connection.commit()
        except Exception as exc:
            if connection is not None:
                try:
                    connection.rollback()
                except Exception:
                    pass
            if isinstance(exc, FamilyStorageError):
                raise
            raise FamilyStorageError("Family profile storage unavailable.") from exc
        finally:
            if cursor is not None:
                try:
                    cursor.close()
                except Exception:
                    pass
            if connection is not None:
                try:
                    connection.close()
                except Exception:
                    pass

    @staticmethod
    def _key(profile_id):
        if not valid_profile_id(profile_id):
            raise FamilyNotFound("Profile not found.")
        return profile_id

    @staticmethod
    def _version(version):
        if type(version) is not int or not 1 <= version <= MAX_VERSION:
            raise FamilyConflict("Invalid profile version.")
        return version

    @staticmethod
    def _values(profile):
        p = canonical_input(profile)
        return (p.display_name, p.relationship, p.age_years, p.gender, p.blood_group)

    def list(self, owner):
        owner = owner_id(owner)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {COLUMNS} FROM family_health_profiles "
                "WHERE owner_user_id=%s ORDER BY updated_at DESC, profile_id DESC LIMIT %s",
                (owner, MAX_PROFILES),
            )
            return cur.fetchall()

    def get(self, owner, profile_id):
        owner, profile_id = owner_id(owner), self._key(profile_id)
        with self._cursor() as cur:
            cur.execute(
                f"SELECT {COLUMNS} FROM family_health_profiles WHERE owner_user_id=%s AND profile_id=%s",
                (owner, profile_id),
            )
            row = cur.fetchone()
        if row is None:
            raise FamilyNotFound("Profile not found.")
        return row

    def create(self, owner, profile):
        owner = owner_id(owner)
        values = self._values(profile)
        profile_id = uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            # Serialize additions for the same owner to enforce the list limit.
            cur.execute("SELECT id FROM users WHERE id=%s FOR UPDATE", (owner,))
            if cur.fetchone() is None:
                raise FamilyNotFound("Account not found.")
            cur.execute("SELECT COUNT(*) AS total FROM family_health_profiles WHERE owner_user_id=%s",
                        (owner,))
            if int(cur.fetchone()["total"]) >= MAX_PROFILES:
                raise FamilyLimit("Family profile limit reached.")
            cur.execute(
                "INSERT INTO family_health_profiles "
                "(profile_id,owner_user_id,display_name,relationship,age_years,gender,blood_group) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s)",
                (profile_id, owner, *values),
            )
        return profile_id

    def update(self, owner, profile_id, version, profile):
        owner, profile_id = owner_id(owner), self._key(profile_id)
        version = self._version(version)
        values = self._values(profile)
        if version == MAX_VERSION:
            raise FamilyConflict("Cannot update this profile version.")
        with self._cursor(write=True) as cur:
            cur.execute(
                "UPDATE family_health_profiles SET display_name=%s,relationship=%s,age_years=%s,"
                "gender=%s,blood_group=%s,version=version+1 WHERE owner_user_id=%s AND profile_id=%s AND version=%s",
                (*values, owner, profile_id, version),
            )
            if cur.rowcount != 1:
                raise FamilyConflict("Profile changed or is no longer available.")

    def delete(self, owner, profile_id, version):
        owner, profile_id = owner_id(owner), self._key(profile_id)
        version = self._version(version)
        with self._cursor(write=True) as cur:
            cur.execute(
                "DELETE FROM family_health_profiles WHERE owner_user_id=%s AND profile_id=%s AND version=%s",
                (owner, profile_id, version),
            )
            if cur.rowcount != 1:
                raise FamilyConflict("Profile changed or is no longer available.")
