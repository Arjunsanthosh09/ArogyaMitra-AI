"""Owner-scoped, bounded MySQL activity history. No real dispatch or medical data."""
from __future__ import annotations
import uuid
from .family_profile import FamilyProfileStore, FamilyNotFound, FamilyLimit
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.emergency_sos_service import (
    MAX_EVENTS, PAGE_SIZE, parse_action, parse_page, utc_for_db, now_utc, scope_key,
)


class EmergencySOSStore(FamilyProfileStore):
    @staticmethod
    def _profile(cur, owner, profile_id, *, lock=False):
        scope_key(profile_id)
        if profile_id is not None:
            cur.execute(
                "SELECT profile_id FROM family_health_profiles "
                "WHERE owner_user_id=%s AND profile_id=%s" + (" FOR UPDATE" if lock else ""),
                (owner, profile_id),
            )
            if cur.fetchone() is None:
                raise FamilyNotFound("Family profile not found.")

    @staticmethod
    def _scope(owner, profile_id):
        owner = owner_id(owner)
        scope_key(profile_id)
        # SQL predicates are chosen from fixed strings, never user input.
        if profile_id is None:
            return "owner_user_id=%s AND profile_id IS NULL", (owner,)
        return "owner_user_id=%s AND profile_id=%s", (owner, profile_id)

    def record(self, owner, profile_id, action, *, now=None):
        owner = owner_id(owner)
        scope_key(profile_id)
        action = parse_action(action)
        stamp = utc_for_db(now if now is not None else now_utc())
        event = uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            # Serialize the per-owner cap; acquire account before profile lock.
            cur.execute("SELECT id FROM users WHERE id=%s FOR UPDATE", (owner,))
            if cur.fetchone() is None:
                raise FamilyNotFound("Account not found.")
            self._profile(cur, owner, profile_id, lock=True)
            cur.execute("SELECT COUNT(*) AS total FROM emergency_sos_activity WHERE owner_user_id=%s", (owner,))
            if int(cur.fetchone()["total"]) >= MAX_EVENTS:
                raise FamilyLimit("Practice history limit reached.")
            cur.execute(
                "INSERT INTO emergency_sos_activity "
                "(event_id,owner_user_id,profile_id,action_code,created_at_utc) "
                "VALUES (%s,%s,%s,%s,%s)",
                (event, owner, profile_id, action, stamp),
            )
        return event

    def history(self, owner, profile_id, page=1):
        where, args = self._scope(owner, profile_id)
        if type(page) is not int:
            raise ValueError("Invalid page.")
        page = parse_page(str(page))
        with self._cursor() as cur:
            self._profile(cur, args[0], profile_id)
            cur.execute("SELECT COUNT(*) AS total FROM emergency_sos_activity WHERE " + where, args)
            total = int(cur.fetchone()["total"])
            cur.execute(
                "SELECT event_id,action_code,created_at_utc FROM emergency_sos_activity WHERE " + where
                + " ORDER BY created_at_utc DESC,event_id DESC LIMIT %s OFFSET %s",
                (*args, PAGE_SIZE, (page-1)*PAGE_SIZE),
            )
            rows = cur.fetchall()
        return total, rows

    def delete(self, owner, profile_id, event_id):
        where, args = self._scope(owner, profile_id)
        if not valid_profile_id(event_id):
            raise FamilyNotFound("Activity not found.")
        with self._cursor(write=True) as cur:
            self._profile(cur, args[0], profile_id, lock=True)
            cur.execute("DELETE FROM emergency_sos_activity WHERE " + where + " AND event_id=%s",
                        (*args, event_id))
            if cur.rowcount != 1:
                raise FamilyNotFound("Activity not found.")
