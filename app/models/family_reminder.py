"""Owner-scoped schedule and occurrence storage using the existing MySQL repository."""
from __future__ import annotations
import uuid
from .family_profile import FamilyProfileStore, FamilyNotFound, FamilyConflict, FamilyLimit
from ..services.family_profile_service import owner_id, valid_profile_id, MAX_VERSION
from ..services.family_reminder_service import (
    MAX_SCHEDULES, MAX_VIEW_DAYS, canonical_input, read_date, db_utc, aware_utc,
    due_at, matches_date, now_utc, read_utc,
)

COLUMNS = ("s.reminder_id,s.profile_id,s.kind,s.title,s.details,s.frequency,"
           "s.start_date,s.end_date,s.reminder_time,s.created_at_utc,s.stopped_at_utc,s.version,p.display_name")
JOIN = " FROM family_reminder_schedules s JOIN family_health_profiles p ON p.profile_id=s.profile_id "


class FamilyReminderStore(FamilyProfileStore):
    @staticmethod
    def _parent(cur, owner, profile_id, *, lock=False):
        if not valid_profile_id(profile_id):
            raise FamilyNotFound("Family profile not found.")
        cur.execute("SELECT profile_id,display_name,relationship FROM family_health_profiles "
                    "WHERE owner_user_id=%s AND profile_id=%s"+(" FOR UPDATE" if lock else ""),
                    (owner_id(owner),profile_id))
        row=cur.fetchone()
        if row is None:
            raise FamilyNotFound("Family profile not found.")
        return row

    @staticmethod
    def _schedule(cur, profile_id, reminder_id):
        if not valid_profile_id(reminder_id):
            raise FamilyNotFound("Reminder not found.")
        cur.execute("SELECT "+COLUMNS+JOIN+"WHERE s.profile_id=%s AND s.reminder_id=%s",(profile_id,reminder_id))
        row=cur.fetchone()
        if row is None:
            raise FamilyNotFound("Reminder not found.")
        return row

    def create(self, owner, profile_id, item, *, now=None):
        now=aware_utc(now if now is not None else now_utc())
        item=canonical_input(item,now=now)
        key=uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            self._parent(cur,owner,profile_id,lock=True)
            cur.execute("SELECT COUNT(*) AS total FROM family_reminder_schedules WHERE profile_id=%s",(profile_id,))
            if int(cur.fetchone()["total"])>=MAX_SCHEDULES:
                raise FamilyLimit("Reminder schedule limit reached.")
            cur.execute("INSERT INTO family_reminder_schedules "
                        "(reminder_id,profile_id,kind,title,details,frequency,start_date,end_date,reminder_time,created_at_utc) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                        (key,profile_id,item.kind,item.title,item.details,item.frequency,item.start_date,item.end_date,
                         item.reminder_time,db_utc(now)))
        return key

    def list_schedules(self, owner, profile_id=None):
        owner=owner_id(owner)
        with self._cursor() as cur:
            profile=self._parent(cur,owner,profile_id) if profile_id is not None else None
            where="p.owner_user_id=%s"+(" AND s.profile_id=%s" if profile is not None else "")
            args=(owner,profile_id) if profile is not None else (owner,)
            cur.execute("SELECT "+COLUMNS+JOIN+"WHERE "+where+
                        " ORDER BY s.created_at_utc DESC,s.reminder_id DESC",args)
            return profile,cur.fetchall()

    def calendar(self, owner, profile_id, start, end):
        start,end=read_date(start),read_date(end)
        if start>end or (end-start).days>=MAX_VIEW_DAYS:
            raise ValueError("Invalid calendar window.")
        owner=owner_id(owner)
        with self._cursor() as cur:
            profile=self._parent(cur,owner,profile_id) if profile_id is not None else None
            where="p.owner_user_id=%s"+(" AND s.profile_id=%s" if profile is not None else "")
            args=(owner,profile_id) if profile is not None else (owner,)
            cur.execute("SELECT "+COLUMNS+JOIN+"WHERE "+where+
                        " AND s.start_date <= %s AND s.end_date >= %s",(*args,end,start))
            schedules=cur.fetchall()
            cur.execute("SELECT c.reminder_id,c.occurrence_date,c.completed_at_utc "
                        "FROM family_reminder_completions c JOIN family_reminder_schedules s ON s.reminder_id=c.reminder_id "
                        "JOIN family_health_profiles p ON p.profile_id=s.profile_id WHERE "+where+
                        " AND c.occurrence_date BETWEEN %s AND %s",(*args,start,end))
            return profile,schedules,cur.fetchall()

    def get(self, owner, profile_id, reminder_id):
        with self._cursor() as cur:
            profile=self._parent(cur,owner,profile_id)
            return profile,self._schedule(cur,profile_id,reminder_id)

    def stop(self, owner, profile_id, reminder_id, version, *, now=None):
        version=self._version(version)
        if version==MAX_VERSION:
            raise FamilyConflict("Reminder version exhausted.")
        now=aware_utc(now if now is not None else now_utc())
        with self._cursor(write=True) as cur:
            self._parent(cur,owner,profile_id,lock=True)
            row=self._schedule(cur,profile_id,reminder_id)
            if row["version"]!=version or row["stopped_at_utc"] is not None:
                raise FamilyConflict("Reminder changed.")
            if now<read_utc(row["created_at_utc"]):
                raise FamilyConflict("Clock is before schedule creation.")
            cur.execute("UPDATE family_reminder_schedules SET stopped_at_utc=%s,version=version+1 "
                        "WHERE profile_id=%s AND reminder_id=%s AND version=%s AND stopped_at_utc IS NULL",
                        (db_utc(now),profile_id,reminder_id,version))
            if cur.rowcount!=1:
                raise FamilyConflict("Reminder changed.")

    def set_completion(self, owner, profile_id, reminder_id, day, *, complete, expected, now=None):
        if type(complete) is not bool or type(expected) is not bool or complete==expected:
            raise ValueError("Invalid completion action.")
        now=aware_utc(now if now is not None else now_utc())
        day=read_date(day)
        with self._cursor(write=True) as cur:
            self._parent(cur,owner,profile_id,lock=True)
            row=self._schedule(cur,profile_id,reminder_id)
            if not matches_date(row,day) or due_at(day,row["reminder_time"])>now:
                raise FamilyConflict("Occurrence is not due or does not exist.")
            cur.execute("SELECT completed_at_utc FROM family_reminder_completions "
                        "WHERE reminder_id=%s AND occurrence_date=%s",(reminder_id,day))
            existing=cur.fetchone()
            if (existing is not None)!=expected:
                raise FamilyConflict("Completion changed. Refresh and retry.")
            if complete:
                cur.execute("INSERT INTO family_reminder_completions "
                            "(reminder_id,occurrence_date,completed_at_utc) VALUES (%s,%s,%s)",
                            (reminder_id,day,db_utc(now)))
            else:
                cur.execute("DELETE FROM family_reminder_completions WHERE reminder_id=%s AND occurrence_date=%s",
                            (reminder_id,day))
                if cur.rowcount!=1:
                    raise FamilyConflict("Completion changed.")
