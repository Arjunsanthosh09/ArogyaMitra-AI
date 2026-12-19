"""Fixed-IST calendar scheduling and owner-recorded completion analytics."""
from __future__ import annotations
from calendar import monthrange
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import re
from .family_medical_history_service import clean_text
from .family_profile_service import valid_profile_id

IST = timezone(timedelta(hours=5, minutes=30), "IST")
UTC = timezone.utc
KINDS = {"medication": "Medication", "appointment": "Doctor appointment",
         "follow_up": "Follow-up", "health_check": "Health check-up", "lab_test": "Laboratory test"}
FREQUENCIES = {"once": "One-time", "daily": "Daily", "weekly": "Weekly", "monthly": "Monthly"}
STATUSES = {"upcoming": "Upcoming", "pending": "Pending", "overdue": "Overdue",
            "missed": "Missed", "completed": "Completed"}
FIELDS = ("kind", "title", "details", "frequency", "start_date", "end_date", "reminder_time")
MAX_SCHEDULES = 120  # includes archived schedules; never silently delete history
MAX_DURATION_DAYS = 366
PAGE_SIZE = 30
MAX_VIEW_DAYS = 31
MIN_DATE, MAX_DATE = date(2000,1,1), date(2099,12,31)
DATE_RE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
TIME_RE = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")


@dataclass(frozen=True)
class ReminderInput:
    kind: str
    title: str
    details: str | None
    frequency: str
    start_date: date
    end_date: date
    reminder_time: str


def now_utc():
    return datetime.now(UTC)


def aware_utc(value):
    if not isinstance(value, datetime) or value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Expected an aware datetime.")
    return value.astimezone(UTC)


def db_utc(value):
    """MySQL DATETIME stores UTC explicitly, independent of connection timezone."""
    return aware_utc(value).replace(tzinfo=None)


def read_utc(value):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        raise ValueError("Invalid timestamp.")
    return value.replace(tzinfo=UTC) if value.tzinfo is None else aware_utc(value)


def read_date(value):
    if type(value) is date:
        parsed = value
    elif isinstance(value, str) and DATE_RE.fullmatch(value):
        parsed = date.fromisoformat(value)
    else:
        raise ValueError("Invalid date.")
    if not MIN_DATE <= parsed <= MAX_DATE:
        raise ValueError("Date outside allowed range.")
    return parsed


def today_ist(now):
    return aware_utc(now).astimezone(IST).date()


def due_at(day, reminder_time):
    day = read_date(day)
    if not isinstance(reminder_time, str) or not TIME_RE.fullmatch(reminder_time):
        raise ValueError("Invalid reminder time.")
    hh, mm = map(int, reminder_time.split(":"))
    return datetime.combine(day, time(hh, mm), tzinfo=IST).astimezone(UTC)


def blank_form(now):
    local = aware_utc(now).astimezone(IST)
    suggested = local.replace(second=0, microsecond=0) + timedelta(minutes=5)
    day = suggested.date().isoformat()
    return dict(kind="medication", title="", details="", frequency="once",
                start_date=day, end_date="", reminder_time=suggested.strftime("%H:%M"))


def parse_reminder(raw, *, now):
    if not isinstance(raw, Mapping) or set(raw) != set(FIELDS):
        return None, {"general": "Unexpected reminder fields."}
    if any(not isinstance(raw[k], str) for k in FIELDS):
        return None, {"general": "Invalid reminder fields."}
    errors = {}
    if raw["kind"] not in KINDS:
        errors["kind"] = "Choose a valid reminder category."
    if raw["frequency"] not in FREQUENCIES:
        errors["frequency"] = "Choose a recurrence."
    title = details = ""
    for key, limit, optional in (("title",120,False),("details",500,True)):
        try:
            value = clean_text(raw[key], multiline=optional)
            if len(value) > limit or (not optional and (not value or not any(c.isalnum() for c in value))):
                raise ValueError()
            if key == "title":
                title = value
            else:
                details = value
        except ValueError:
            errors[key] = f"Enter {'up to' if optional else '1 to'} {limit} supported characters."
    start = end = None
    try:
        start = read_date(raw["start_date"])
        if start > today_ist(now) + timedelta(days=366):
            raise ValueError()
    except ValueError:
        errors["start_date"] = "Choose a valid start date within the next 366 days."
    if raw["frequency"] == "once":
        # One-time always has exactly one occurrence.
        end = start
        if raw["end_date"] not in ("", raw["start_date"]):
            errors["end_date"] = "For a one-time reminder, the end date must equal the start date."
    else:
        try:
            end = read_date(raw["end_date"])
        except ValueError:
            errors["end_date"] = "Choose an end date for the recurring schedule."
    if start and end and (end < start or (end-start).days > MAX_DURATION_DAYS):
        errors["end_date"] = "End date must be on or after the start, within 366 days."
    if not TIME_RE.fullmatch(raw["reminder_time"]):
        errors["reminder_time"] = "Choose a time in HH:MM (IST)."
    elif start:
        if due_at(start,raw["reminder_time"]) < aware_utc(now).replace(second=0,microsecond=0):
            errors["start_date"] = "Choose the current minute or a future date and time."
    if errors:
        return None, errors
    return ReminderInput(raw["kind"], title, details or None, raw["frequency"], start, end, raw["reminder_time"]), {}


def canonical_input(item, *, now):
    if not isinstance(item, ReminderInput) or type(item.start_date) is not date or type(item.end_date) is not date:
        raise ValueError("Invalid reminder.")
    raw = dict(kind=item.kind,title=item.title,details=item.details or "",frequency=item.frequency,
               start_date=item.start_date.isoformat(),end_date=item.end_date.isoformat(),reminder_time=item.reminder_time)
    parsed, errors = parse_reminder(raw, now=now)
    if errors or parsed != item:
        raise ValueError("Invalid reminder.")
    return item


def matches_date(schedule, day):
    day = read_date(day)
    start,end = read_date(schedule["start_date"]),read_date(schedule["end_date"])
    if not start <= day <= end:
        return False
    freq = schedule["frequency"]
    if freq == "once":
        matches = day == start
    elif freq == "daily":
        matches = True
    elif freq == "weekly":
        matches = (day-start).days % 7 == 0
    elif freq == "monthly":
        # Anchor to original day; clamp February etc. without drifting into later months.
        matches = day.day == min(start.day, monthrange(day.year,day.month)[1])
    else:
        raise ValueError("Invalid frequency.")
    if not matches:
        return False
    stop = schedule.get("stopped_at_utc")
    return stop is None or due_at(day,schedule["reminder_time"]) < read_utc(stop)


def occurrence(schedule, day, completed_at, *, now):
    if not matches_date(schedule,day):
        return None
    due = due_at(day,schedule["reminder_time"])
    now = aware_utc(now)
    if completed_at is not None:
        marked = read_utc(completed_at)
        if marked < due:
            raise ValueError("Completion outside valid time range.")
        status = "completed"
    elif day < today_ist(now):
        status = "missed"
    elif day > today_ist(now):
        status = "upcoming"
    elif due > now:
        status = "pending"
    else:
        status = "overdue"
    return {
        "reminder_id":schedule["reminder_id"],"profile_id":schedule["profile_id"],
        "profile_name":schedule["display_name"],"kind":schedule["kind"],"title":schedule["title"],
        "details":schedule["details"],"frequency":schedule["frequency"],"day":day,
        "time":schedule["reminder_time"],"due_epoch":int(due.timestamp()),"status":status,
        "completed_at":read_utc(completed_at).astimezone(IST).strftime("%d %b %Y, %H:%M IST") if completed_at else None,
        "can_complete":due <= now and status != "completed", "can_undo":status == "completed",
    }


def expand(schedules, completions, start, end, *, now):
    start,end=read_date(start),read_date(end)
    if start>end or (end-start).days >= MAX_VIEW_DAYS:
        raise ValueError("Invalid calendar window.")
    completed = {(r["reminder_id"],read_date(r["occurrence_date"])):r["completed_at_utc"] for r in completions}
    rows=[]
    for schedule in schedules:
        lo=max(start,read_date(schedule["start_date"]))
        hi=min(end,read_date(schedule["end_date"]))
        if lo > hi:
            continue
        for offset in range((hi-lo).days+1):
            day=lo+timedelta(days=offset)
            item=occurrence(schedule,day,completed.get((schedule["reminder_id"],day)),now=now)
            if item:
                rows.append(item)
    return sorted(rows,key=lambda x:(x["day"],x["time"],x["profile_name"].casefold(),x["reminder_id"]))


def weekly_analytics(rows, *, now):
    today=today_ist(now)
    days=[today-timedelta(days=x) for x in range(6,-1,-1)]
    bins={d:[0,0] for d in days}
    for r in rows:
        if (r["kind"]=="medication" and r["day"] in bins and r["status"] in {"completed","overdue","missed"}
                and r["due_epoch"] <= int(aware_utc(now).timestamp())):
            bins[r["day"]][1]+=1
            if r["status"]=="completed":
                bins[r["day"]][0]+=1
    points=[{"day":d.strftime("%a"),"date":d.isoformat(),"completed":v[0],"due":v[1],
             "rate":round(100*v[0]/v[1],1) if v[1] else None} for d,v in bins.items()]
    completed=sum(v[0] for v in bins.values())
    due=sum(v[1] for v in bins.values())
    return {"days":points,"completed":completed,"due":due,"rate":round(100*completed/due,1) if due else None}


def schedule_state(schedule, *, now):
    if schedule.get("stopped_at_utc") is not None:
        return "Stopped"
    today=today_ist(now)
    last=read_date(schedule["end_date"])
    start=read_date(schedule["start_date"])
    # At most 367 days; weekly/monthly schedules may have no occurrence on their end date.
    lo=max(today,start)
    if lo>last:
        return "Ended"
    for offset in range((last-lo).days+1):
        day=lo+timedelta(days=offset)
        if matches_date(schedule,day) and due_at(day,schedule["reminder_time"])>aware_utc(now):
            return "Scheduled"
    return "Ended"
