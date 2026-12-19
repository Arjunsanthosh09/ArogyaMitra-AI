"""Validation and filtering for fictional family medical history records."""
from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
import re
import unicodedata

CATEGORIES = {
    "condition": "Chronic condition", "allergy": "Allergy",
    "surgery": "Surgery", "medication": "Medication record",
    "previous_illness": "Previous illness", "family_history": "Family history",
    "hospitalisation": "Hospitalisation", "other": "Other",
}
STATUSES = {"active": "Active", "ongoing": "Ongoing", "resolved": "Resolved", "unknown": "Unknown"}
FIELDS = ("title", "category", "status", "event_date", "notes")
MAX_RECORDS = 100
MAX_NOTES = 2000
DATE_PATTERN = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


@dataclass(frozen=True)
class HistoryInput:
    title: str
    category: str
    status: str
    event_date: date | None
    notes: str | None


def blank_form():
    return dict(title="", category="", status="unknown", event_date="", notes="")


def clean_text(value, *, multiline=False):
    value = unicodedata.normalize("NFC", value).replace("\r\n", "\n").replace("\r", "\n").strip()
    if any(unicodedata.category(c) in {"Cc", "Cs", "Cf"} and not
           (multiline and c in "\n\t") for c in value):
        raise ValueError("Unsupported control character.")
    if not multiline and ("\n" in value or "\t" in value):
        raise ValueError("Expected a single line.")
    return value


def parse_history(raw, *, today=None):
    if not isinstance(raw, Mapping) or set(raw) != set(FIELDS):
        return None, {"general": "Unexpected record fields."}
    if any(not isinstance(raw[k], str) for k in FIELDS):
        return None, {"general": "Invalid record fields."}
    errors = {}
    today = today or date.today()
    title = ""
    notes = ""
    try:
        title = clean_text(raw["title"])
        if not 2 <= len(title) <= 120 or not any(c.isalnum() for c in title):
            raise ValueError()
    except ValueError:
        errors["title"] = "Enter a fictional record title (2–120 characters)."
    try:
        notes = clean_text(raw["notes"], multiline=True)
        if len(notes) > MAX_NOTES:
            raise ValueError()
    except ValueError:
        errors["notes"] = "Use up to 2,000 characters of fictional notes."
    if raw["category"] not in CATEGORIES:
        errors["category"] = "Choose a record category."
    if raw["status"] not in STATUSES:
        errors["status"] = "Choose a valid recorded status."
    event_date = None
    value = raw["event_date"]
    if value:
        try:
            if not DATE_PATTERN.fullmatch(value):
                raise ValueError()
            event_date = date.fromisoformat(value)
            if not date(1900, 1, 1) <= event_date <= today:
                raise ValueError()
        except ValueError:
            errors["event_date"] = "Enter a valid date from 1900 to today, or leave blank."
    if errors:
        return None, errors
    return HistoryInput(title, raw["category"], raw["status"], event_date, notes or None), {}


def canonical_input(record):
    if not isinstance(record, HistoryInput):
        raise ValueError("Invalid history record.")
    if record.event_date is not None and type(record.event_date) is not date:
        raise ValueError("Invalid event date.")
    raw = dict(title=record.title, category=record.category, status=record.status,
               event_date=record.event_date.isoformat() if record.event_date is not None else "",
               notes=record.notes if record.notes is not None else "")
    result, errors = parse_history(raw)
    if errors or result != record:
        raise ValueError("Invalid history record.")
    return record


def filter_records(records, *, category="", status="", search=""):
    if category not in {"", *CATEGORIES} or status not in {"", *STATUSES}:
        raise ValueError("Invalid filters.")
    if not isinstance(search, str) or len(search) > 120:
        raise ValueError("Invalid search.")
    search = clean_text(search).casefold()
    return [
        r for r in records
        if (not category or r["category"] == category)
        and (not status or r["status"] == status)
        and (not search or search in r["title"].casefold())
    ]
