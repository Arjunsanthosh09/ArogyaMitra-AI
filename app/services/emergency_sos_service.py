"""Validation and minimal projection for SOS practice activity."""
from __future__ import annotations
from datetime import datetime, timedelta, timezone
import re
from .family_profile_service import valid_profile_id
from .family_medical_card_service import CONTACT_SLOTS, contacts_form, parse_contacts

ACTIONS = {
    "call_practice": "Emergency call workflow",
    "contact_practice": "Trusted contact workflow",
    "location_practice": "Location sharing workflow",
    "message_practice": "Assistance message workflow",
    "card_practice": "Medical card workflow",
    "hospital_practice": "Hospital directory workflow",
}
MAX_EVENTS = 200
PAGE_SIZE = 20
IST = timezone(timedelta(hours=5, minutes=30))


def parse_scope(value):
    if value == "self":
        return None
    if not valid_profile_id(value):
        raise ValueError("Invalid profile.")
    return value


def scope_key(profile_id):
    if profile_id is None:
        return "self"
    if not valid_profile_id(profile_id):
        raise ValueError("Invalid profile.")
    return profile_id


def parse_action(value):
    if not isinstance(value, str) or value not in ACTIONS:
        raise ValueError("Unsupported practice action.")
    return value


def parse_page(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{1,3}", value):
        raise ValueError("Invalid page.")
    result = int(value)
    if not 1 <= result <= (MAX_EVENTS + PAGE_SIZE - 1) // PAGE_SIZE:
        raise ValueError("Invalid page.")
    return result


def now_utc():
    return datetime.now(timezone.utc)


def utc_for_db(now):
    if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() is None:
        raise ValueError("A timezone-aware timestamp is required.")
    return now.astimezone(timezone.utc).replace(tzinfo=None)


def display_event(row):
    stamp = row["created_at_utc"]
    if isinstance(stamp, str):
        stamp = datetime.fromisoformat(stamp)
    if not isinstance(stamp, datetime):
        raise ValueError("Invalid stored timestamp.")
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    if not valid_profile_id(row["event_id"]):
        raise ValueError("Invalid event.")
    return {
        "event_id": row["event_id"],
        "action": ACTIONS[parse_action(row["action_code"])],
        "time": stamp.astimezone(IST).strftime("%d %b %Y, %I:%M %p IST"),
    }


def sample_contacts(profile_id, row):
    """No full phone number is exposed to this interface or any messaging link."""
    scope_key(profile_id)
    if row is None:
        return []
    if profile_id is None or row.get("profile_id") != profile_id:
        raise ValueError("Contact scope mismatch.")
    value, errors = parse_contacts(contacts_form(row))
    if errors:
        raise ValueError("Invalid contact record.")
    out = []
    for slot in CONTACT_SLOTS:
        name = getattr(value, f"{slot}_name")
        if name:
            digits = re.sub(r"[^0-9]", "", getattr(value, f"{slot}_phone"))
            out.append({"slot": slot.title(), "name": name,
                        "relationship": getattr(value, f"{slot}_relationship"),
                        "masked_phone": "•••• " + digits[-4:]})
    return out
