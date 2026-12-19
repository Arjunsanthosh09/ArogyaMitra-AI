"""Build a family card from owner-entered sample data; never infer a diagnosis."""
from __future__ import annotations
from dataclasses import dataclass
from collections.abc import Mapping
from datetime import datetime, timezone
import re
from .family_profile_service import RELATIONSHIPS, GENDERS, BLOOD_GROUPS, valid_profile_id, MAX_VERSION
from .family_medical_history_service import CATEGORIES, STATUSES, clean_text

CONTACT_SLOTS = ("primary", "alternate")
CONTACT_FIELDS = tuple(f"{slot}_{field}" for slot in CONTACT_SLOTS for field in ("name", "relationship", "phone"))
DISCLAIMER = ("Sample health card - owner-entered, unverified information. "
              "Not a medical identity document, diagnosis, or proof of blood group. "
              "Do not use it for medical decisions or emergency contact verification.")
PHONE_PATTERN = re.compile(r"\+?[0-9][0-9 ()-]{5,23}[0-9]")


@dataclass(frozen=True)
class ContactsInput:
    primary_name: str | None
    primary_relationship: str | None
    primary_phone: str | None
    alternate_name: str | None
    alternate_relationship: str | None
    alternate_phone: str | None


def blank_contacts():
    return dict.fromkeys(CONTACT_FIELDS, "")


def contacts_form(row):
    return {k: (row.get(k) or "") if row else "" for k in CONTACT_FIELDS}


def parse_contacts(raw):
    if not isinstance(raw, Mapping) or set(raw) != set(CONTACT_FIELDS):
        return None, {"general": "Unexpected contact fields."}
    if any(not isinstance(raw[k], str) for k in CONTACT_FIELDS):
        return None, {"general": "Invalid contact fields."}
    errors, clean = {}, {}
    for slot in CONTACT_SLOTS:
        nk, rk, pk = (f"{slot}_{field}" for field in ("name", "relationship", "phone"))
        if all(not raw[k].strip() for k in (nk, rk, pk)):
            clean.update({nk: None, rk: None, pk: None})
            continue
        for key, limit in ((nk, 80), (rk, 50)):
            try:
                value = clean_text(raw[key])
                if not 2 <= len(value) <= limit or not any(c.isalpha() for c in value):
                    raise ValueError()
                clean[key] = value
            except ValueError:
                errors[key] = f"Enter 2–{limit} characters, including a letter."
        phone = raw[pk].strip()
        digits = re.sub(r"[^0-9]", "", phone)
        if len(phone) > 25 or not PHONE_PATTERN.fullmatch(phone) or not 7 <= len(digits) <= 15:
            errors[pk] = "Enter a sample phone number with 7–15 digits."
        else:
            clean[pk] = phone
    if errors:
        return None, errors
    return ContactsInput(**clean), {}


def canonical_contacts(contacts):
    if not isinstance(contacts, ContactsInput):
        raise ValueError("Invalid contacts.")
    raw = {key: getattr(contacts, key) or "" for key in CONTACT_FIELDS}
    result, errors = parse_contacts(raw)
    if errors or result != contacts:
        raise ValueError("Invalid contacts.")
    return contacts


def parse_card_version(raw):
    # Version 0 means no contact-settings row has ever been saved.
    if not isinstance(raw, str) or not re.fullmatch(r"[0-9]{1,10}", raw):
        raise ValueError("Invalid card version.")
    version = int(raw)
    if version > MAX_VERSION:
        raise ValueError("Invalid card version.")
    return version


def build_card(profile, records, contact_row, *, generated_at=None):
    """Projection only. Keep the medical-history notes and AI predictions out of the card."""
    profile_id = profile["profile_id"]
    if not valid_profile_id(profile_id):
        raise ValueError("Invalid profile.")
    if generated_at is None:
        generated_at = datetime.now(timezone.utc)
    if generated_at.tzinfo is None:
        raise ValueError("Timestamp must include timezone.")
    contacts = []
    if contact_row:
        if contact_row["profile_id"] != profile_id:
            raise ValueError("Incorrect contact profile.")
        value, errors = parse_contacts(contacts_form(contact_row))
        if errors:
            raise ValueError("Invalid stored contacts.")
        for slot in CONTACT_SLOTS:
            name = getattr(value, f"{slot}_name")
            if name:
                contacts.append({"slot": slot.title(), "name": name,
                                 "relationship": getattr(value, f"{slot}_relationship"),
                                 "phone": getattr(value, f"{slot}_phone")})
    groups = {key: [] for key in CATEGORIES}
    for record in records:
        if record["profile_id"] != profile_id:
            raise ValueError("Incorrect history profile.")
        day = record.get("event_date")
        groups[record["category"]].append({
            "title": record["title"],
            "status": STATUSES[record["status"]],
            "date": str(day) if day else "Not recorded",
        })
    age = profile["age_years"]
    blood = profile["blood_group"]
    return {
        "profile_id": profile_id, "reference": profile_id[:12].upper(),
        "name": profile["display_name"], "relationship": RELATIONSHIPS[profile["relationship"]],
        "age": str(age) + " years" if type(age) is int and 0 <= age <= 120 else "Not recorded",
        "gender": GENDERS[profile["gender"]],
        "blood_group": blood if blood in BLOOD_GROUPS else "Not recorded",
        "generated_at": generated_at.astimezone(timezone.utc).strftime("%d %b %Y, %H:%M UTC"),
        "contacts": contacts, "groups": [
            {"category": CATEGORIES[key], "key": key, "records": groups[key]}
            for key in ("allergy", "condition", "medication", "surgery", "previous_illness",
                        "hospitalisation", "family_history", "other")
        ],
        "record_count": len(records),
        "disclaimer": DISCLAIMER,
    }
