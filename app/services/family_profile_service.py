"""Validation for fictional, owner-managed family profiles (Phase 21.1)."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping
import re
import unicodedata

RELATIONSHIPS = {
    "parent": "Parent", "spouse": "Spouse / partner", "child": "Child",
    "sibling": "Sibling", "grandparent": "Grandparent",
    "grandchild": "Grandchild", "other": "Other family member",
}
GENDERS = {
    "not_specified": "Prefer not to specify", "female": "Female",
    "male": "Male", "nonbinary": "Non-binary", "other": "Other",
}
BLOOD_GROUPS = ("A+", "A-", "B+", "B-", "AB+", "AB-", "O+", "O-")
FIELDS = ("display_name", "relationship", "age_years", "gender", "blood_group")
MAX_PROFILES = 30
MAX_VERSION = 2**32 - 1
PROFILE_ID = re.compile(r"[0-9a-f]{32}")
ASCII_INTEGER = re.compile(r"[0-9]+")


@dataclass(frozen=True)
class ProfileInput:
    display_name: str
    relationship: str
    age_years: int | None
    gender: str
    blood_group: str | None


def blank_form():
    return dict(display_name="", relationship="", age_years="",
                gender="not_specified", blood_group="")


def owner_id(value):
    if isinstance(value, bool) or not ASCII_INTEGER.fullmatch(str(value)) or len(str(value)) > 20:
        raise ValueError("Invalid owner.")
    number = int(value)
    if not 1 <= number <= 2**64 - 1:
        raise ValueError("Invalid owner.")
    return number


def parse_version(value):
    if not isinstance(value, str) or len(value) > 10 or not ASCII_INTEGER.fullmatch(value):
        raise ValueError("Invalid profile version.")
    number = int(value)
    if not 1 <= number <= MAX_VERSION:
        raise ValueError("Invalid profile version.")
    return number


def valid_profile_id(value):
    return isinstance(value, str) and PROFILE_ID.fullmatch(value) is not None


def parse_profile(raw: Mapping) -> tuple[ProfileInput | None, dict[str, str]]:
    """Reject invalid fields; do not infer clinical information from an alias."""
    errors: dict[str, str] = {}
    if not isinstance(raw, Mapping) or set(raw) != set(FIELDS):
        return None, {"general": "Unexpected profile fields."}
    if any(not isinstance(raw[field], str) for field in FIELDS):
        return None, {"general": "Invalid form values."}

    alias = unicodedata.normalize("NFC", raw["display_name"]).strip()
    # Permit Unicode letters/marks/numbers and ordinary name punctuation, including Malayalam.
    if (not 2 <= len(alias) <= 80
            or not any(unicodedata.category(c).startswith("L") for c in alias)
            or any(not (unicodedata.category(c)[0] in {"L", "M", "N"}
                        or c in " .-'’") for c in alias)):
        errors["display_name"] = "Enter a fictional name or alias (2–80 characters)."
    relation = raw["relationship"]
    if relation not in RELATIONSHIPS:
        errors["relationship"] = "Choose a relationship."
    age_text = raw["age_years"].strip()
    age = None
    if age_text:
        if len(age_text) > 3 or not ASCII_INTEGER.fullmatch(age_text) or int(age_text) > 120:
            errors["age_years"] = "Enter a whole number from 0 to 120, or leave blank."
        else:
            age = int(age_text)
    gender = raw["gender"]
    if gender not in GENDERS:
        errors["gender"] = "Choose a valid option."
    blood_group = raw["blood_group"] or None
    if blood_group is not None and blood_group not in BLOOD_GROUPS:
        errors["blood_group"] = "Choose a valid fictional blood group or leave blank."
    if errors:
        return None, errors
    return ProfileInput(alias, relation, age, gender, blood_group), {}


def canonical_input(profile):
    """Validate even when the repository is called outside a Flask view."""
    if not isinstance(profile, ProfileInput):
        raise ValueError("Invalid family profile.")
    if profile.age_years is not None and type(profile.age_years) is not int:
        raise ValueError("Invalid age.")
    raw = {
        "display_name": profile.display_name,
        "relationship": profile.relationship,
        "age_years": "" if profile.age_years is None else str(profile.age_years),
        "gender": profile.gender,
        "blood_group": "" if profile.blood_group is None else profile.blood_group,
    }
    value, errors = parse_profile(raw)
    if errors or value != profile:
        raise ValueError("Invalid family profile.")
    return profile
