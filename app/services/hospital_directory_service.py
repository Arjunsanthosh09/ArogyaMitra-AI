"""Phase 20.1 public directory data validation and search criteria.

No patient data, geolocation, external calls, triage, or medical advice.
An official directory source is not a live verification of services.
"""
from __future__ import annotations

import csv
import re
import unicodedata
from dataclasses import dataclass, asdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

DISTRICTS = (
    "Alappuzha", "Ernakulam", "Idukki", "Kannur", "Kasaragod", "Kollam",
    "Kottayam", "Kozhikode", "Malappuram", "Palakkad", "Pathanamthitta",
    "Thiruvananthapuram", "Thrissur", "Wayanad",
)
TYPES = {
    "general_hospital": "General hospital",
    "district_hospital": "District hospital",
    "medical_college_hospital": "Medical college hospital",
    "specialty_hospital": "Specialty hospital",
    "other": "Other facility",
}
OWNERSHIPS = {"government": "Government", "private": "Private", "unknown": "Not verified"}
PAGE_SIZE = 12
MAX_IMPORT_ROWS = 5000
MAX_IMPORT_BYTES = 5_000_000
FIELDS = (
    "facility_key", "name", "district", "locality", "address", "facility_type",
    "ownership", "directory_phone", "source_url", "source_reference",
    "source_snapshot", "source_checked_on",
)


class DirectoryValidationError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise DirectoryValidationError(message)


def clean(value, limit, *, optional=False):
    require(isinstance(value, str), "Expected text")
    value = unicodedata.normalize("NFC", value.strip())
    require((optional or bool(value)) and len(value) <= limit
            and not any(unicodedata.category(c).startswith("C") for c in value),
            "Missing, oversized or invalid text")
    return value


def source_url(value):
    value = clean(value, 500)
    try:
        p = urlsplit(value)
    except ValueError:
        raise DirectoryValidationError("Invalid source URL") from None
    # This initial import supports public official Kerala government sources only.
    # Do not fetch any supplied URL from the server.
    require(p.scheme == "https" and p.hostname in {
        "dhs.kerala.gov.in", "dme.kerala.gov.in", "kerala.gov.in", "www.kerala.gov.in"}
        and p.netloc == p.hostname and p.path.startswith("/")
        and not p.query and not p.fragment and not any(c.isspace() for c in value),
        "An allowed official Kerala HTTPS source is required")
    return value


def normalize_phone(value):
    value = clean(value, 25, optional=True)
    if not value:
        return None
    require(re.fullmatch(r"[+0-9() -]+", value) is not None, "Invalid directory phone")
    digits = re.sub(r"[^0-9]", "", value)
    if "+" in value:
        require(value.startswith("+91") and value.count("+") == 1 and len(digits) == 12,
                "Expected +91 followed by an Indian 10-digit number")
        return "+" + digits
    if len(digits) == 11 and digits.startswith("0"):
        return "+91" + digits[1:]
    if len(digits) == 10:
        return "+91" + digits
    raise DirectoryValidationError("Expected an Indian 10-digit national number or 0-prefixed landline")


@dataclass(frozen=True)
class FacilityInput:
    facility_key: str
    name: str
    district: str
    locality: str
    address: str
    facility_type: str
    ownership: str
    directory_phone: str | None
    source_url: str
    source_reference: str
    source_snapshot: str
    source_checked_on: date

    def values(self):
        row = asdict(self)
        return tuple(row[field] for field in FIELDS)


def validate_row(row):
    require(isinstance(row, dict) and set(row) == set(FIELDS) and None not in row.values(),
            "Unexpected or missing CSV columns")
    key = clean(row["facility_key"], 100)
    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", key) is not None,
            "Expected stable lowercase facility key")
    district = clean(row["district"], 60)
    category = clean(row["facility_type"], 50)
    ownership = clean(row["ownership"], 20)
    require(district in DISTRICTS, "Unknown Kerala district")
    require(category in TYPES, "Unknown facility type")
    require(ownership in OWNERSHIPS, "Unknown ownership")
    checked = clean(row["source_checked_on"], 10)
    try:
        checked_on = date.fromisoformat(checked)
    except ValueError:
        raise DirectoryValidationError("Source checked date must be YYYY-MM-DD") from None
    require(checked_on.isoformat() == checked and checked_on <= date.today(),
            "Source checked date cannot be in the future")
    return FacilityInput(key, clean(row["name"], 180), district,
                         clean(row["locality"], 100), clean(row["address"], 350),
                         category, ownership, normalize_phone(row["directory_phone"]),
                         source_url(row["source_url"]), clean(row["source_reference"], 160),
                         clean(row["source_snapshot"], 60), checked_on)


def load_csv(path):
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= MAX_IMPORT_BYTES,
            "Missing or oversized directory CSV")
    rows, keys, identities = [], set(), set()
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            require(tuple(reader.fieldnames or ()) == FIELDS, "CSV header does not match directory schema")
            for raw in reader:
                require(len(rows) < MAX_IMPORT_ROWS, "Directory import row limit exceeded")
                try:
                    item = validate_row(raw)
                    identity = (item.district.casefold(), item.name.casefold(), item.locality.casefold())
                    require(item.facility_key not in keys and identity not in identities,
                            "Duplicate facility key or name/locality")
                    keys.add(item.facility_key)
                    identities.add(identity)
                    rows.append(item)
                except DirectoryValidationError as exc:
                    raise DirectoryValidationError(f"CSV line {reader.line_num}: {exc}") from None
    except (OSError, UnicodeError, csv.Error) as exc:
        raise DirectoryValidationError("Unable to read directory CSV") from exc
    require(bool(rows), "Directory CSV contains no facilities")
    return rows


@dataclass(frozen=True)
class DirectorySearch:
    q: str = ""
    district: str = ""
    facility_type: str = ""
    page: int = 1


def search_criteria(q="", district="", facility_type="", page="1"):
    q = clean(q, 100, optional=True)
    district = clean(district, 60, optional=True)
    facility_type = clean(facility_type, 50, optional=True)
    require(not district or district in DISTRICTS, "Invalid district filter")
    require(not facility_type or facility_type in TYPES, "Invalid facility type filter")
    page = str(page)
    require(re.fullmatch(r"[0-9]{1,4}", page) is not None and 1 <= int(page) <= 5000,
            "Invalid page number")
    return DirectorySearch(q, district, facility_type, int(page))


def escape_like(q):
    return q.replace("!", "!!").replace("%", "!%").replace("_", "!_")
