"""Phase 20.1.1: strict public directory import and safe search validation.

Source values are not live verification. Never automatically promote candidate
coordinates, directory contacts or duplicate matches to verified services.
No network access, patient data or medical advice.
"""
from __future__ import annotations
import csv
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.parse import urlsplit

DISTRICTS = (
    "Alappuzha","Ernakulam","Idukki","Kannur","Kasaragod","Kollam",
    "Kottayam","Kozhikode","Malappuram","Palakkad","Pathanamthitta",
    "Thiruvananthapuram","Thrissur","Wayanad",
)
TYPES = dict(sorted({
    "general_hospital":"General hospital",
    "district_hospital":"District hospital",
    "medical_college_hospital":"Medical college hospital",
    "specialty_hospital":"Specialty hospital",
    "other":"Other facility",
    "community_health_centre":"Community health centre",
    "private_hospital":"Private hospital",
    "eye_hospital":"Eye hospital",
    "taluk_headquarters_hospital":"Taluk headquarters hospital",
    "taluk_hospital":"Taluk hospital",
    "dialysis_centre":"Dialysis centre",
    "women_and_children_hospital":"Women and children hospital",
    "cardiac_centre":"Cardiac centre",
    "nursing_home":"Nursing home",
    "maternity_hospital":"Maternity hospital",
    "orthopaedic_hospital":"Orthopaedic hospital",
    "cancer_hospital":"Cancer hospital",
    "ent_hospital":"ENT hospital",
    "palliative_care_centre":"Palliative care centre",
}.items(), key=lambda pair: pair[1]))
OWNERSHIPS = {"government":"Government","private":"Private","unknown":"Not verified"}
PAGE_SIZE = 12
MAX_IMPORT_ROWS = 5000
MAX_IMPORT_BYTES = 5_000_000
# The 26-column V2 input format is explicit; legacy files must not overwrite V2 data.
FIELDS = (
    "facility_key","name","district","locality","address","pincode","facility_type",
    "ownership","directory_phone","alt_phone","email","latitude","longitude",
    "coordinate_status","verification_priority","geocode_query","phone_status",
    "email_status","pincode_status","address_quality","dedupe_status","source_url",
    "source_reference","source_snapshot","source_checked_on","notes",
)
DB_FIELDS = (
    "facility_key","name","district","locality","address","facility_type","ownership",
    "directory_phone","source_url","source_reference","source_snapshot","source_checked_on",
    "pincode","directory_phone_raw","alt_phone","alt_phone_raw","directory_email",
    "source_latitude","source_longitude","coordinate_status","verification_priority",
    "geocode_query","phone_status","email_status","pincode_status","address_quality",
    "dedupe_status","source_notes",
)
QUEUE_FIELDS = (
    "facility_key","name","district","facility_type","ownership","geocode_query",
    "latitude","longitude","coordinate_status","verification_priority","address_quality","pincode",
)
LOG_FIELDS = ("record","compared_with_or_source","result","detail","source_url")
COORD_STATES = {"source_provided_unverified","missing_needs_geocoding","suspect_review_first"}
DUPLICATE_STATES = {"unique","possible_duplicate_review"}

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
    require(p.scheme == "https" and p.netloc == p.hostname
            and p.path.startswith("/") and not p.fragment and not any(c.isspace() for c in value),
            "Expected official Kerala HTTPS source")
    if p.hostname == "sha.kerala.gov.in":
        require(p.path == "/" and re.fullmatch(r"page_id=[1-9][0-9]{0,9}", p.query) is not None,
                "Expected a SHA directory page_id URL")
    else:
        require(p.hostname in {"dhs.kerala.gov.in","dme.kerala.gov.in",
                                "kerala.gov.in","www.kerala.gov.in"} and not p.query,
                "An allowed official Kerala HTTPS source is required")
    return value

def normalize_phone(value):
    value = clean(value, 60, optional=True)
    if not value:
        return None
    require(re.fullmatch(r"[+0-9() -]+", value) is not None, "Invalid directory phone")
    digits = re.sub(r"[^0-9]", "", value)
    if "+" in value:
        require(value.startswith("+91") and value.count("+") == 1 and len(digits) == 12,
                "Expected +91 and a 10-digit Indian number")
        national = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        national = digits[1:]
    else:
        national = digits
    require(re.fullmatch(r"[1-9][0-9]{9}", national) is not None,
            "Expected a 10-digit national number")
    return "+91" + national

def _coordinate(value, low, high):
    if value == "":
        return None
    require(re.fullmatch(r"-?[0-9]{1,3}(?:\.[0-9]{1,8})?", value) is not None,
            "Invalid coordinate syntax or precision")
    try:
        x = Decimal(value)
        require(x.is_finite() and Decimal(low) <= x <= Decimal(high),
                "Coordinate outside valid range")
        return format(x, ".8f")
    except InvalidOperation:
        raise DirectoryValidationError("Invalid coordinate value") from None

def _enum(raw, key, allowed):
    value = raw[key]
    require(value in allowed, f"Invalid {key}")
    return value

@dataclass(frozen=True)
class FacilityInput:
    # Store immutable source fields and independently normalized database fields.
    raw: tuple
    db: tuple
    def values(self):
        return self.db
    def as_dict(self):
        return dict(zip(DB_FIELDS, self.db))
    def raw_dict(self):
        return dict(zip(FIELDS, self.raw))
    @property
    def facility_key(self):
        return self.raw[0]

def validate_row(row):
    require(isinstance(row, dict) and set(row) == set(FIELDS) and None not in row.values(),
            "Unexpected or missing V2 CSV columns")
    limits = dict(name=180,district=60,locality=100,address=350,facility_key=100,
                  directory_phone=60,alt_phone=60,email=180,pincode=6,latitude=20,longitude=20,
                  geocode_query=500,source_url=500,source_reference=160,source_snapshot=60,
                  source_checked_on=10,notes=1000)
    optional = {"directory_phone","alt_phone","email","pincode","address","latitude","longitude","notes"}
    raw = {k:clean(row[k],limits.get(k,50),optional=k in optional) for k in FIELDS}
    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*",raw["facility_key"]) is not None,
            "Expected stable lowercase facility key")
    _enum(raw,"district",DISTRICTS)
    _enum(raw,"facility_type",TYPES)
    _enum(raw,"ownership",OWNERSHIPS)
    _enum(raw,"dedupe_status",DUPLICATE_STATES)
    _enum(raw,"verification_priority",{"standard","medium","low_confidence_address","high"})
    _enum(raw,"coordinate_status",COORD_STATES)
    _enum(raw,"phone_status",{"valid_landline","valid_mobile","malformed","missing"})
    _enum(raw,"email_status",{"missing","valid_format","suspect_tld"})
    _enum(raw,"pincode_status",{"valid","missing"})
    _enum(raw,"address_quality",{"full","partial","locality_only","missing"})
    require(bool(raw["address"]) == (raw["address_quality"] != "missing"),
            "Address presence and quality flag disagree")
    require(bool(raw["pincode"]) == (raw["pincode_status"] == "valid"),
            "PIN code presence and status disagree")
    if raw["pincode"]:
        require(re.fullmatch(r"[1-9][0-9]{5}", raw["pincode"]) is not None, "Invalid PIN code")
    require(bool(raw["directory_phone"]) == (raw["phone_status"] != "missing"),
            "Phone presence and status disagree")
    require(bool(raw["email"]) == (raw["email_status"] != "missing"),
            "Email presence and status disagree")
    if raw["email_status"] == "valid_format":
        require(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",raw["email"]) is not None,
                "Email marked valid has invalid syntax")
    try:
        checked = date.fromisoformat(raw["source_checked_on"])
    except ValueError:
        raise DirectoryValidationError("Invalid source date") from None
    require(checked.isoformat() == raw["source_checked_on"] and checked <= date.today(),
            "Source date is invalid or in the future")
    lat = _coordinate(raw["latitude"],-90,90)
    lon = _coordinate(raw["longitude"],-180,180)
    require((lat is None) == (lon is None), "Coordinates must form a pair")
    require((lat is None) == (raw["coordinate_status"] == "missing_needs_geocoding"),
            "Coordinate presence and status disagree")
    # Never make flagged numbers clickable, even if a length-only check passes.
    phone = None
    if raw["phone_status"] not in {"malformed","missing"}:
        try:
            phone = normalize_phone(raw["directory_phone"])
        except DirectoryValidationError:
            raise DirectoryValidationError("Phone declared valid fails syntax check") from None
    try:
        alt_phone = normalize_phone(raw["alt_phone"])
    except DirectoryValidationError:
        alt_phone = None  # raw contact retained for review only
    d = {k:raw[k] for k in DB_FIELDS if k in raw}
    d.update(directory_phone=phone,source_url=source_url(raw["source_url"]),
             source_checked_on=checked,pincode=raw["pincode"] or None,
             directory_phone_raw=raw["directory_phone"] or None,alt_phone=alt_phone,
             alt_phone_raw=raw["alt_phone"] or None,directory_email=raw["email"] or None,
             source_latitude=lat,source_longitude=lon,source_notes=raw["notes"] or None)
    return FacilityInput(tuple(raw[k] for k in FIELDS),tuple(d[k] for k in DB_FIELDS))

def read_csv(path, fields):
    path = Path(path)
    require(path.is_file() and path.stat().st_size <= MAX_IMPORT_BYTES, "Missing or oversized CSV")
    try:
        with path.open("r",encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f,strict=True)
            require(tuple(reader.fieldnames or ()) == fields, "CSV header does not match expected schema")
            rows = []
            for row in reader:
                require(len(rows) < MAX_IMPORT_ROWS,"CSV row limit exceeded")
                require(set(row) == set(fields) and None not in row.values(),
                        f"CSV line {reader.line_num}: malformed row")
                rows.append(row)
            return rows
    except (OSError,UnicodeError,csv.Error) as exc:
        raise DirectoryValidationError("Unable to read CSV") from exc

def validate_batch(records):
    require(0 < len(records) <= MAX_IMPORT_ROWS, "Invalid directory import size")
    keys, identities, phones = set(),set(),defaultdict(set)
    for record in records:
        require(isinstance(record,FacilityInput) and validate_row(record.raw_dict()) == record,
                "Invalid or changed normalized record")
        d = record.as_dict()
        ident = tuple(d[k].casefold() for k in ("district","name","locality"))
        require(d["facility_key"] not in keys and ident not in identities,
                "Duplicate facility key or exact name/district/locality")
        keys.add(d["facility_key"])
        identities.add(ident)
        for phone in {d["directory_phone"],d["alt_phone"]} - {None}:
            phones[phone].add(d["facility_key"])
    flagged = {r.facility_key for r in records if r.as_dict()["dedupe_status"] == "possible_duplicate_review"}
    # A shared number is not proof of equivalence. Require all such records
    # to be marked for review; do not merge or publish unflagged collisions.
    require(all(keys <= flagged for keys in phones.values() if len(keys)>1),
            "Shared contact found without duplicate-review flags")
    return records

def load_csv(path):
    rows = read_csv(path,FIELDS)
    result = []
    for line,row in enumerate(rows,2):
        try:
            result.append(validate_row(row))
        except DirectoryValidationError as exc:
            raise DirectoryValidationError(f"CSV line {line}: {exc}") from None
    return validate_batch(result)

def validate_review_files(records, queue_path, log_path):
    """Check queue identity and fields; dedupe log is an audit trail, not approval."""
    expected = {r.facility_key:r.raw_dict() for r in records
                if r.as_dict()["coordinate_status"]!="source_provided_unverified"}
    queue = read_csv(queue_path,QUEUE_FIELDS)
    require(len(queue)==len(expected),"Geocoding queue count differs from dataset")
    seen = set()
    for row in queue:
        key = row["facility_key"]
        require(key in expected and key not in seen,"Unexpected/duplicate geocoding queue key")
        require(all(row[k]==expected[key][k] for k in QUEUE_FIELDS),
                f"Geocoding queue fields differ for {key}")
        seen.add(key)
    log = read_csv(log_path,LOG_FIELDS)
    counts = Counter()
    for row in log:
        for key,limit in (("record",180),("compared_with_or_source",300),("detail",1000)):
            clean(row[key],limit)
        require(row["result"] in {"exact_match_merged","exact_duplicate_merged",
                                  "possible_duplicate_not_merged"}, "Unknown duplicate log action")
        if row["source_url"]:
            source_url(row["source_url"])
        counts[row["result"]] += 1
    return {"queue_records":len(queue),"duplicate_log_rows":len(log),"duplicate_log_counts":dict(counts)}

def audit_summary(records):
    rows = [r.as_dict() for r in records]
    count = lambda key: dict(sorted(Counter(r[key] for r in rows).items()))
    return {
        "total_records":len(rows),"district_count":len({r["district"] for r in rows}),
        "districts":count("district"),"facility_types":count("facility_type"),
        "ownership":count("ownership"),"coordinate_status":count("coordinate_status"),
        "duplicate_status":count("dedupe_status"),
        "public_eligible_records":sum(r["dedupe_status"]=="unique" for r in rows),
        "primary_phone_withheld":sum(r["directory_phone"] is None for r in rows),
        "missing_address":sum(not r["address"] for r in rows),
        "missing_pincode":sum(r["pincode"] is None for r in rows),
        "verified_coordinates_imported":0,"clinical_service_verification":False,
    }

@dataclass(frozen=True)
class DirectorySearch:
    q: str = ""
    district: str = ""
    facility_type: str = ""
    page: int = 1
    ownership: str = ""

def search_criteria(q="",district="",facility_type="",page="1",ownership=""):
    q = clean(q,100,optional=True)
    district = clean(district,60,optional=True)
    facility_type = clean(facility_type,50,optional=True)
    ownership = clean(ownership,20,optional=True)
    require(not district or district in DISTRICTS,"Invalid district filter")
    require(not facility_type or facility_type in TYPES,"Invalid facility type filter")
    require(not ownership or ownership in OWNERSHIPS,"Invalid ownership filter")
    page = str(page)
    require(re.fullmatch(r"[0-9]{1,4}",page) is not None and 1<=int(page)<=5000,
            "Invalid page number")
    return DirectorySearch(q,district,facility_type,int(page),ownership)

def escape_like(q):
    return q.replace("!","!!").replace("%","!%").replace("_","!_")
