"""Manual coordinate review and safe public payload for Phase 20.2.

Only separately reviewed coordinates can be exposed for distance search.
The source candidate remains untouched. No geocoding requests, patient
coordinates, or automatic verification. Review decisions are human assertions.
"""
from __future__ import annotations
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date,timedelta
from decimal import Decimal,InvalidOperation,ROUND_HALF_UP
from pathlib import Path
from urllib.parse import urlsplit
from .hospital_directory_service import (
    DirectoryValidationError, require, clean, source_url, TYPES, OWNERSHIPS,
    MAX_IMPORT_ROWS, MAX_IMPORT_BYTES,
)

MAX_REVIEW_AGE_DAYS=365
IDENTITY_FIELDS=("facility_key","name","district","locality","address","pincode",
                 "facility_type","ownership","source_url","source_reference",
                 "source_snapshot","source_checked_on","source_latitude",
                 "source_longitude","coordinate_status")
STATE_FIELDS=("latitude","longitude","coordinate_source_url","coordinate_checked_on")
REVIEW_FIELDS=("facility_key","name","district","locality","address","pincode",
               "facility_type","ownership","source_url","source_reference",
               "source_snapshot","source_checked_on","source_latitude","source_longitude",
               "coordinate_status","geocode_query","current_latitude","current_longitude",
               "current_review_source","current_review_date","identity_sha256","state_sha256",
               "decision","review_latitude","review_longitude","review_source_url",
               "review_date","review_note")
HEX=re.compile(r"[0-9a-f]{64}")

def _text(value):
    return "" if value is None else str(value)

def _decimal_text(value,places):
    if value is None or value=="":
        return ""
    try:
        value=Decimal(str(value))
        require(value.is_finite(),"Invalid coordinate value")
        return format(value,f".{places}f")
    except InvalidOperation:
        raise DirectoryValidationError("Invalid coordinate value") from None

def _hash(values):
    payload=json.dumps(values,ensure_ascii=False,separators=(",",":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()

def identity_hash(row):
    return _hash([_decimal_text(row[k],8) if k in ("source_latitude","source_longitude")
                  else _text(row[k]) for k in IDENTITY_FIELDS])

def state_hash(row):
    return _hash([_decimal_text(row[k],6) if k in ("latitude","longitude")
                  else _text(row[k]) for k in STATE_FIELDS])

def review_source_url(value):
    # Official Kerala sources from V2, or a specific OSM object permalink.
    # This checks URL format only, not the page content or location identity.
    value=clean(value,500)
    if "\\" in value:
        raise DirectoryValidationError("Backslash is not allowed in evidence links")
    try:
        p=urlsplit(value)
    except ValueError:
        raise DirectoryValidationError("Invalid review source URL") from None
    if p.hostname in {"www.openstreetmap.org","openstreetmap.org"}:
        require(p.scheme=="https" and p.netloc==p.hostname and not p.query and not p.fragment
                and re.fullmatch(r"/(?:node|way|relation)/[1-9][0-9]{0,14}",p.path) is not None,
                "Expected an HTTPS OpenStreetMap object permalink")
        return value
    return source_url(value)

def reviewed_coordinate(value,axis):
    # A deliberately broad region plausibility gate; not a Kerala boundary test
    # and not proof that the coordinate belongs to the facility.
    value=_text(value)
    require(re.fullmatch(r"-?[0-9]{1,3}(?:\.[0-9]{1,8})?",value) is not None,
            "Invalid coordinate syntax")
    low,high=(Decimal("8"),Decimal("13")) if axis=="lat" else (Decimal("74"),Decimal("78"))
    try:
        number=Decimal(value)
        require(number.is_finite() and low<=number<=high,"Coordinate outside configured review region")
        return format(number.quantize(Decimal("0.000001"),rounding=ROUND_HALF_UP),".6f")
    except InvalidOperation:
        raise DirectoryValidationError("Invalid coordinate") from None

def checked_date(value,today=None,*,fresh=True):
    today=today or date.today()
    text=_text(value)
    try:
        result=date.fromisoformat(text)
    except (ValueError,TypeError):
        raise DirectoryValidationError("Review date must be YYYY-MM-DD") from None
    require(result.isoformat()==text and result<=today,"Invalid or future review date")
    if fresh:
        require(result>=today-timedelta(days=MAX_REVIEW_AGE_DAYS),"Coordinate review has expired")
    return result

@dataclass(frozen=True)
class ReviewDecision:
    key:str
    identity:str
    state:str
    action:str
    latitude:str|None
    longitude:str|None
    source:str|None
    checked_on:date
    note:str

def validate_review_row(row,today=None):
    require(set(row)==set(REVIEW_FIELDS) and None not in row.values(),"Unexpected coordinate review CSV columns")
    action=clean(row["decision"],12,optional=True)
    require(action in {"","pending","approve","revoke"},"Decision must be pending, approve or revoke")
    if action in {"","pending"}:
        require(not any(row[k].strip() for k in ("review_latitude","review_longitude","review_source_url","review_date","review_note")),
                "Pending record has review fields; finish or clear it")
        return None
    key=clean(row["facility_key"],100)
    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*",key) is not None,"Invalid facility key")
    require(HEX.fullmatch(row["identity_sha256"]) is not None and HEX.fullmatch(row["state_sha256"]) is not None,
            "Invalid export fingerprints")
    note=clean(row["review_note"],500)
    require(len(note)>=15,"Provide a meaningful manual review note")
    checked=checked_date(row["review_date"],today,fresh=(action=="approve"))
    if action=="approve":
        lat=reviewed_coordinate(row["review_latitude"],"lat")
        lon=reviewed_coordinate(row["review_longitude"],"lon")
        source=review_source_url(row["review_source_url"])
    else:
        require(not any(row[k].strip() for k in ("review_latitude","review_longitude","review_source_url")),
                "Revocation must not include coordinates or source URL")
        lat=lon=source=None
    return ReviewDecision(key,row["identity_sha256"],row["state_sha256"],action,lat,lon,source,checked,note)

def load_decisions(path,today=None):
    path=Path(path)
    require(path.is_file() and path.stat().st_size<=MAX_IMPORT_BYTES,"Missing or oversized review CSV")
    rows,seen,count=[],set(),0
    try:
        with path.open("r",encoding="utf-8-sig",newline="") as f:
            reader=csv.DictReader(f,strict=True)
            require(tuple(reader.fieldnames or ())==REVIEW_FIELDS,"Unexpected review CSV header")
            for row in reader:
                count+=1
                require(count<=MAX_IMPORT_ROWS,"Review row limit exceeded")
                try:
                    require(set(row)==set(REVIEW_FIELDS) and None not in row.values(),"Malformed review row")
                    key=clean(row["facility_key"],100)
                    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*",key) is not None,"Invalid facility key")
                    require(key not in seen,"Duplicate review facility key")
                    seen.add(key)
                    decision=validate_review_row(row,today)
                    if decision is not None:
                        # Human-readable export identity and state must still match
                        # their fingerprints; do not approve a mislabeled row.
                        require(identity_hash(row)==decision.identity,
                                "Export identity fields changed")
                        prior={"latitude":row["current_latitude"],"longitude":row["current_longitude"],
                               "coordinate_source_url":row["current_review_source"],
                               "coordinate_checked_on":row["current_review_date"]}
                        require(state_hash(prior)==decision.state,"Export review-state fields changed")
                        rows.append(decision)
                except DirectoryValidationError as exc:
                    raise DirectoryValidationError(f"Review CSV line {reader.line_num}: {exc}") from None
    except (OSError,UnicodeError,csv.Error) as exc:
        raise DirectoryValidationError("Could not read review CSV") from exc
    require(count>0,"Review CSV has no rows")
    return rows,count-len(rows)

def make_review_row(row):
    out={k:"" for k in REVIEW_FIELDS}
    for k in IDENTITY_FIELDS:
        out[k]=_decimal_text(row[k],8) if k in ("source_latitude","source_longitude") else _text(row[k])
    out.update(geocode_query=_text(row.get("geocode_query")),
               current_latitude=_decimal_text(row["latitude"],6),
               current_longitude=_decimal_text(row["longitude"],6),
               current_review_source=_text(row["coordinate_source_url"]),
               current_review_date=_text(row["coordinate_checked_on"]),
               identity_sha256=identity_hash(row),state_sha256=state_hash(row),decision="pending")
    return out

def write_review_csv(path,rows):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    # Never overwrite a human review in progress. Protect spreadsheet opening.
    complete=[make_review_row(r) for r in rows]
    require(bool(complete),"No eligible facilities to export")
    for row in complete:
        for k,v in row.items():
            # Numeric negative coordinates are not accepted for this directory.
            # Escape any other potentially executable spreadsheet cell.
            require(not v.startswith(("=","+","-","@","\t","\r","\n")),
                    f"Unsafe spreadsheet cell in {k}; review original directory")
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(complete)
    return len(complete)

def validate_decision(decision,today=None):
    require(isinstance(decision,ReviewDecision),"Invalid review decision object")
    data={k:"" for k in REVIEW_FIELDS}
    data.update(facility_key=decision.key,identity_sha256=decision.identity,state_sha256=decision.state,
                decision=decision.action,review_latitude=decision.latitude or "",
                review_longitude=decision.longitude or "",review_source_url=decision.source or "",
                review_date=_text(decision.checked_on),review_note=decision.note)
    require(validate_review_row(data,today)==decision,"Invalid or modified review decision")

def desired_state(decision):
    if decision.action=="revoke":
        return (None,None,None,None)
    return (decision.latitude,decision.longitude,decision.source,decision.checked_on)

def state_matches(row,decision):
    desired=desired_state(decision)
    return all((_decimal_text(row[k],6)==_decimal_text(v,6) if k in ("latitude","longitude")
                else _text(row[k])==_text(v)) for k,v in zip(STATE_FIELDS,desired))

def reviewed_public_record(row,today=None):
    """Allowlist and validate a public projection. Never include source candidate values."""
    if row.get("is_active")!=1 or row.get("dedupe_status")!="unique":
        return None
    try:
        lat=reviewed_coordinate(row.get("latitude"),"lat")
        lon=reviewed_coordinate(row.get("longitude"),"lon")
        evidence=review_source_url(row.get("coordinate_source_url"))
        checked=checked_date(row.get("coordinate_checked_on"),today)
    except (DirectoryValidationError,InvalidOperation,TypeError):
        return None
    try:
        link=source_url(row.get("source_url"))
    except DirectoryValidationError:
        link=None
    phone=row.get("directory_phone")
    if row.get("phone_status") in {"malformed","missing"} or not isinstance(phone,str) or not re.fullmatch(r"\+91[1-9][0-9]{9}",phone):
        phone=None
    alternate=row.get("alt_phone")
    if not isinstance(alternate,str) or not re.fullmatch(r"\+91[1-9][0-9]{9}",alternate) or alternate==phone:
        alternate=None
    return {"key":row["facility_key"],"name":row["name"],"district":row["district"],
            "locality":row["locality"],"address":row["address"] or "",
            "pincode":row.get("pincode") or "","type":row["facility_type"],
            "type_label":TYPES.get(row["facility_type"],"Facility"),
            "ownership":row["ownership"],"ownership_label":OWNERSHIPS.get(row["ownership"],"Not verified"),
            "phone":phone,"alternate":alternate,"source_url":link,"review_source_url":evidence,
            "review_date":checked.isoformat(),"lat":float(lat),"lon":float(lon)}
