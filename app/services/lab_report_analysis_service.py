"""Conservative same-line lab-table transcription; no clinical inference.

Rows require a recognized four-column header in the printed order. A value is
compared only to the explicit two-ended numeric interval from that same row.
The original OCR line is retained for human comparison. No external requests.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
import re
import unicodedata

from .prescription_ocr_service import validate_pages

MAX_ROWS = 200
MAX_LINE = 400
NUMBER = r"[+-]?(?:[0-9]{1,12}(?:\.[0-9]{1,10})?|\.[0-9]{1,10})"
NUM_RE = re.compile(NUMBER + r"\Z", re.ASCII)
RANGE_RE = re.compile(r"(" + NUMBER + r")\s*(?:[-–—]|\bto\b)\s*(" + NUMBER + r")\Z", re.IGNORECASE | re.ASCII)
UNIT_RE = re.compile(r"[A-Za-z0-9µμ%°^/*().·\-]{1,30}(?: [A-Za-z0-9µμ%°^/*().·\-]{1,15})?\Z")
NAME_RE = re.compile(r"[\w%/().,+&\-– ]{1,100}\Z", re.UNICODE)
SEPARATORS = re.compile(r"\s*\|\s*|\s{2,}")
# Strict aliases; the parser does not reorder columns or guess a missing header.
HEADERS = (
    ("test", "test name", "parameter", "investigation", "analyte", "test parameter"),
    ("result", "value", "test result", "observed value"),
    ("unit", "units"),
    ("reference range", "reference interval", "ref range", "normal range",
     "biological reference interval", "biological reference range", "reference values"),
)
HEADER_RE = re.compile(r"\s+".join("(?:"+"|".join(re.escape(x) for x in sorted(col,key=len,reverse=True))+")" for col in HEADERS)+r"\Z",re.I)
# Plain OCR lines often lose column spacing. Accept a clear numeric result,
# one unit token, and an explicit bounded interval only after a known header.
PLAIN_RE = re.compile(
    r"(?P<name>.+?)\s+(?P<value>"+NUMBER+r")\s+(?P<unit>[^\s|]+)\s+(?P<interval>"+NUMBER+r"\s*(?:[-–—]|\bto\b)\s*"+NUMBER+r")\Z",re.I|re.ASCII)
STOP = re.compile(r"^(?:notes?|comments?|interpretation|remarks?|summary|method|patient|doctor|specimen|signature|reported|collected|address|date|page|end(?: of report)?)(?:\b|:)",re.I)
STATUS_LABELS = {
    "below": "Below printed interval",
    "within": "Within printed interval",
    "above": "Above printed interval",
    "uncompared": "Not compared",
}


def clean_number(value):
    return value.replace("−", "-")


def compare_printed(value, unit, interval):
    """Arithmetic only; blanks, qualifiers and ambiguous formats are not compared."""
    if not all(isinstance(x,str) for x in (value,unit,interval)):
        return "uncompared"
    if (not UNIT_RE.fullmatch(unit) or not any(c.isalpha() or c=="%" for c in unit)
            or unit.casefold() in {"n/a","na","none","unknown","not applicable","not available","not recorded"}):
        return "uncompared"
    value=clean_number(value)
    if not NUM_RE.fullmatch(value):
        return "uncompared"
    match=RANGE_RE.fullmatch(clean_number(interval))
    if not match:
        return "uncompared"
    try:
        number=Decimal(value)
        low,high=map(Decimal,match.groups())
        if low>=high:
            return "uncompared"
        return "below" if number<low else "above" if number>high else "within"
    except InvalidOperation:
        return "uncompared"


def _cells(line):
    cells=SEPARATORS.split(line.strip())
    if line.startswith("|") and cells and cells[0]=="":
        cells.pop(0)
    if line.endswith("|") and cells and cells[-1]=="":
        cells.pop()
    return [x.strip() for x in cells]


def _header(line):
    cells=_cells(line)
    if len(cells)==4:
        return all(" ".join(cell.casefold().split()) in allowed
                   for cell,allowed in zip(cells,HEADERS))
    return bool(HEADER_RE.fullmatch(" ".join(line.casefold().split())))


def _parse(line):
    cells=_cells(line)
    if len(cells)!=4:
        if "|" in line or len(cells)>3:
            return None
        match=PLAIN_RE.fullmatch(line)
        if not match or re.search(r"\s"+NUMBER+r"$",match["name"]):
            return None
        cells=[match["name"],match["value"],match["unit"],match["interval"]]
    name,value,unit,interval=cells
    if (not NAME_RE.fullmatch(name) or not any(c.isalpha() for c in name)
            or STOP.match(name) or not 1<=len(value)<=60 or not 1<=len(unit)<=45
            or not 1<=len(interval)<=90):
        return None
    # A result must be numeric (possibly qualified) or simple qualitative text.
    # The latter is preserved but never compared numerically.
    if not (re.fullmatch(r"[<>≤≥]?\s*"+NUMBER+r"(?:\s+[HL])?",clean_number(value),re.I)
            or re.fullmatch(r"[A-Za-z][A-Za-z -]{0,39}",value)):
        return None
    if not (UNIT_RE.fullmatch(unit) or unit in {"—","–","-","N/A","n/a"}):
        return None
    # Non-interval reference text is allowed for review, never numeric comparison.
    if any(unicodedata.category(c).startswith("C") for c in line):
        return None
    category=compare_printed(value,unit,interval)
    return {"name":name,"value":value,"unit":unit,"interval":interval,
            "category":category,"category_label":STATUS_LABELS[category]}


def analyze_pages(pages, expected):
    """Re-derive result rows from validated OCR every time (no stale analysis)."""
    validate_pages(pages,expected)
    rows=[]
    skipped=0
    headers=0
    limited=False
    for page in pages:
        if page["status"]!="text":
            continue
        active=False
        lines=page["text"].splitlines()
        # Truncation may cut a result half-way through the last line.
        if page["truncated"] and lines:
            lines=lines[:-1]
        for number,raw in enumerate(lines,1):
            line=raw.strip()
            if not line:
                continue
            if _header(line):
                active=True
                headers+=1
                continue
            if STOP.match(line):
                active=False
                continue
            if not active:
                continue
            if len(line)>MAX_LINE:
                skipped+=1
                active=False
                continue
            item=_parse(line)
            if item is None:
                skipped+=1
                # Fail closed on layout changes, prose, or a split row.
                # Another recognized header can resume extraction.
                active=False
                continue
            if len(rows)>=MAX_ROWS:
                limited=True
                continue
            rows.append({**item,"page":page["page"],"line":number,"source":raw,
                         "low_score_words":page["low_confidence_words"]})
    counts={key:sum(row["category"]==key for row in rows) for key in STATUS_LABELS}
    return {"rows":rows,"counts":counts,"headers":headers,"skipped":skipped,"limited":limited,
            "incomplete":any(p["status"]!="text" or p["truncated"] for p in pages),
            "low_score_pages":sum(p["low_confidence_words"]>0 for p in pages)}
