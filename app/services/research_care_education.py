"""Read-only, curated education projection for accepted simulated cases.

No patient-specific recommendations, diagnosis or clinical clearance.
The source library is separately maintained, not an extraction from the
offline vector catalog. Only server-owned, verified results may enter.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from urllib.parse import urlsplit

from .assessment_result_builder import fingerprint
from .research_urgency import terminal_urgency

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "datasets/custom/research_care_education.json"
VERSION = "19.2.2-v1"
SCOPES = {"specific", "broader_background"}
MODES = {"comfort_education", "clinician_directed", "emergency_reference"}
REFERENCE_SCOPES = {"reviewed-specific", "specific-candidates", "reviewed-context", "context-candidates"}
HOSTS = {"medlineplus.gov", "www.cdc.gov", "www.who.int"}
INTENTS = ("overview", "symptoms", "causes", "prevention", "care")
LIMITATION = ("General education about condition topics, not a remedy prescribed for this case. "
              "These are unconfirmed model candidates; no clinical validation or approval. "
              "The fictional urgency label cannot establish that it is safe to wait or self-treat.")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def safe_url(value):
    if not isinstance(value, str) or len(value) > 500 or any(c.isspace() for c in value):
        return False
    try:
        u = urlsplit(value)
        return (u.scheme == "https" and u.netloc in HOSTS and bool(u.path)
                and not u.query and not u.fragment and not u.username and not u.password)
    except ValueError:
        return False


def short_text(value):
    return (isinstance(value, str) and 0 < len(value.strip()) <= 700
            and not any(c in value for c in "<>\x00"))


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "Duplicate education JSON key")
        out[key] = value
    return out


def load_library(labels, path=LIBRARY):
    raw = Path(path).read_bytes()
    require(len(raw) <= 1_000_000, "Education library too large")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    require(isinstance(data, dict) and data.get("schema_version") == 1
            and data.get("phase") == "19.2.2" and data.get("version") == VERSION
            and data.get("research_only") is True and data.get("approved_for_patient_use") is False,
            "Invalid education library metadata")
    entries = data["entries"]
    require(isinstance(entries, dict) and entries and len(labels) == len(set(labels)) == 49
            and set(entries) <= set(labels), "Unknown condition or invalid class list")
    require(short_text(data.get("source_checked_on")), "Missing source review date")
    fields = {"scope", "mode", "overview", "care", "comfort", "precautions",
              "prevention", "warning_signs", "sources"}
    for name, item in entries.items():
        require(isinstance(item, dict) and set(item) == fields
                and item["scope"] in SCOPES and item["mode"] in MODES
                and short_text(item["overview"]) and short_text(item["care"]), "Invalid education card")
        for section in ("comfort", "precautions", "prevention", "warning_signs"):
            values = item[section]
            require(isinstance(values, list) and len(values) <= 8 and all(short_text(s) for s in values),
                    "Invalid education section")
        require(not item["comfort"] or (item["scope"] == "specific" and item["mode"] == "comfort_education"),
                "Comfort text outside permitted scope")
        require(isinstance(item["sources"], list) and 1 <= len(item["sources"]) <= 5,
                "Missing source")
        for src in item["sources"]:
            require(isinstance(src, dict) and set(src) == {"title", "url", "publisher"}
                    and short_text(src["title"]) and short_text(src["publisher"])
                    and safe_url(src["url"]), "Invalid education source")
    return data, hashlib.sha256(raw).hexdigest()


def base(status):
    return dict(status=status, research_only=True, clinical_use_permitted=False,
                approved_for_patient_use=False, clinical_accuracy_measured=False,
                treatment_recommendations=[], generated_medical_advice=False,
                result_sha256=None, cards=[], limitation=LIMITATION)


def accepted_digest(record):
    require(isinstance(record, dict) and record.get("stage") == "result", "Not a result")
    state = record["state"]
    result, gate = state["result"], state["unified_gate"]
    require(state["stage"] == "result" and result["status"] == "research_assessment_ready"
            and result["warning_labels"] == [] and gate["phase"] == "19.2"
            and gate["warning_status"] == "no_configured_warning_reported"
            and gate["model_invoked"] is True and gate["research_only"] is True
            and gate["clinical_use_permitted"] is False, "Result gate rejected")
    digest = fingerprint(result)
    require(gate["result_sha256"] == digest, "Result changed")
    return digest


def references(candidate):
    packets = candidate["information"]
    require(isinstance(packets, list) and tuple(p["intent"] for p in packets) == INTENTS,
            "Incomplete source projection")
    result = []
    for packet in reversed(packets):
        for group in packet["groups"]:
            scope = group["scope"]
            require(scope in REFERENCE_SCOPES, "Invalid mapping scope")
            for src in group["sources"]:
                require(short_text(src["title"]) and safe_url(src["url"])
                        and short_text(src["attribution"]), "Invalid source projection")
                ref = dict(title=src["title"], url=src["url"], scope=scope,
                           publisher=src["attribution"])
                if not any(r["url"] == ref["url"] and r["scope"] == scope for r in result):
                    result.append(ref)
    # Prefer specific mapping candidates to broad context; neither is clinically approved.
    return sorted(result, key=lambda r: ("context" in r["scope"], "candidates" in r["scope"]))[:3]


def build_research_education(record, unified_result, *, labels, library_path=LIBRARY,
                             confirmed_simulated_input=False):
    """Render a transient projection; never persist text or accept browser data."""
    if confirmed_simulated_input is not True:
        return base("simulated_confirmation_required")
    try:
        digest = accepted_digest(record)
        state, view = record["state"], unified_result
        require(isinstance(view, dict) and view["status"] == "research_source_navigation_ready"
                and view["research_only"] is True and view["clinical_use_permitted"] is False
                and view["approved_for_patient_use"] is False
                and view["clinical_care_content_approved"] is False
                and view["generated_medical_advice"] is False and view["treatment_recommendations"] == []
                and view["catalog_build_id"] == state["unified_gate"]["catalog_build_id"],
                "Verified unified source projection unavailable")
        library, library_digest = load_library(labels, library_path)
        entries = library["entries"]
        stored = state["result"]["prediction"]["candidates"]
        projected = view["condition_information"]
        require(isinstance(stored, list) and 1 <= len(stored) <= 3 and len(stored) == len(projected),
                "Invalid candidate count")
        names = [c["condition"] for c in stored]
        require(len(set(names)) == len(names) and set(names) <= set(labels), "Invalid candidates")
        # Validate all candidates and all citations before returning anything.
        refs = []
        for candidate, projection in zip(stored, projected):
            score = candidate["score"]
            require(type(score) in (float, int) and math.isfinite(score) and 0 <= score <= 1
                    and candidate["condition"] == projection["condition"]
                    and score == projection["model_score"]
                    and projection["score_is_clinical_probability"] is False, "Candidate mismatch")
            refs.append(references(projection))
        urgency = terminal_urgency(state, confirmed_simulated_input=True)
        require(urgency is not None and urgency["category"] != "emergency", "Warning category")
        # Keep comfort examples out unless every candidate has specific, low-risk
        # educational coverage AND the fictional lower-urgency branch matched.
        # This controls presentation only, never medical clearance.
        comfort_allowed = urgency["category"] == "lower_urgency" and all(
            n in entries and entries[n]["scope"] == "specific"
            and entries[n]["mode"] == "comfort_education" for n in names)
        cards = []
        for name, ref in zip(names, refs):
            if name not in entries:
                cards.append(dict(condition=name, status="reference_only" if ref else "not_covered",
                                  references=ref))
                continue
            entry = entries[name]
            cards.append(dict(condition=name, status="curated_education", scope=entry["scope"],
                              mode=entry["mode"], overview=entry["overview"], care=entry["care"],
                              comfort=entry["comfort"] if comfort_allowed else [],
                              comfort_withheld=bool(entry["comfort"]) and not comfort_allowed,
                              precautions=entry["precautions"], prevention=entry["prevention"],
                              warning_signs=entry["warning_signs"], sources=entry["sources"]))
        out = base("research_education_ready")
        out.update(result_sha256=digest, library_version=VERSION, library_sha256=library_digest,
                   source_checked_on=library["source_checked_on"], urgency_category=urgency["category"],
                   comfort_examples_visible=comfort_allowed, cards=cards)
        return out
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, OverflowError):
        return base("education_unavailable")


def education_matches_record(record, education):
    """Defensive PDF boundary; education comes only from the server projection."""
    try:
        return (isinstance(education, dict) and education["status"] == "research_education_ready"
                and education["research_only"] is True and education["clinical_use_permitted"] is False
                and education["approved_for_patient_use"] is False
                and education["result_sha256"] == accepted_digest(record)
                and education["urgency_category"] == terminal_urgency(
                    record["state"], confirmed_simulated_input=True)["category"])
    except (TypeError, ValueError, KeyError, AttributeError):
        return False
