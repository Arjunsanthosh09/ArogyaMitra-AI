"""Recheck exact local source provenance; no invented references or external links."""
from __future__ import annotations

import math
from copy import deepcopy
from urllib.parse import urlsplit

from .document_loader import require, sha_text
from .evidence_selector import PREVIEW_INTENTS

MODES = {
    "reviewed-specific": ("specific_candidate", "accept_specific_for_research", "accepted_baseline_research_mapping"),
    "reviewed-context": ("context_candidate", "accept_context_for_research", "accepted_baseline_research_mapping"),
    "specific-candidates": ("specific_candidate", "pending", "pending_document_mapping_candidate"),
    "context-candidates": ("context_candidate", "pending", "pending_document_mapping_candidate"),
}
CITATION_FIELDS = ("chunk_id", "document_id", "title", "url", "source",
                   "source_attribution", "terms_url", "text_sha256", "document_text_sha256",
                   "char_start", "char_end", "section_heading_at_start")


def valid_source_url(value):
    if not isinstance(value, str) or any(c.isspace() for c in value):
        return False
    try:
        url = urlsplit(value)
        return (url.scheme == "https" and url.netloc.lower() in {"medlineplus.gov", "www.medlineplus.gov"}
                and url.path.startswith("/") and not url.query and not url.fragment
                and not url.path.casefold().startswith("/spanish/"))
    except ValueError:
        return False


def verified_citation(row, chunk, document, *, condition, scope):
    """Match result, chunk, document and approved scope. Hashes are integrity, not authenticity."""
    require(scope in MODES, "Invalid source scope")
    tier, decision, label = MODES[scope]
    c = row["citation"]
    require(set(c) == set(CITATION_FIELDS)
            and all(c[k] == chunk[k] for k in CITATION_FIELDS)
            and row["association_scope"] == label
            and row.get("research_only") is True and row.get("approved_for_patient_use") is False
            and row.get("clinical_equivalence_verified") is False,
            "Retrieved citation or scope mismatch")
    require(document["source"] == c["source"] == "medlineplus"
            and document.get("approved_for_patient_use") is False
            and document.get("clinical_reviewed") is False
            and all(document[k] == c[k] for k in
                    ("document_id", "title", "url", "source_attribution", "terms_url"))
            and valid_source_url(c["url"]) and valid_source_url(c["terms_url"]),
            "Unverified citation source")
    a, b = c["char_start"], c["char_end"]
    text = document["text"]
    require(type(a) is int and type(b) is int and 0 <= a < b <= len(text)
            and document["text_sha256"] == c["document_text_sha256"] == sha_text(text)
            and row["passage"] == chunk["text"] == text[a:b]
            and c["text_sha256"] == sha_text(row["passage"]), "Exact citation span mismatch")
    expected = []
    for link in chunk["baseline_research_links" if scope.startswith("reviewed-") else "candidate_links"]:
        if (link["condition"] == condition and link["tier"] == tier and link["decision"] == decision
                and link.get("approved_for_patient_use") is False
                and link.get("clinical_equivalence_verified") is False
                and link.get("baseline_decision_reference") != "reject"):
            expected.append(link)
    require(bool(expected) and row["matching_mapping_links"] == expected, "Mapping link provenance mismatch")
    score = row["score"]
    require(type(score) in (int, float) and math.isfinite(score) and -1.0001 <= score <= 1.0001,
            "Invalid retrieval score")
    return deepcopy(c)


def section_reference(document, section, *, intent, scope, preview, max_chars):
    """Only exact whole-section previews for educational research; never care instructions."""
    a, b = section["char_start"], section["char_end"]
    require(0 <= a < b <= len(document["text"]) and section["intent"] == intent,
            "Invalid section span")
    text = document["text"][a:b]
    require(sha_text(text) == section["text_sha256"], "Section text changed")
    record = dict(section, source=document["source"], document_id=document["document_id"],
                  document_text_sha256=document["text_sha256"], url=document["url"],
                  source_attribution=document["source_attribution"],
                  offset_basis="normalized_local_xml_full_summary_unicode_characters",
                  preview=None, approved_for_patient_use=False, section_clinically_reviewed=False)
    if intent not in PREVIEW_INTENTS:
        reason = "care_and_prevention_link_only"
    elif scope not in ("reviewed-specific", "specific-candidates"):
        reason = "broader_context_link_only"
    elif not preview:
        reason = "research_preview_not_requested"
    elif len(text) > max_chars:
        reason = "whole_section_exceeds_preview_limit"
    else:
        record["preview"] = text
        reason = "exact_unreviewed_source_section_for_research_inspection"
    record["preview_status"] = reason
    return record
