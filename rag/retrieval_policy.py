"""Phase 18.6 research-only retrieval scopes and ranking policy.

No disease inference, patient triage, treatment recommendation, or clinical
confidence. Thresholds are provisional engineering filters, not validation.
"""
from __future__ import annotations

import math
from collections import Counter
from copy import deepcopy
from numbers import Real

from .document_loader import read_json, require

MODES = (
    "general",
    "specific-candidates",
    "context-candidates",
    "reviewed-specific",
    "reviewed-context",
)
POLICY_PATH = "datasets/custom/retrieval_config.json"
KEYS = {"schema_version", "version", "default_top_k", "max_top_k",
        "min_cosine_similarity", "max_query_characters", "max_passages_per_document",
        "same_document_overlap_fraction", "research_only"}


def validate_policy(config):
    require(isinstance(config, dict) and set(config) == KEYS
            and type(config["schema_version"]) is int and config["schema_version"] == 1
            and config["version"] == "18.6.1" and config["research_only"] is True,
            "Invalid research retrieval policy")
    for key, lo, hi in (("default_top_k", 1, 20), ("max_top_k", 1, 20),
                        ("max_query_characters", 1, 8000), ("max_passages_per_document", 1, 20)):
        require(type(config[key]) is int and lo <= config[key] <= hi, f"Invalid {key}")
    require(config["default_top_k"] <= config["max_top_k"], "Default top-k exceeds maximum")
    for key, lo, hi in (("min_cosine_similarity", 0.0, 1.0),
                        ("same_document_overlap_fraction", 0.01, 1.0)):
        value = config[key]
        require(isinstance(value, Real) and not isinstance(value, bool)
                and math.isfinite(value) and lo <= value <= hi, f"Invalid {key}")
    return deepcopy(config)


def load_policy(path):
    return validate_policy(read_json(path))


def canonical_condition(name, conditions):
    require(isinstance(name, str) and bool(name.strip()), "A canonical condition is required")
    matches = [c for c in conditions if c.casefold() == name.strip().casefold()]
    require(len(matches) == 1, "Unknown condition. Use --list-conditions; no automatic alias guessing.")
    return matches[0]


def matching_links(row, mode, condition):
    """Keep unreviewed proposal and accepted baseline links strictly separate."""
    require(mode in MODES, "Unknown retrieval mode")
    if mode == "general":
        return []
    if mode in ("specific-candidates", "context-candidates"):
        tier = "specific_candidate" if mode == "specific-candidates" else "context_candidate"
        return [deepcopy(link) for link in row["candidate_links"]
                if link["condition"] == condition and link["tier"] == tier
                and link["decision"] == "pending"
                and link.get("baseline_decision_reference") != "reject"
                and link.get("approved_for_patient_use") is False
                and link.get("clinical_equivalence_verified") is False]
    decision, tier = (("accept_specific_for_research", "specific_candidate")
                      if mode == "reviewed-specific"
                      else ("accept_context_for_research", "context_candidate"))
    return [deepcopy(link) for link in row["baseline_research_links"]
            if link["condition"] == condition and link["decision"] == decision
            and link["tier"] == tier and link.get("approved_for_patient_use") is False
            and link.get("clinical_equivalence_verified") is False]


def overlap_fraction(a, b):
    if a["document_id"] != b["document_id"]:
        return 0.0
    lo = max(a["char_start"], b["char_start"])
    hi = min(a["char_end"], b["char_end"])
    shorter = min(a["char_end"] - a["char_start"], b["char_end"] - b["char_start"])
    require(shorter > 0, "Invalid source offsets")
    return max(0, hi - lo) / shorter


def rank_results(scored, policy, top_k):
    """Rank by raw cosine; exact ties use ascending stable row IDs.

    scored contains (row, raw cosine, matching links), already scoped. Do not
    alter scores to make mappings appear more reliable.
    """
    kept, seen, documents = [], set(), Counter()
    counts = dict(below_minimum_score=0, exact_duplicates_removed=0,
                  overlapping_passages_removed=0, document_cap_removed=0)
    for row, score, links in sorted(scored, key=lambda r: (-r[1], r[0]["row_id"])):
        require(math.isfinite(score) and -1.0001 <= score <= 1.0001,
                "Invalid cosine similarity")
        if score < policy["min_cosine_similarity"]:
            counts["below_minimum_score"] += 1
            continue
        if row["text_sha256"] in seen:
            counts["exact_duplicates_removed"] += 1
            continue
        if any(overlap_fraction(row, prior[0]) >= policy["same_document_overlap_fraction"]
               for prior in kept):
            counts["overlapping_passages_removed"] += 1
            continue
        if documents[row["document_id"]] >= policy["max_passages_per_document"]:
            counts["document_cap_removed"] += 1
            continue
        kept.append((row, score, links))
        seen.add(row["text_sha256"])
        documents[row["document_id"]] += 1
    counts["eligible_after_filters"] = len(kept)
    counts["omitted_by_top_k"] = max(0, len(kept) - top_k)
    return kept[:top_k], counts
