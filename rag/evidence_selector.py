"""Select exact source sections for research inspection, not clinical advice."""
from __future__ import annotations

import re
from copy import deepcopy

from .document_loader import read_json, require, sha_text
from .text_chunker import heading_positions

POLICY = "datasets/custom/care_information_policy.json"
INTENTS = ("overview", "symptoms", "causes", "prevention", "care")
SCOPES = ("reviewed-specific", "reviewed-context", "specific-candidates", "context-candidates")
# These are navigational heading patterns, NOT medical classifications.
# Only explicit, uniquely positioned source headings can match.
RULES = {
    "symptoms": r"(?:symptoms|signs and symptoms|what (?:are|is) the (?:signs and )?symptoms?(?: of .+)?)",
    "causes": r"(?:causes|risk factors|causes and risk factors|what causes .+|who is at risk for .+|what are the (?:causes|risk factors)(?: (?:of|for) .+)?)",
    "prevention": r"(?:prevention|how can .+ be prevented|can .+ be prevented|how (?:can|do) (?:i|you|we) prevent .+)",
    "care": r"(?:treatments?|management|care|what are the treatments?(?: for .+)?|how (?:is|are) .+ treated|how (?:can|do) (?:i|you|we) (?:manage|treat) .+)",
    "overview": r"(?:overview|introduction|what (?:is|are) .+)",
}
# Broad overview questions must not be interpreted as definitions if they
# contain clinical-action or other non-overview wording.
NOT_OVERVIEW = re.compile(r"\b(?:symptoms?|signs?|causes?|risks?|treatments?|diagnos\w*|complications?|prevention|prevent\w*|management|medications?|tests?|types?|stages?|effects?|benefits?|side effects?|outlook|prognosis|difference|options?|care|warnings?|chances?|recommend\w*|cures?|therap\w*)\b|\bat risk\b")
PREVIEW_INTENTS = frozenset(("overview", "symptoms", "causes"))


def load_policy(path, retrieval_policy):
    policy = read_json(path)
    require(isinstance(policy, dict) and set(policy) == {
        "schema_version", "version", "research_only", "top_k_per_scope",
        "max_sources_per_scope", "max_sections_per_source", "max_preview_characters", "intents"}
        and type(policy["schema_version"]) is int and policy["schema_version"] == 1
        and policy["version"] == "18.8.1" and policy["research_only"] is True,
        "Invalid care information policy")
    for key, lo, hi in (("top_k_per_scope", 1, retrieval_policy["max_top_k"]),
                        ("max_sources_per_scope", 1, 10),
                        ("max_sections_per_source", 1, 10),
                        ("max_preview_characters", 100, 2000)):
        require(type(policy[key]) is int and lo <= policy[key] <= hi, f"Invalid {key}")
    require(policy["max_sources_per_scope"] <= policy["top_k_per_scope"], "Invalid source cap")
    require(isinstance(policy["intents"], dict) and set(policy["intents"]) == set(INTENTS)
            and all(isinstance(v, str) and 1 <= len(v) <= 150 and re.fullmatch(r"[a-z ]+", v)
                    and v.strip() for v in policy["intents"].values()), "Invalid fixed intent queries")
    return deepcopy(policy)


def heading_intent(heading):
    h = re.sub(r"\s+", " ", heading.casefold().strip()).rstrip("?:.").strip()
    for intent, rule in RULES.items():
        if re.fullmatch(rule, h):
            if intent == "overview" and NOT_OVERVIEW.search(h):
                return None
            return intent
    return None


def exact_sections(document, intent, *, support_start, support_end):
    """Full section spans bounded by explicit headings; no cut-off sentences.

    An ambiguous/duplicate heading means its boundary cannot be trusted.
    Do not present sections from that document as verified heading spans.
    """
    require(intent in INTENTS, "Unknown information intent")
    text, headings = document["text"], document["headings"]
    require(sha_text(text) == document["text_sha256"], "Source document text mismatch")
    require(type(support_start) is int and type(support_end) is int
            and 0 <= support_start < support_end <= len(text), "Invalid support offsets")
    positions = heading_positions(text, headings)
    if len(positions) != len(headings):
        return []
    sections = []
    for i, (start, heading_end, heading) in enumerate(positions):
        end = positions[i+1][0] if i+1 < len(positions) else len(text)
        if heading_intent(heading) != intent or not text[heading_end:end].strip():
            continue
        # A retrieved chunk must intersect the body of the section, not just its heading.
        if not text[max(heading_end, support_start):min(end, support_end)].strip():
            continue
        sections.append(dict(heading=heading, intent=intent, char_start=start,
                             char_end=end, text_sha256=sha_text(text[start:end])))
    return sections
