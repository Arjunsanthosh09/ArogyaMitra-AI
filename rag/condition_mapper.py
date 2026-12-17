"""Conservative terminology search. A candidate is never a clinical equivalence."""
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from urllib.parse import urlparse

from .document_loader import require, read_json

RELATIONS = {"specific_terminology_candidate", "broader_context", "related_context"}
SCOPES = {"condition_specific_review", "compound_or_uncertain"}
DOMAINS = {"medlineplus.gov", "www.medlineplus.gov", "www.ncbi.nlm.nih.gov", "www.cancer.gov"}


def normalize(value):
    value = unicodedata.normalize("NFC", value).casefold()
    value = value.translate(str.maketrans({"–": "-", "—": "-", "‑": "-", "’": "'"}))
    return " ".join(value.split())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")).hexdigest()


def load_terminology(path, conditions):
    data = read_json(path)
    require(data.get("schema_version") == 1 and data.get("version")
            and data.get("status") == "research_candidates_only", "Invalid terminology schema")
    rules = data["condition_rules"]
    require(set(rules) == set(conditions), "Terminology labels must exactly match locked DDXPlus classes")
    for condition, rule in rules.items():
        require(rule["scope"] in SCOPES and isinstance(rule["terms"], list), "Invalid terminology rule")
        if "/" in condition or condition.casefold().startswith("possible "):
            require(rule["scope"] == "compound_or_uncertain", "Compound labels require context-only mapping")
        seen = set()
        for term in rule["terms"]:
            key = normalize(term["term"])
            u = urlparse(term["reference_url"])
            require(key and key not in seen and term["relationship"] in RELATIONS
                    and u.scheme == "https" and u.netloc in DOMAINS and term["note"].strip(),
                    f"Invalid or duplicate terminology for {condition}")
            seen.add(key)
    return data


def lexical_score(a, b):
    # Search hints, never equivalence. Preserve qualifiers rather than stripping them.
    x, y = normalize(a), normalize(b)
    ax, by = set(re.findall(r"\w+", x)), set(re.findall(r"\w+", y))
    for left, right in (("acute", "chronic"), ("stable", "unstable"),
                        ("benign", "malignant")):
        if (left in ax and right in by) or (right in ax and left in by):
            return 0.0
    return 0.65 * SequenceMatcher(None, x, y).ratio() + 0.35 * (
        len(ax & by) / max(1, len(ax | by)))


def map_conditions(conditions, documents, terminology, *, corpus_build_id, terminology_sha256):
    index = defaultdict(list)
    docs = {}
    for doc in documents:
        require(doc["source"] == "medlineplus" and doc["eligible_for_research_index"] is True
                and doc["approved_for_patient_use"] is False, "Unexpected candidate source")
        did = doc["document_id"]
        require(did not in docs, "Duplicate document identifier")
        docs[did] = doc
        for field, names in (("title", [doc["title"]]), ("alias", doc["aliases"])):
            for name in sorted(set(names)):
                index[normalize(name)].append((did, field, name))
    results = []
    for condition in sorted(conditions, key=normalize):
        rule = terminology["condition_rules"][condition]
        matched = defaultdict(list)
        for did, field, name in index[normalize(condition)]:
            matched[did].append(dict(kind="direct_" + field, term=condition, matched= name,
                                     field=field, relationship="specific_terminology_candidate"))
        for term in rule["terms"]:
            for did, field, name in index[normalize(term["term"])]:
                matched[did].append(dict(kind="curated_term_match", matched=name, field=field, **term))
        # Provide lexical fallback only when no direct or curated match exists.
        if not matched:
            scored = [(lexical_score(condition, doc["title"]), did) for did, doc in docs.items()]
            for score, did in sorted(scored, key=lambda v: (-v[0], v[1]))[:3]:
                if score >= 0.62:
                    matched[did].append(dict(kind="lexical_title", term=condition,
                        matched=docs[did]["title"], field="title", relationship="lexical_only",
                        search_similarity=round(score, 6)))
        candidates = []
        for did, reasons in matched.items():
            doc = docs[did]
            reasons = sorted(reasons, key=lambda r: json.dumps(r, sort_keys=True, ensure_ascii=False))
            if all(r["kind"] == "lexical_title" for r in reasons):
                tier = "lexical_suggestion"
            elif rule["scope"] == "compound_or_uncertain" or any(
                r["relationship"] in {"broader_context", "related_context"} for r in reasons):
                tier = "context_candidate"
            else:
                tier = "specific_candidate"
            candidate = dict(condition=condition, document_id=did, title=doc["title"], url=doc["url"],
                             source="medlineplus", source_attribution="MedlinePlus, National Library of Medicine",
                             text_sha256=doc["text_sha256"], tier=tier,
                             reasons=reasons, clinical_equivalence_verified=False,
                             approved_for_patient_use=False)
            candidate["candidate_id"] = fingerprint(dict(candidate=candidate,
                corpus_build_id=corpus_build_id, terminology_sha256=terminology_sha256))
            candidates.append(candidate)
        rank = {"specific_candidate": 0, "context_candidate": 1, "lexical_suggestion": 2}
        candidates.sort(key=lambda c: (rank[c["tier"]], normalize(c["title"]), c["document_id"]))
        counts = {tier: sum(c["tier"] == tier for c in candidates) for tier in rank}
        n = counts["specific_candidate"]
        status = ("multiple_specific_candidates_review" if n > 1 else
                  "specific_candidate_review" if n else
                  "context_only_review" if counts["context_candidate"] else
                  "lexical_suggestions_review" if counts["lexical_suggestion"] else "unmatched")
        results.append(dict(condition=condition, scope=rule["scope"], status=status,
                            specific_candidates=n, context_candidates=counts["context_candidate"],
                            lexical_candidates=counts["lexical_suggestion"], candidates=candidates))
    return results
