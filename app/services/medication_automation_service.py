"""Read-only projection of source-validated medicine drafts and exact reference navigation."""
from __future__ import annotations
import re

from .medication_reference_service import FIELDS, query_name, validate_entry

DRAFT_ID = re.compile(r"draft-([1-9][0-9]{0,2})\Z")


def draft_cards(analysis):
    """Input must come from PrescriptionAnalysisStore.get_view/_view_locked.

    Never invent, normalize, combine or overwrite medicine instructions. Missing
    values stay blank; the original quote and line ranges are preserved.
    """
    if not analysis or analysis["status"] != "draft":
        return []
    return [
        {**med, **{key: med.get(key) or "" for key in FIELDS},
         "entry_id": f"draft-{i}", "revision": analysis["token"],
         "candidate_index": i, "is_draft": True}
        for i, med in enumerate(analysis["display_result"]["medicines"], 1)
    ]


def reference_name(row):
    """Offer exact queries only; never infer a different ingredient or brand."""
    try:
        return query_name(row["name"])
    except (ValueError, TypeError, KeyError):
        return None


def fingerprint(row, page_count):
    """Exact saved transcription identity, including source page and every field."""
    data = validate_entry({"page": row["page"], **{k: row[k] for k in FIELDS}}, page_count)
    return (data["page"], *(data[k] for k in FIELDS))


def import_plan(cards, saved, page_count):
    """Keep each draft card; collapse exact copies only in a reviewed saved list.

    Unrepresentable fields are not truncated. The caller handles atomic capacity
    checks and stores the complete plan in a single locked transaction.
    """
    seen = {fingerprint(row, page_count) for row in saved}
    pending, invalid, duplicates = [], 0, 0
    for card in cards:
        try:
            data = validate_entry({"page": card["page"], **{k: card[k] for k in FIELDS}}, page_count)
            key = fingerprint(data, page_count)
        except (ValueError, TypeError, KeyError):
            invalid += 1
            continue
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        pending.append(data)
    return pending, duplicates, invalid


def automatic_reference(client, name, *, concept=None):
    """Advance only through unambiguous exact results.

    Even a single returned label is only a candidate public reference, not
    identity confirmation. Never choose among multiple labels or concepts.
    """
    if concept is None:
        name = query_name(name)
        concepts = client.search(name)
        if len(concepts) != 1:
            return {"stage": "concepts", "concepts": concepts, "query": name}
        concept = concepts[0]
    labels = client.labels(concept)
    if len(labels) != 1:
        return {"stage": "labels", "concept": concept, "labels": labels}
    label = labels[0]
    return {"stage": "detail", "concept": concept,
            "label": client.detail(concept, label["set_id"], label["version"]),
            "automatic_candidate": True}
