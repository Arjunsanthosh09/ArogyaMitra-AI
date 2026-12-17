"""Strict reconstruction and quality checks for research-only chunks."""
from __future__ import annotations

from .chunk_metadata import chunk_identity, section_metadata
from .document_loader import require, sha_text
from .medical_text_cleaner import quality
from .text_chunker import chunk_spans, word_count


def assess_text(text, config):
    """Do not rewrite, summarize, or repair clinical text."""
    words = word_count(text)
    issues = quality(text, minimum=1)
    if words > config["max_words"] or len(text) > config["max_characters"]:
        issues.append("oversize_atomic_unit_requires_review")
    notices = []
    if words < 25:
        notices.append("short_chunk_notice")
    return dict(word_count=words, character_count=len(text),
                blocking_quality_issues=sorted(set(issues)), quality_notices=notices,
                eligible_for_research_index=not issues,
                quality_status="review_required" if issues else "passed_research_structure")


def make_document_chunks(document, metadata, config, config_hash, corpus_build_id):
    """Create exact substring records with reversible source offsets."""
    text = document["text"]
    spans = chunk_spans(text, document["headings"], config)
    rows = []
    for number, span in enumerate(spans, 1):
        part = text[span.start:span.end]
        text_hash = sha_text(part)
        previous = spans[number - 2] if number > 1 else None
        overlap = (text[span.start:previous.end] if previous and previous.end > span.start else "")
        row = dict(metadata, chunk_id=chunk_identity(document, span.start, span.end,
                  config_hash, corpus_build_id, text_hash),
                  chunk_number=number, chunks_in_document=len(spans), text=part,
                  text_sha256=text_hash, char_start=span.start, char_end=span.end,
                  offset_unit="python_unicode_codepoints_half_open",
                  start_boundary=span.start_boundary, end_boundary=span.end_boundary,
                  overlap_with_previous_characters=len(overlap),
                  overlap_with_previous_words=word_count(overlap),
                  previous_chunk_id=None, next_chunk_id=None, duplicate_of=None,
                  exact_duplicate=False, chunker_version=config["version"], chunk_config_sha256=config_hash,
                  **section_metadata(document, span.start, span.end), **assess_text(part, config))
        rows.append(row)
    for i, row in enumerate(rows):
        row["previous_chunk_id"] = rows[i - 1]["chunk_id"] if i else None
        row["next_chunk_id"] = rows[i + 1]["chunk_id"] if i + 1 < len(rows) else None
    return rows


def mark_exact_duplicates(chunks):
    """Preserve every occurrence and source linkage; duplicates stay separately addressable."""
    seen = {}
    for c in chunks:
        h = c["text_sha256"]
        first = seen.get(h)
        if first is not None:
            require(first["text"] == c["text"], "Chunk hash collision")
        c["duplicate_of"] = first["chunk_id"] if first else None
        c["exact_duplicate"] = first is not None
        seen.setdefault(h, c)


def validate_document_chunks(document, chunks, metadata, config, config_hash, corpus_build_id):
    expected = make_document_chunks(document, metadata, config, config_hash, corpus_build_id)
    require(len(chunks) == len(expected) > 0, "Unexpected chunk count")
    require(chunks[0]["char_start"] == 0 and chunks[-1]["char_end"] == len(document["text"]),
            "Chunk source coverage incomplete")
    ids = set()
    last_start, last_end = -1, 0
    for actual, reference in zip(chunks, expected):
        require({k: v for k, v in actual.items() if k not in {"duplicate_of", "exact_duplicate"}}
                == {k: v for k, v in reference.items() if k not in {"duplicate_of", "exact_duplicate"}},
                f"Chunk reconstruction or metadata mismatch: {actual.get('chunk_id')}")
        start, end = actual["char_start"], actual["char_end"]
        require(last_start < start <= last_end and end > last_end, "Source gap or repeated/regressing chunk")
        require(actual["text"] == document["text"][start:end]
                and actual["text_sha256"] == sha_text(actual["text"]), "Chunk is not an exact source slice")
        require(actual["overlap_with_previous_words"] <= config["overlap_words"]
                and actual["overlap_with_previous_characters"] <= config["overlap_characters"],
                "Overlap exceeds configured budget")
        require(actual["chunk_id"] not in ids and actual["approved_for_patient_use"] is False
                and actual["clinical_reviewed"] is False and actual["research_only"] is True,
                "Duplicate ID or invalid clinical scope")
        if actual["eligible_for_research_index"]:
            require(actual["word_count"] <= config["max_words"]
                    and actual["character_count"] <= config["max_characters"]
                    and not actual["blocking_quality_issues"], "Eligible chunk exceeds quality limits")
        ids.add(actual["chunk_id"])
        last_start, last_end = start, end
    return True


def validate_exact_duplicates(chunks):
    seen, ids = {}, set()
    for c in chunks:
        require(c["chunk_id"] not in ids, "Global chunk ID collision")
        ids.add(c["chunk_id"])
        previous = seen.get(c["text_sha256"])
        if previous is not None:
            require(previous["text"] == c["text"], "Duplicate hash collision")
        require(c["duplicate_of"] == (previous["chunk_id"] if previous else None)
                and c["exact_duplicate"] is (previous is not None), "Duplicate audit inconsistent")
        seen.setdefault(c["text_sha256"], c)
    return True
