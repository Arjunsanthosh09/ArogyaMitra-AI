"""Deterministic, lossless research chunk boundaries; no medical interpretation."""
from __future__ import annotations

import re
from dataclasses import dataclass

from .document_loader import require, read_json

CONFIG_KEYS = {"schema_version", "version", "target_words", "max_words", "overlap_words",
               "target_characters", "max_characters", "overlap_characters"}
VERSION = "18.4.1"
ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "prof", "sr", "jr", "st", "vs", "etc", "e.g", "i.e",
                 "approx", "fig", "no", "ca", "mg", "mcg", "ml", "kg", "cm", "mm", "hr", "min",
                 "a.m", "p.m", "u.s", "u.k"}
# Soft boundaries only. No splitting at single ordinary newline inside prose.
SENTENCE_END = re.compile(r"""[.!?]+["'”’\)\]]*\s+(?=[A-Z0-9“‘"'])""")
PARAGRAPH_END = re.compile(r"\n[^\S\n]*\n(?:[^\S\n]*\n)*|\n(?=[^\S\n]*[•●▪](?:\s|$))")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    start_boundary: str
    end_boundary: str


def load_chunk_config(path):
    config = read_json(path)
    validate_config(config)
    return config


def validate_config(config):
    require(isinstance(config, dict) and set(config) == CONFIG_KEYS
            and type(config["schema_version"]) is int and config["schema_version"] == 1
            and config["version"] == VERSION, "Invalid chunk configuration schema")
    for key in CONFIG_KEYS - {"schema_version", "version"}:
        require(type(config[key]) is int and config[key] >= 0, f"Invalid integer configuration: {key}")
    require(10 <= config["target_words"] <= config["max_words"] <= 2000
            and 100 <= config["target_characters"] <= config["max_characters"] <= 20000
            and config["overlap_words"] < config["target_words"]
            and config["overlap_characters"] < config["target_characters"],
            "Chunk targets and overlap limits are inconsistent")


def word_count(text):
    return len(re.findall(r"\S+", text))


def heading_positions(text, headings):
    """Use only explicit extracted headings and unambiguous standalone lines.
    The original extracted heading list remains metadata; no inferred medical sections.
    """
    positions = []
    for heading in headings:
        if not isinstance(heading, str) or not heading.strip() or "\n" in heading:
            continue
        matches = list(re.finditer(r"(?m)^[^\S\n]*" + re.escape(heading) + r"[^\S\n]*$", text))
        if len(matches) == 1:
            match = matches[0]
            positions.append((match.start(), match.end(), heading))
    # If original heading list was duplicated, preserve only the one actual exact occurrence.
    return sorted(set(positions))


def _abbreviation_before(text, punctuation_start):
    if text[punctuation_start] != ".":
        return False
    prefix = text[max(0, punctuation_start - 35):punctuation_start + 1]
    token = re.search(r"([A-Za-z.]+)\.$", prefix)
    if not token:
        return False
    name = token.group(1).casefold()
    return (name in ABBREVIATIONS or len(name) == 1
            or bool(re.fullmatch(r"(?:[a-z]\.)+[a-z]", name)))


def atomic_spans(text, headings=()):
    require(isinstance(text, str) and bool(text.strip()), "Chunk source must be nonempty text")
    boundaries = {0: "document_start", len(text): "document_end"}
    for m in SENTENCE_END.finditer(text):
        if not _abbreviation_before(text, m.start()):
            boundaries[m.end()] = "sentence"
    for m in PARAGRAPH_END.finditer(text):
        if m.end() < len(text):
            boundaries[m.end()] = "paragraph"
    # A heading starts a unit and is kept with following content rather than isolated.
    heading_at = heading_positions(text, headings)
    for start, end, _ in heading_at:
        if start > 0:
            boundaries[start] = "explicit_heading"
        for pos in list(boundaries):
            if start < pos <= end and pos not in (0, len(text)):
                boundaries.pop(pos)
    keys = sorted(boundaries)
    units = []
    for start, end in zip(keys, keys[1:]):
        if text[start:end].strip():
            units.append(Span(start, end, boundaries[start], boundaries[end]))
        elif units:
            prev = units[-1]
            units[-1] = Span(prev.start, end, prev.start_boundary, boundaries[end])
    require(bool(units), "No nonempty source units")
    if units[0].start:
        first = units[0]
        units[0] = Span(0, first.end, "document_start", first.end_boundary)
    # Combine standalone heading units with the next nonempty unit.
    heading_texts = {h for _, _, h in heading_at}
    def only_headings(span):
        lines = [line.strip() for line in text[span.start:span.end].splitlines() if line.strip()]
        return bool(lines) and all(line in heading_texts for line in lines)
    merged = []
    i = 0
    while i < len(units):
        current = units[i]
        while only_headings(current) and i + 1 < len(units):
            i += 1
            nxt = units[i]
            current = Span(current.start, nxt.end, current.start_boundary, nxt.end_boundary)
        if only_headings(current) and merged:
            prev = merged.pop()
            current = Span(prev.start, current.end, prev.start_boundary, current.end_boundary)
        merged.append(current)
        i += 1
    require(merged[0].start == 0 and merged[-1].end == len(text)
            and all(a.end == b.start for a, b in zip(merged, merged[1:])),
            "Atomic spans do not partition source")
    return merged


def chunk_spans(text, headings, config):
    """Pack complete units, use overlap of whole units, and quarantine oversized units.

    Bounds are words and Unicode characters, not embedding-model token counts.
    A single oversized sentence/paragraph is retained verbatim, not truncated.
    """
    validate_config(config)
    units = atomic_spans(text, headings)
    counts = [word_count(text[u.start:u.end]) for u in units]

    def fits(start, end, words, chars):
        return sum(counts[start:end]) <= words and units[end - 1].end - units[start].start <= chars

    spans = []
    start = 0
    while start < len(units):
        end = start + 1
        oversized = not fits(start, end, config["max_words"], config["max_characters"])
        if not oversized:
            while end < len(units):
                if not fits(start, end + 1, config["max_words"], config["max_characters"]):
                    break
                if not fits(start, end + 1, config["target_words"], config["target_characters"]):
                    break
                end += 1
        spans.append(Span(units[start].start, units[end - 1].end,
                          units[start].start_boundary, units[end - 1].end_boundary))
        if end == len(units):
            break
        next_start = end
        if not oversized:
            # Overlap only when it leaves space for at least one unseen unit and
            # cannot repeat the same chunk. No overlap with quarantined units.
            for candidate in range(end - 1, start, -1):
                if not fits(candidate, end, config["overlap_words"], config["overlap_characters"]):
                    break
                if not fits(candidate, end + 1, config["target_words"], config["target_characters"]):
                    break
                next_start = candidate
        require(next_start > start, "Chunk generation did not advance")
        start = next_start
    return spans
