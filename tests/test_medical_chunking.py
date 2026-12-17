"""Offline Phase 18.4 tests using artificial source documents, no patient data."""
import csv
import json
import random
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.audit_mapping_coverage import build as build_coverage
from rag.build_disease_mapping import COLUMNS, build as build_mapping
from rag.build_medical_chunks import build
from rag.chunk_metadata import section_metadata
from rag.chunk_validator import assess_text, validate_exact_duplicates, mark_exact_duplicates
from rag.document_loader import CorpusError, sha_text
from rag.inspect_medical_datasets import digest, scan
from rag.prepare_medical_corpus import build as build_corpus
from rag.text_chunker import (atomic_spans, chunk_spans, heading_positions, load_chunk_config,
                             validate_config, word_count)

TERMS = ROOT / "datasets/custom/medical_terminology.json"
EXT = ROOT / "datasets/custom/coverage_extensions.json"
CONFIG = ROOT / "datasets/custom/chunking_config.json"
TEXT = "Fictional test content only. These paragraphs are artificial, and not medical advice. " * 9
SMALL = dict(schema_version=1, version="18.4.1", target_words=25, max_words=40,
             overlap_words=10, target_characters=220, max_characters=400, overlap_characters=100)


def topic(n, title, url, body=TEXT):
    return f'<health-topic id="{n}" title="{title}" language="English" url="{url}"><full-summary><p>{body}</p></full-summary></health-topic>'


def fixture(root):
    for name in ("datasets/ddxplus", "datasets/medlineplus", "datasets/icmr", "datasets/who",
                 "datasets/custom", "trained_models/runtime"):
        (root / name).mkdir(parents=True)
    names = list(json.loads(TERMS.read_text(encoding="utf-8"))["condition_rules"])
    (root / "datasets/ddxplus/release_conditions.json").write_text(json.dumps(
        {name: {"condition_name": name, "cond-name-eng": name} for name in names}), encoding="utf-8")
    (root / "trained_models/runtime/prediction_manifest.json").write_text(
        json.dumps({"disease_names": names}), encoding="utf-8")
    for path in (TERMS, EXT):
        (root / "datasets/custom" / path.name).write_bytes(path.read_bytes())
    (root / "datasets/custom/chunking_config.json").write_text(json.dumps(SMALL), encoding="utf-8")
    articles = [
        topic(1, "Flu", "https://medlineplus.gov/flu.html"),
        topic(2, "Edema", "https://medlineplus.gov/edema.html"),
        topic(3, "Esophagus Disorders", "https://medlineplus.gov/esophagusdisorders.html"),
        topic(4, "Anemia", "https://medlineplus.gov/anemia.html"),
        topic(5, "Fictional long sentence", "https://medlineplus.gov/fictional.html", "Word " * 160),
    ]
    xml = ('<?xml version="1.0"?><!DOCTYPE health-topics SYSTEM "https://medlineplus.gov/xml/mplus_topics_2012-06-01.dtd">'
           + f'<health-topics total="{len(articles)}" date-generated="12/10/2026 10:00:00">'
           + "".join(articles) + "</health-topics>")
    with zipfile.ZipFile(root / "datasets/medlineplus/topics.zip", "w") as z:
        z.writestr("topics.xml", xml)
    for source in ("icmr", "who"):
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 550, 700), TEXT[:400])
        pdf.save(root / f"datasets/{source}/fixture.pdf")
        pdf.close()
    scan(root, root / "reports/medical_dataset_inspection")
    build_corpus(root)
    build_mapping(root)
    build_coverage(root)


class ChunkTests(unittest.TestCase):
    def test_default_config(self):
        self.assertEqual(load_chunk_config(CONFIG)["target_words"], 180)

    def test_invalid_config_overlap(self):
        with self.assertRaises(CorpusError):
            validate_config(dict(SMALL, overlap_words=25))

    def test_invalid_config_boolean(self):
        with self.assertRaises(CorpusError):
            validate_config(dict(SMALL, overlap_words=True))

    def test_empty_source_rejected(self):
        with self.assertRaises(CorpusError):
            atomic_spans("    ")

    def test_atomic_complete_reconstruction(self):
        text = " First artificial sentence. Second sentence.\n\n• First bullet\n• Second bullet.  "
        spans = atomic_spans(text)
        self.assertEqual("".join(text[s.start:s.end] for s in spans), text)

    def test_decimal_abbreviation_not_split(self):
        text = "Dr. Example wrote U.S. on the fictional record. A value was 2.5 units, e.g. One example. Next sentence."
        spans = atomic_spans(text)
        parts = [text[s.start:s.end] for s in spans]
        self.assertTrue(any("Dr. Example wrote U.S." in p for p in parts))
        self.assertTrue(any("2.5 units, e.g. One example." in p for p in parts))

    def test_unicode_and_negation_preserved(self):
        text = "Not a recommendation. The fictional symbol is 3.5 µg/m², ≤ 4. Keep NOT. " * 7
        spans = chunk_spans(text, [], SMALL)
        self.assertTrue(any("3.5 µg/m², ≤ 4." in text[s.start:s.end] for s in spans))
        self.assertTrue(any("Keep NOT." in text[s.start:s.end] for s in spans))
        self.assertEqual((spans[0].start, spans[-1].end), (0, len(text)))

    def test_overlap_and_progress(self):
        text = ("This fictional sentence has seven test words. Another sentence has seven sample words. "
                "A third sentence contains invented example words. ") * 6
        spans = chunk_spans(text, [], SMALL)
        self.assertTrue(any(a.end > b.start for a, b in zip(spans, spans[1:])))
        for a, b in zip(spans, spans[1:]):
            self.assertLess(a.start, b.start)
            self.assertLess(a.end, b.end)
            self.assertLessEqual(b.start, a.end)
            self.assertLessEqual(word_count(text[b.start:a.end]), SMALL["overlap_words"])
            self.assertLessEqual(a.end - b.start, SMALL["overlap_characters"])

    def test_zero_overlap(self):
        spans = chunk_spans(TEXT, [], dict(SMALL, overlap_words=0, overlap_characters=0))
        self.assertTrue(all(a.end == b.start for a, b in zip(spans, spans[1:])))

    def test_whole_oversize_quarantined(self):
        text = "Fictional " * 300
        spans = chunk_spans(text, [], SMALL)
        self.assertEqual(len(spans), 1)
        self.assertEqual(text[spans[0].start:spans[0].end], text)
        report = assess_text(text, SMALL)
        self.assertIn("oversize_atomic_unit_requires_review", report["blocking_quality_issues"])
        self.assertFalse(report["eligible_for_research_index"])

    def test_huge_unbroken_unit_quarantined(self):
        text = "a" * 1000
        self.assertEqual(len(chunk_spans(text, [], SMALL)), 1)
        self.assertFalse(assess_text(text, SMALL)["eligible_for_research_index"])

    def test_short_chunk_notice_only(self):
        r = assess_text("Fictional short text.", SMALL)
        self.assertTrue(r["eligible_for_research_index"])
        self.assertIn("short_chunk_notice", r["quality_notices"])

    def test_heading_preserved_not_invented(self):
        text = "Overview\n\nFictional paragraph content. Next paragraph.\n\nActual Heading\n\nMore fictional content."
        spans = atomic_spans(text, ["Overview", "Actual Heading", "Not Present"])
        parts = [text[s.start:s.end].strip() for s in spans]
        self.assertNotIn("Overview", parts)
        self.assertNotIn("Actual Heading", parts)
        start = text.index("More fictional")
        m = section_metadata({"text": text, "headings": ["Overview", "Actual Heading", "Not Present"]},
                             start, len(text))
        self.assertEqual(m["section_heading_at_start"], "Actual Heading")
        self.assertNotIn("Not Present", m["explicit_headings_in_chunk"])

    def test_consecutive_headings_remain_with_prose(self):
        text = "First Heading\n\nSecond Heading\n\nFictional prose. Next fictional sentence."
        units = atomic_spans(text, ["First Heading", "Second Heading"])
        self.assertIn("Fictional prose.", text[units[0].start:units[0].end])

    def test_control_character_quarantined(self):
        self.assertFalse(assess_text("Fictional\x01text", SMALL)["eligible_for_research_index"])

    def test_ambiguous_heading_not_inferred(self):
        self.assertEqual(heading_positions("Same\nText.\nSame\nMore text.", ["Same"]), [])

    def test_no_heading_inference_from_keyword(self):
        self.assertEqual(heading_positions("Symptoms are discussed here.", ["Symptoms"]), [])

    def test_duplicates_keep_occurrences(self):
        rows = [{"chunk_id": "a", "text_sha256": sha_text("Same"), "text": "Same"},
                {"chunk_id": "b", "text_sha256": sha_text("Same"), "text": "Same"}]
        mark_exact_duplicates(rows)
        self.assertIsNone(rows[0]["duplicate_of"])
        self.assertEqual(rows[1]["duplicate_of"], "a")
        self.assertTrue(validate_exact_duplicates(rows))
        rows[1]["duplicate_of"] = "b"
        with self.assertRaises(CorpusError):
            validate_exact_duplicates(rows)

    def test_deterministic_spans(self):
        self.assertEqual(chunk_spans(TEXT, [], SMALL), chunk_spans(TEXT, [], SMALL))

    def test_randomized_complete_source_coverage(self):
        rng = random.Random(42)
        for _ in range(80):
            parts = [" ".join(["Word"] * rng.randint(1, 60)) + "." for _ in range(rng.randint(1, 25))]
            text = "\n\n".join(parts)
            spans = chunk_spans(text, [], SMALL)
            self.assertEqual((spans[0].start, spans[-1].end), (0, len(text)))
            for a, b in zip(spans, spans[1:]):
                self.assertLess(a.start, b.start)
                self.assertLess(a.end, b.end)
                self.assertLessEqual(b.start, a.end)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture(self.root)

    def read_chunks(self):
        base = self.root / "datasets/processed/medical_knowledge/chunks"
        manifest = json.loads((base / "chunk_manifest.json").read_text(encoding="utf-8"))
        for entry in manifest["files"].values():
            self.assertEqual(digest(base / entry["path"]), entry["sha256"])
        self.assertEqual(manifest["files"]["chunk_config_snapshot.json"]["sha256"], manifest["chunk_config_sha256"])
        path = base / manifest["files"]["medical_chunks.jsonl"]["path"]
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_end_to_end_and_candidate_metadata(self):
        source = self.root / "datasets/processed/medical_knowledge"
        baseline = source / "mappings/mapping_manifest.json"
        coverage = source / "mapping_coverage/coverage_manifest.json"
        before = (baseline.read_bytes(), coverage.read_bytes())
        summary = build(self.root)
        self.assertEqual(summary["documents_chunked"], 5)
        self.assertEqual(summary["documents_with_complete_exact_source_coverage"], 5)
        self.assertEqual(summary["condition_count"], 49)
        self.assertEqual(summary["mapping_mode"], "coverage-proposal")
        self.assertGreater(summary["total_chunks"], 5)
        self.assertGreater(summary["review_required_chunks"], 0)
        self.assertEqual(summary["clinically_approved_chunks"], 0)
        self.assertEqual(summary["guideline_pages_chunked"], 0)
        self.assertFalse(summary["approved_for_patient_use"])
        self.assertEqual((baseline.read_bytes(), coverage.read_bytes()), before)
        chunks = self.read_chunks()
        flu = [c for c in chunks if c["title"] == "Flu"]
        self.assertTrue(flu)
        self.assertTrue(any(link["condition"] == "Influenza" and link["tier"] == "specific_candidate"
                            and link["decision"] == "pending" for link in flu[0]["candidate_links"]))
        self.assertFalse(any(link["eligible_for_condition_specific_research_retrieval"]
                             for c in chunks for link in c["candidate_links"]))
        self.assertTrue(all(not c["approved_for_patient_use"] for c in chunks))
        self.assertTrue(all(c["source"] == "medlineplus" for c in chunks))
        self.assertTrue(any(c["exact_duplicate"] for c in chunks))
        self.assertTrue(all(not c["eligible_for_research_index"]
                            for c in chunks if c["title"] == "Fictional long sentence"))

    def test_repeated_build_has_stable_chunk_ids(self):
        first_summary = build(self.root)
        first = [c["chunk_id"] for c in self.read_chunks()]
        second_summary = build(self.root)
        second = [c["chunk_id"] for c in self.read_chunks()]
        self.assertEqual(first, second)
        self.assertNotEqual(first_summary["chunk_build_id"], second_summary["chunk_build_id"])

    def test_baseline_only_mode(self):
        summary = build(self.root, mapping_mode="baseline")
        self.assertIsNone(summary["coverage_audit_id"])
        self.assertEqual(summary["mapping_mode"], "baseline")
        flu = [c for c in self.read_chunks() if c["title"] == "Flu"]
        self.assertTrue(all(not any(l["condition"] == "Influenza" for l in c["candidate_links"]) for c in flu))

    def test_tampered_coverage_stops(self):
        base = self.root / "datasets/processed/medical_knowledge/mapping_coverage"
        manifest = json.loads((base / "coverage_manifest.json").read_text())
        path = base / manifest["files"]["proposed_mapping_candidates.json"]["path"]
        with path.open("a") as f:
            f.write("\n")
        with self.assertRaises(CorpusError):
            build(self.root)
        self.assertFalse((self.root / "datasets/processed/medical_knowledge/chunks/chunk_manifest.json").exists())

    def test_coverage_stale_after_baseline_rebuild(self):
        build_mapping(self.root)
        with self.assertRaises(CorpusError):
            build(self.root)

    def test_baseline_research_acceptance_separate(self):
        path = self.root / "reports/disease_mapping/mapping_review.csv"
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        anemia = next(r for r in rows if r["condition"] == "Anemia" and r["tier"] == "specific_candidate")
        anemia.update(decision="accept_specific_for_research", reviewer="Fictional reviewer",
                      review_date="2026-12-17", rationale="Fictional research-only test decision")
        review = self.root / "review.csv"
        with review.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        build_mapping(self.root, review_path=review)
        build_coverage(self.root)
        summary = build(self.root)
        self.assertEqual(summary["conditions_with_eligible_accepted_specific_research_chunks"], 1)
        anemia_chunk = next(c for c in self.read_chunks() if c["title"] == "Anemia")
        self.assertEqual(anemia_chunk["baseline_research_links"][0]["decision"], "accept_specific_for_research")
        self.assertEqual(anemia_chunk["candidate_links"][0]["decision"], "pending")
        self.assertFalse(anemia_chunk["approved_for_patient_use"])


if __name__ == "__main__":
    unittest.main()
