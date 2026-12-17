"""Phase 18.3.2 tests: fictional corpus and existing mapping pipeline, no patient data."""
import csv
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.audit_mapping_coverage import (build, candidate_changes, compare_results, coverage_metrics,
    investigate_gaps, load_extensions, propose_terms, phrase_found, safe_reference)
from rag.build_disease_mapping import build as build_mapping, COLUMNS, review_rows
from rag.condition_mapper import load_terminology, map_conditions
from rag.document_loader import CorpusError
from rag.inspect_medical_datasets import digest, scan
from rag.prepare_medical_corpus import build as build_corpus

TERMS = ROOT / "datasets/custom/medical_terminology.json"
EXT = ROOT / "datasets/custom/coverage_extensions.json"
TEXT = "Fictional test content only. These paragraphs are artificial, and not medical advice. " * 5


def doc(title, url, *, n=1, aliases=(), text=TEXT):
    return dict(document_id=f"medlineplus:{n}", title=title, aliases=list(aliases), text=text,
                url=url, source="medlineplus", eligible_for_research_index=True,
                approved_for_patient_use=False, text_sha256="a" * 64)


def topic(n, title, url, body=TEXT):
    return f'<health-topic id="{n}" title="{title}" language="English" url="{url}"><full-summary><p>{body}</p></full-summary></health-topic>'


def fixture(root):
    for name in ("datasets/ddxplus", "datasets/medlineplus", "datasets/icmr", "datasets/who",
                 "datasets/custom", "trained_models/runtime"):
        (root / name).mkdir(parents=True)
    data = json.loads(TERMS.read_text(encoding="utf-8"))
    names = list(data["condition_rules"])
    (root / "datasets/ddxplus/release_conditions.json").write_text(json.dumps(
        {name: {"condition_name": name, "cond-name-eng": name} for name in names}), encoding="utf-8")
    (root / "trained_models/runtime/prediction_manifest.json").write_text(
        json.dumps({"disease_names": names}), encoding="utf-8")
    (root / "datasets/custom/medical_terminology.json").write_bytes(TERMS.read_bytes())
    (root / "datasets/custom/coverage_extensions.json").write_bytes(EXT.read_bytes())
    articles = [
        topic(1, "Flu", "https://medlineplus.gov/flu.html"),
        topic(2, "Edema", "https://medlineplus.gov/edema.html"),
        topic(3, "Esophagus Disorders", "https://medlineplus.gov/esophagusdisorders.html"),
        topic(4, "Anemia", "https://medlineplus.gov/anemia.html"),
        topic(5, "Fictional topic", "https://medlineplus.gov/fictional.html", TEXT + " Epiglottitis."),
    ]
    xml = ('<?xml version="1.0"?><!DOCTYPE health-topics SYSTEM "https://medlineplus.gov/xml/mplus_topics_2012-06-01.dtd">'
           + f'<health-topics total="{len(articles)}" date-generated="12/10/2026 10:00:00">'
           + "".join(articles) + "</health-topics>")
    with zipfile.ZipFile(root / "datasets/medlineplus/topics.zip", "w") as z:
        z.writestr("topics.xml", xml)
    for source in ("icmr", "who"):
        pdf = pymupdf.open()
        page = pdf.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 550, 700), TEXT)
        pdf.save(root / f"datasets/{source}/fixture.pdf")
        pdf.close()
    scan(root, root / "reports/medical_dataset_inspection")
    build_corpus(root)
    build_mapping(root)


class CoverageTests(unittest.TestCase):
    def setUp(self):
        names = json.loads(TERMS.read_text(encoding="utf-8"))["condition_rules"]
        self.names = list(names)
        self.terms = load_terminology(TERMS, self.names)
        self.extensions = load_extensions(EXT, self.names)

    def results(self, names, docs, terms=None, term_hash="old"):
        return map_conditions(names, docs, terms or self.terms, corpus_build_id="fixture",
                              terminology_sha256=term_hash)

    def propose(self, names, docs):
        old = self.results(names, docs)
        # In production all classes are scored; restrict test fixture extensions to target subset.
        extension = dict(self.extensions, conditions={name: self.extensions["conditions"][name] for name in names})
        new_terms, audit = propose_terms(self.terms, extension, old, docs)
        new = self.results(names, docs, new_terms, "new")
        return old, new, new_terms, audit

    def test_flu_specific_candidate(self):
        old, new, terms, audit = self.propose(["Influenza"], [doc("Flu", "https://medlineplus.gov/flu.html")])
        self.assertEqual(old[0]["status"], "unmatched")
        self.assertEqual(new[0]["status"], "specific_candidate_review")
        self.assertEqual(audit[0]["status"], "added_to_proposed_dictionary")
        self.assertFalse(new[0]["candidates"][0]["approved_for_patient_use"])

    def test_edema_is_context_only(self):
        _, new, _, _ = self.propose(["Acute pulmonary edema"], [doc("Edema", "https://medlineplus.gov/edema.html")])
        self.assertEqual(new[0]["status"], "context_only_review")
        self.assertEqual(new[0]["specific_candidates"], 0)

    def test_boerhaave_is_context_only(self):
        _, new, _, _ = self.propose(["Boerhaave"], [doc("Esophagus Disorders", "https://medlineplus.gov/esophagusdisorders.html")])
        self.assertEqual(new[0]["status"], "context_only_review")

    def test_wrong_url_not_accepted(self):
        _, _, _, audit = self.propose(["Influenza"], [doc("Flu", "https://medlineplus.gov/unrelated.html")])
        self.assertEqual(audit[0]["status"], "ambiguous_or_url_mismatch_review")
        self.assertFalse(audit[0]["added"])

    def test_ambiguous_alias_not_added(self):
        _, _, _, audit = self.propose(["Influenza"], [
            doc("Flu", "https://medlineplus.gov/flu.html"),
            doc("Other", "https://medlineplus.gov/other.html", n=2, aliases=("Flu",))])
        self.assertFalse(audit[0]["added"])

    def test_missing_topic_not_added(self):
        _, new, _, audit = self.propose(["Influenza"], [doc("Other", "https://medlineplus.gov/other.html")])
        self.assertEqual(new[0]["status"], "unmatched")
        self.assertEqual(audit[0]["status"], "no_matching_local_topic")

    def test_original_terms_unchanged(self):
        original = json.dumps(self.terms, sort_keys=True)
        self.propose(["Influenza"], [doc("Flu", "https://medlineplus.gov/flu.html")])
        self.assertEqual(original, json.dumps(self.terms, sort_keys=True))

    def test_flu_existing_specific_not_replaced(self):
        _, new, _, audit = self.propose(["Influenza"], [
            doc("Influenza", "https://medlineplus.gov/influenza.html"),
            doc("Flu", "https://medlineplus.gov/flu.html", n=2)])
        self.assertEqual(new[0]["specific_candidates"], 1)
        self.assertEqual(audit[0]["status"], "specific_candidate_already_exists")

    def test_mentions_are_never_mappings(self):
        docs = [doc("Unrelated", "https://medlineplus.gov/unrelated.html",
                    text="Fictional text mentions epiglottitis.")]
        results = self.results(["Epiglottitis"], docs)
        gaps, hints, refs = investigate_gaps(results, docs, self.terms, self.extensions)
        self.assertEqual(results[0]["status"], "unmatched")
        self.assertEqual(hints[0]["disposition"], "search_hint_not_mapping")
        self.assertFalse(refs[0]["in_local_corpus"])
        self.assertEqual(gaps[0]["hint_count"], 1)

    def test_whole_phrase(self):
        self.assertFalse(phrase_found("fluctuation", "flu"))
        self.assertTrue(phrase_found("A Flu topic.", "Flu"))

    def test_reference_rejects_nonapproved_domain(self):
        with self.assertRaises(CorpusError):
            safe_reference("https://example.com/flu.html")

    def test_candidate_change_review_not_inherited(self):
        docs = [doc("Anemia", "https://medlineplus.gov/anemia.html")]
        old = self.results(["Anemia"], docs)
        new = self.results(["Anemia"], docs, term_hash="new")
        prior = review_rows(old, "fixture", "old")
        prior[0]["decision"] = "accept_specific_for_research"
        changes = candidate_changes(old, new, prior)
        self.assertEqual(changes[0]["baseline_decision_reference"], "accept_specific_for_research")
        self.assertEqual(changes[0]["proposed_decision"], "pending")
        self.assertEqual(changes[0]["change"], "same_evidence_new_version")
        self.assertNotEqual(changes[0]["baseline_candidate_id"], changes[0]["proposed_candidate_id"])

    def test_coverage_metrics_separate_context(self):
        docs = [doc("Flu", "https://medlineplus.gov/flu.html"),
                doc("Edema", "https://medlineplus.gov/edema.html", n=2)]
        old, new, _, _ = self.propose(["Influenza", "Acute pulmonary edema"], docs)
        report = coverage_metrics(new)
        self.assertEqual(report["any_candidate"], 2)
        self.assertEqual(report["specific_candidates"], 1)
        self.assertEqual(report["context_only"], 1)
        self.assertEqual(sum(r["newly_covered"] for r in compare_results(old, new)), 2)

    def test_tampered_extensions_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = json.loads(EXT.read_text())
            bad["conditions"]["Influenza"]["proposed_terms"][0]["reference_url"] = "https://example.com/flu.html"
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(bad))
            with self.assertRaises(CorpusError):
                load_extensions(path, self.names)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        fixture(self.root)

    def test_end_to_end_non_mutating_and_hashes(self):
        base = self.root / "datasets/processed/medical_knowledge/mappings"
        live = base / "mapping_manifest.json"
        terms = self.root / "datasets/custom/medical_terminology.json"
        old_manifest, old_terms = live.read_bytes(), terms.read_bytes()
        report = build(self.root)
        self.assertEqual(report["phase"], "18.3.2")
        self.assertEqual(report["before"]["condition_count"], 49)
        self.assertIn("Influenza", report["newly_specific_conditions"])
        self.assertEqual(report["terminology_additions"], 3)
        self.assertFalse(report["approved_for_patient_use"])
        self.assertEqual(report["reviews_carried_forward"], 0)
        self.assertEqual(live.read_bytes(), old_manifest)
        self.assertEqual(terms.read_bytes(), old_terms)
        output = self.root / "datasets/processed/medical_knowledge/mapping_coverage"
        manifest = json.loads((output / "coverage_manifest.json").read_text())
        for entry in manifest["files"].values():
            self.assertEqual(digest(output / entry["path"]), entry["sha256"])
        rows = self.root / "reports/disease_mapping_coverage/proposed_mapping_review.csv"
        with rows.open(encoding="utf-8-sig", newline="") as f:
            self.assertTrue(all(r["decision"] == "pending" for r in csv.DictReader(f)))

    def test_baseline_tampering_stops(self):
        base = self.root / "datasets/processed/medical_knowledge/mappings"
        pointer = json.loads((base / "mapping_manifest.json").read_text())
        path = base / pointer["files"]["mapping_candidates.json"]["path"]
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaises(CorpusError):
            build(self.root)
        self.assertFalse((self.root / "datasets/processed/medical_knowledge/mapping_coverage/coverage_manifest.json").exists())

    def test_stale_terminology_stops(self):
        path = self.root / "datasets/custom/medical_terminology.json"
        with path.open("a", encoding="utf-8") as f:
            f.write("\n")
        with self.assertRaises(CorpusError):
            build(self.root)

    def test_existing_review_retained_in_baseline_only(self):
        review_file = self.root / "reports/disease_mapping/mapping_review.csv"
        with review_file.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        anemia = next(r for r in rows if r["condition"] == "Anemia" and r["tier"] == "specific_candidate")
        anemia.update(decision="accept_specific_for_research", reviewer="Fixture reviewer",
                      review_date="2026-12-17", rationale="Fictional test research decision")
        copied = self.root / "manual_review.csv"
        with copied.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS); w.writeheader(); w.writerows(rows)
        build_mapping(self.root, review_path=copied)
        summary = build(self.root)
        self.assertEqual(summary["baseline_review_counts"]["accept_specific_for_research"], 1)
        self.assertEqual(set(summary["proposed_review_counts"]), {"pending"})


if __name__ == "__main__":
    unittest.main()
