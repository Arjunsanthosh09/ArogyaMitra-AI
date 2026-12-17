"""Offline tests using fictional document content and synthetic embeddings."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from test_medical_indexing import fixture, scan, build_corpus, build_mapping, build_coverage
from test_medical_retrieval import ControlledEncoder
from rag.build_medical_chunks import build as build_chunks
from rag.build_medical_index import build as build_index, CONFIG
from rag.citation_builder import section_reference, valid_source_url, verified_citation
from rag.document_loader import CorpusError, sha_text
from rag.evaluate_care_information import smoke_and_audit
from rag.evidence_selector import exact_sections, heading_intent, load_policy, POLICY
from rag.medical_information_engine import MedicalInformationEngine
from rag.medical_retrieval_service import MedicalRetrievalService
from rag.medical_vector_index import resolve_backend
from rag.retrieval_policy import POLICY_PATH


class SectionTests(unittest.TestCase):
    def document(self):
        text = ("What is Fiction?\nAn invented definition.\n\n"
                "What are the symptoms of Fiction?\nInvented description.\n\n"
                "What are the treatments for Fiction?\nFictional content only.")
        return dict(document_id="medlineplus:fixture", text=text, text_sha256=sha_text(text),
                    headings=["What is Fiction?", "What are the symptoms of Fiction?",
                              "What are the treatments for Fiction?"],
                    source="medlineplus", url="https://medlineplus.gov/fixture.html",
                    source_attribution="Fictional test source")

    def test_heading_patterns_are_conservative(self):
        self.assertEqual(heading_intent("What is Fiction?"), "overview")
        self.assertEqual(heading_intent("What are the symptoms of Fiction?"), "symptoms")
        self.assertEqual(heading_intent("How is Fiction treated?"), "care")
        self.assertEqual(heading_intent("Can Fiction be prevented?"), "prevention")
        self.assertIsNone(heading_intent("What are the complications of Fiction?"))
        self.assertIsNone(heading_intent("This paragraph mentions symptoms"))

    def test_sections_exact_offsets(self):
        d = self.document()
        section, = exact_sections(d, "overview", support_start=0, support_end=len(d["text"]))
        self.assertEqual(d["text"][section["char_start"]:section["char_end"]],
                         "What is Fiction?\nAn invented definition.\n\n")
        self.assertEqual(sha_text(d["text"][:section["char_end"]]), section["text_sha256"])
        self.assertEqual(exact_sections(d, "overview", support_start=0, support_end=15), [])

    def test_no_ambiguous_sections(self):
        d = self.document()
        d["headings"].append(d["headings"][0])
        self.assertEqual(exact_sections(d, "overview", support_start=0, support_end=len(d["text"])), [])
        d = self.document()
        d["headings"] = []
        self.assertEqual(exact_sections(d, "overview", support_start=0, support_end=len(d["text"])), [])

    def test_preview_and_link_only(self):
        d = self.document()
        for intent, scope, preview, cap, expected in [
            ("overview", "specific-candidates", True, 1600, True),
            ("overview", "reviewed-specific", True, 1600, True),
            ("overview", "reviewed-specific", False, 1600, False),
            ("overview", "reviewed-context", True, 1600, False),
            ("overview", "specific-candidates", True, 10, False),
            ("care", "reviewed-specific", True, 1600, False),
        ]:
            with self.subTest(intent=intent, scope=scope, cap=cap):
                section, = exact_sections(d, intent, support_start=0, support_end=len(d["text"]))
                ref = section_reference(d, section, intent=intent, scope=scope, preview=preview, max_chars=cap)
                self.assertEqual(ref["preview"] is not None, expected)
                self.assertIs(ref["approved_for_patient_use"], False)
                if expected:
                    self.assertEqual(ref["preview"], d["text"][section["char_start"]:section["char_end"]])

    def test_url_allowlist(self):
        self.assertTrue(valid_source_url("https://medlineplus.gov/fixture.html"))
        for value in ("javascript:alert(1)", "https://medlineplus.gov.evil.test/x",
                      "https://medlineplus.gov@evil.test/x", "http://medlineplus.gov/x",
                      "https://medlineplus.gov/x?redirect=evil", "https://medlineplus.gov/spanish/x"):
            self.assertFalse(valid_source_url(value))

    def test_invalid_policy(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "policy.json"
            original = json.loads((ROOT / POLICY).read_text())
            for change in (dict(research_only=False), dict(top_k_per_scope=True),
                           dict(max_preview_characters=9000), dict(version="other")):
                p.write_text(json.dumps(dict(original, **change)))
                with self.assertRaises(CorpusError):
                    load_policy(p, {"max_top_k":20})


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        fixture(cls.root)
        # Explicit headings and distinct fictional content; no actual medical facts.
        articles = []
        for n, title in enumerate(("Anemia", "Pneumonia", "Edema", "Esophagus Disorders", "Flu"), 1):
            body = "".join(f"<h2>{heading}</h2><p>Fictional entry {n}, {label}. "
                           "This is an invented research test section and is not medical advice.</p>"
                           for heading, label in [(f"What is {title}?", "overview"),
                            (f"What are the symptoms of {title}?", "description"),
                            (f"What are the treatments for {title}?", "care")])
            articles.append(f'<health-topic id="{n}" title="{title}" language="English" '
                            f'url="https://medlineplus.gov/{title.casefold().replace(" ", "")}.html"><full-summary>{body}</full-summary></health-topic>')
        xml = ('<?xml version="1.0"?><!DOCTYPE health-topics SYSTEM "https://medlineplus.gov/xml/mplus_topics_2012-06-01.dtd">'
               f'<health-topics total="{len(articles)}" date-generated="12/10/2026 10:00:00">'
               + "".join(articles) + "</health-topics>")
        with zipfile.ZipFile(cls.root/"datasets/medlineplus/topics.zip","w") as z:
            z.writestr("topics.xml",xml)
        scan(cls.root, cls.root/"reports/medical_dataset_inspection")
        build_corpus(cls.root)
        build_mapping(cls.root)
        # A specifically marked artificial research reviewer, only on the test fixture.
        with (cls.root/"reports/disease_mapping/mapping_review.csv").open(encoding="utf-8-sig",newline="") as f:
            reader = csv.DictReader(f)
            rows, fields = list(reader), reader.fieldnames
        target = next(r for r in rows if r["condition"] == "Pneumonia" and r["tier"] == "specific_candidate")
        target.update(decision="accept_specific_for_research", reviewer="fictional-fixture",
                      rationale="Exercise research review separation in a synthetic test.",
                      review_date="2026-12-17")
        review = cls.root/"review.csv"
        with review.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        build_mapping(cls.root, review_path=review)
        build_coverage(cls.root)
        for rel in (CONFIG, POLICY_PATH, POLICY, "datasets/custom/chunking_config.json"):
            shutil.copyfile(ROOT/rel, cls.root/rel)
        build_chunks(cls.root)
        build_index(cls.root, backend=resolve_backend("auto"), encoder_factory=ControlledEncoder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.work = Path(td.name)/"fixture"
        shutil.copytree(self.root, self.work)
        self.engine = MedicalInformationEngine(self.work, retrieval_factory=lambda root, **kw:
            MedicalRetrievalService(root, encoder_factory=ControlledEncoder, **kw))

    def packet(self, condition="Anemia", **kw):
        return self.engine.build_packet(condition, research_only=True, **kw)

    def test_pending_specific_not_reviewed(self):
        p = self.packet(previews=True)
        self.assertEqual(p["status"], "pending_specific_sources_for_review")
        self.assertEqual(p["source_groups"]["reviewed-specific"]["sources"], [])
        s = p["source_groups"]["specific-candidates"]["sources"][0]
        self.assertTrue(s["matching_source_sections"])
        self.assertIsNotNone(s["matching_source_sections"][0]["preview"])
        self.assertFalse(p["clinical_care_content_approved"])

    def test_accepted_mapping_separate(self):
        p = self.packet("Pneumonia")
        self.assertEqual(p["status"], "reviewed_specific_research_sources_found")
        self.assertTrue(p["source_groups"]["reviewed-specific"]["sources"])
        self.assertFalse(p["approved_for_patient_use"])

    def test_context_and_unmapped(self):
        context = self.packet("Acute pulmonary edema", previews=True)
        self.assertEqual(context["status"], "broader_context_sources_only")
        self.assertTrue(context["source_groups"]["context-candidates"]["sources"])
        self.assertTrue(all(s["preview"] is None for d in context["source_groups"]["context-candidates"]["sources"]
                            for s in d["matching_source_sections"]))
        missing = next(c["condition"] for c in self.engine.condition_coverage() if not (
            c["specific_candidates"] or c["context_candidates"] or c["reviewed_specific"] or c["reviewed_context"]))
        p = self.packet(missing)
        self.assertEqual(p["status"], "insufficient_research_sources")
        self.assertTrue(all(not v["sources"] for v in p["source_groups"].values()))

    def test_care_link_only_no_treatment(self):
        p = self.packet("Pneumonia", intent="care", previews=True)
        s = p["source_groups"]["reviewed-specific"]["sources"][0]
        self.assertTrue(s["matching_source_sections"])
        self.assertTrue(all(r["preview"] is None for r in s["matching_source_sections"]))
        self.assertEqual(p["treatment_recommendations"], [])

    def test_guards_and_stale_policy(self):
        with self.assertRaises(CorpusError):
            self.engine.build_packet("Anemia")
        with self.assertRaises(CorpusError):
            self.packet("unsupported label")
        with self.assertRaises(CorpusError):
            self.packet(intent="medicine")
        path = self.work / POLICY
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaises(CorpusError):
            self.packet()

    def test_tampered_source_rejected(self):
        retrieval = self.engine._retrieval
        r = retrieval.search("Anemia overview", research_only=True, mode="specific-candidates",
                             condition="Anemia")["results"][0]
        chunk = self.engine._chunks[r["citation"]["chunk_id"]]
        doc = self.engine._documents[r["citation"]["document_id"]]
        verified_citation(r, chunk, doc, condition="Anemia", scope="specific-candidates")
        for bad in (dict(r, passage=r["passage"]+"x"), dict(r, matching_mapping_links=[]),
                    dict(r, citation=dict(r["citation"], url="https://evil.test/")),
                    dict(r, approved_for_patient_use=True)):
            with self.assertRaises(CorpusError):
                verified_citation(bad, chunk, doc, condition="Anemia", scope="specific-candidates")

    def test_review_audit_outputs(self):
        result = smoke_and_audit(self.engine,self.work)
        self.assertEqual(result["condition_count"],49)
        self.assertEqual(result["technical_packet_checks_passed"],result["information_requests"])
        self.assertFalse(result["manual_review_completed"])
        self.assertFalse(result["experimental_threshold_applied"])
        self.assertEqual(result["treatment_recommendations_generated"],0)
        with (self.work/"reports/care_information/source_review_queue.csv").open(encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(rows)
        self.assertTrue(all(r["decision"]=="pending" and not r["reviewer_id"] for r in rows))


if __name__ == "__main__":
    unittest.main()
