"""Offline technical tests (artificial corpus/embeddings, real vector search)."""
import shutil
import tempfile
import unittest
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Existing Phase 18.5 fixture. unittest discover -s tests adds tests to sys.path.
from test_medical_indexing import fixture, MockEncoder

from rag.build_medical_chunks import build as build_chunks
from rag.build_medical_index import build as build_index, BASE, CONFIG
from rag.document_loader import CorpusError, sha_text
from rag.embedding_model import MODEL_FILES
from rag.medical_retrieval_service import MedicalRetrievalService
from rag.medical_vector_index import resolve_backend
from rag.retrieval_policy import POLICY_PATH, load_policy, matching_links, rank_results, validate_policy
from rag.search_medical_knowledge import smoke_test


class ControlledEncoder(MockEncoder):
    """Synthetic orthogonal vectors; deliberately NOT semantic embeddings."""
    def __init__(self, config, *, allow_download=False):
        super().__init__(config, allow_download=allow_download)
        self.metadata = dict(model_id=config["model_id"], revision=config["model_revision"],
            dimension=self.dimension, max_tokens=self.max_tokens, pooling="cls", normalization="l2",
            device="cpu", document_prefix="", query_instruction=config["query_instruction"],
            model_file_hashes={f: "a"*64 for f in MODEL_FILES})
        self.calls = 0

    def encode(self, texts, *, query=False):
        self.calls += 1
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, t in enumerate(texts):
            out[i, 1 if query and t == "off topic fixture" else 0] = 1
        return out


def sample_row(i, *, doc="d1", text_hash=None, start=0, end=100):
    return dict(row_id=i, document_id=doc, text_sha256=text_hash or str(i), char_start=start,
                char_end=end, candidate_links=[], baseline_research_links=[])


def link(tier, decision, condition="Anemia", **kw):
    return dict(condition=condition, tier=tier, decision=decision,
                approved_for_patient_use=False, clinical_equivalence_verified=False, **kw)


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.policy = load_policy(ROOT / POLICY_PATH)

    def test_invalid_policy(self):
        for change in (dict(min_cosine_similarity=float("nan")), dict(default_top_k=True),
                       dict(research_only=False), dict(max_top_k=1)):
            with self.subTest(change=change), self.assertRaises(CorpusError):
                validate_policy(dict(self.policy, **change))

    def test_candidate_and_reviewed_scopes(self):
        row = sample_row(0)
        row["candidate_links"] = [link("specific_candidate", "pending"),
                                  link("context_candidate", "pending"),
                                  link("specific_candidate", "reject"),
                                  link("specific_candidate", "pending", baseline_decision_reference="reject")]
        row["baseline_research_links"] = [link("specific_candidate", "accept_specific_for_research")]
        self.assertEqual(len(matching_links(row, "specific-candidates", "Anemia")), 1)
        self.assertEqual(len(matching_links(row, "context-candidates", "Anemia")), 1)
        self.assertEqual(len(matching_links(row, "reviewed-specific", "Anemia")), 1)
        self.assertEqual(matching_links(row, "reviewed-context", "Anemia"), [])
        self.assertEqual(matching_links(row, "specific-candidates", "Pneumonia"), [])
        self.assertEqual(matching_links(row, "general", None), [])

    def test_rank_filters_and_top_k(self):
        scored = [(sample_row(0), .9, []),
                  (sample_row(1, doc="different", text_hash="0"), .89, []),
                  (sample_row(2, start=20, end=120), .88, []),
                  (sample_row(3, start=150, end=250), .87, []),
                  (sample_row(4, start=300, end=400), .86, []),
                  (sample_row(5, doc="d2"), .8, []),
                  (sample_row(6, doc="d3"), .2, [])]
        result, counts = rank_results(scored, self.policy, 2)
        self.assertEqual([r[0]["row_id"] for r in result], [0, 3])
        self.assertEqual(counts["exact_duplicates_removed"], 1)
        self.assertEqual(counts["overlapping_passages_removed"], 1)
        self.assertEqual(counts["document_cap_removed"], 1)
        self.assertEqual(counts["below_minimum_score"], 1)
        self.assertEqual(counts["omitted_by_top_k"], 1)

    def test_deterministic_ties(self):
        result, _ = rank_results([(sample_row(3, doc="a"), .8, []),
                                  (sample_row(1, doc="b"), .8, [])], self.policy, 2)
        self.assertEqual([r[0]["row_id"] for r in result], [1, 3])


class ServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        fixture(cls.base)
        build_chunks(cls.base)
        for relative in (CONFIG, POLICY_PATH):
            shutil.copyfile(ROOT / relative, cls.base / relative)
        build_index(cls.base, backend="numpy", encoder_factory=ControlledEncoder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.temp2 = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp2.cleanup)
        self.root = Path(self.temp2.name) / "fixture"
        shutil.copytree(self.base, self.root)
        self.service = MedicalRetrievalService(self.root, encoder_factory=ControlledEncoder)

    def search(self, query="academic fixture", **kwargs):
        return self.service.search(query, research_only=True, **kwargs)

    def test_general_citations_and_no_query_echo(self):
        matched = self.search(top_k=3)
        self.assertEqual(matched["status"], "results_found_research_only")
        self.assertTrue(matched["returned_count"] > 0)
        self.assertNotIn("query", matched)
        for result in matched["results"]:
            self.assertEqual(result["citation"]["text_sha256"], sha_text(result["passage"]))
            self.assertEqual(result["citation"]["source"], "medlineplus")
            self.assertEqual(result["matching_mapping_links"], [])
            self.assertIs(result["approved_for_patient_use"], False)

    def test_specific_scope_before_top_k(self):
        result = self.search(mode="specific-candidates", condition="anemia", top_k=1)
        self.assertEqual(result["condition"], "Anemia")
        self.assertEqual(result["returned_count"], 1)
        row = result["results"][0]
        self.assertTrue(all(l["condition"] == "Anemia" and l["tier"] == "specific_candidate"
                            for l in row["matching_mapping_links"]))
        self.assertEqual(row["association_scope"], "pending_document_mapping_candidate")

    def test_context_scope(self):
        c = next(r for r in self.service.condition_coverage() if r["context_candidates"] > 0)
        result = self.search(mode="context-candidates", condition=c["condition"])
        self.assertGreater(result["returned_count"], 0)
        self.assertTrue(all(l["tier"] == "context_candidate" for r in result["results"]
                            for l in r["matching_mapping_links"]))

    def test_reviewed_no_fallback(self):
        for mode in ("reviewed-specific", "reviewed-context"):
            result = self.search(mode=mode, condition="Anemia")
            self.assertEqual(result["reason"], "no_accepted_research_mapping")
            self.assertEqual(result["results"], [])

    def test_unmapped_no_fallback(self):
        condition = next(r["condition"] for r in self.service.condition_coverage()
                         if r["specific_candidates"] == 0 and r["context_candidates"] == 0)
        result = self.search(mode="specific-candidates", condition=condition)
        self.assertEqual(result["reason"], "no_pending_candidate_mapping")
        self.assertEqual(result["results"], [])

    def test_below_threshold(self):
        result = self.search("off topic fixture")
        self.assertEqual(result["reason"], "no_passages_above_research_score_filter")
        self.assertEqual(result["returned_count"], 0)

    def test_query_and_scope_validation(self):
        for query, kw in (("", {}), ("x"*2001, {}), ("a "*513, {}), ("x", dict(top_k=True)),
                          ("x", dict(mode="unknown")), ("x", dict(condition="Anemia")),
                          ("x", dict(mode="reviewed-specific", condition="unknown"))):
            with self.subTest(kw=kw), self.assertRaises(CorpusError):
                self.search(query, **kw)
        with self.assertRaises(CorpusError):
            self.service.search("x")

    def test_reuses_cached_encoder(self):
        self.search()
        self.search()
        self.assertEqual(self.service._encoder.calls, 2)

    def test_stale_cached_pointer_detected(self):
        p = self.root / BASE / "index_manifest.json"
        with p.open("ab") as out:
            out.write(b" ")
        with self.assertRaisesRegex(CorpusError, "changed"):
            self.search()

    def test_model_mismatch_detected(self):
        class WrongEncoder(ControlledEncoder):
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                self.metadata["model_file_hashes"]["model.safetensors"] = "b"*64
        with self.assertRaisesRegex(CorpusError, "hashes differ"):
            MedicalRetrievalService(self.root, encoder_factory=WrongEncoder)

    def test_smoke_report_contract(self):
        report = smoke_test(self.service)
        self.assertEqual(report["passed_cases"], report["executed_cases"])
        self.assertFalse(report["relevance_benchmark_performed"])
        self.assertFalse(report["approved_for_patient_use"])

    def test_faiss_if_available(self):
        if resolve_backend("auto") != "faiss":
            self.skipTest("Optional FAISS not installed")
        build_index(self.root, backend="faiss", encoder_factory=ControlledEncoder)
        real = MedicalRetrievalService(self.root, encoder_factory=ControlledEncoder)
        a = self.service  # previous cached index must not be used
        with self.assertRaises(CorpusError):
            a.search("academic fixture", research_only=True)
        result = real.search("academic fixture", research_only=True, mode="specific-candidates",
                             condition="Anemia", top_k=2)
        self.assertEqual(result["backend"], "faiss")
        self.assertGreater(result["returned_count"], 0)


if __name__ == "__main__":
    unittest.main()
