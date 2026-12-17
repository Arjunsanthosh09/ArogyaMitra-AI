"""Offline Phase 18.5 tests: artificial source fixtures and deterministic mock embeddings."""
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rag.audit_mapping_coverage import build as build_coverage
from rag.build_disease_mapping import build as build_mapping
from rag.build_medical_chunks import build as build_chunks
from rag.build_medical_index import audit_tokens, build, load_verified_index, BASE, CONFIG
from rag.chunk_index_loader import load_verified_chunks
from rag.document_loader import CorpusError
from rag.embedding_model import (load_embedding_config, normalize_vectors,
                                 validate_normalized_vectors)
from rag.inspect_medical_datasets import scan
from rag.medical_vector_index import ExactVectorIndex, resolve_backend
from rag.prepare_medical_corpus import build as build_corpus

TERMS = ROOT / "datasets/custom/medical_terminology.json"
EXT = ROOT / "datasets/custom/coverage_extensions.json"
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


class MockEncoder:
    def __init__(self, config, *, allow_download=False):
        self.dimension = config["dimension"]
        self.max_tokens = config["max_tokens"]
        self.metadata = {"fixture": True}
        assert not allow_download

    def token_counts(self, texts, *, query=False):
        return [len(t.split())+2 for t in texts]

    def encode(self, texts, *, query=False):
        result = []
        for t in texts:
            seed = int.from_bytes(hashlib.sha256(t.encode()).digest()[:8], "little")
            result.append(np.random.default_rng(seed).normal(size=self.dimension))
        return normalize_vectors(np.asarray(result), dimension=self.dimension)

    def verify_model_files(self):
        pass


class VectorTests(unittest.TestCase):
    def test_config(self):
        self.assertEqual(load_embedding_config(ROOT / CONFIG)["dimension"], 384)

    def test_normalize(self):
        arr = normalize_vectors(np.array([[3., 4.], [0., 2.]]))
        np.testing.assert_allclose(arr, [[.6, .8], [0., 1.]])
        self.assertEqual(arr.dtype, np.float32)

    def test_reject_zero_nonfinite_and_wrong_shape(self):
        for bad in (np.zeros((2, 3)), np.array([[np.nan, 1.]]), np.ones(3)):
            with self.subTest(bad=bad), self.assertRaises(CorpusError):
                normalize_vectors(bad)
        with self.assertRaises(CorpusError):
            normalize_vectors(np.ones((2, 3)), dimension=2)

    def test_non_unit_vectors(self):
        with self.assertRaises(CorpusError):
            validate_normalized_vectors(np.ones((2, 3), dtype=np.float32))

    def check_index(self, backend):
        data = normalize_vectors(np.array([[1., 0.], [0., 1.], [-1., 0.], [1., 0.]]))
        idx = ExactVectorIndex(data, backend)
        query = data[:1].copy()
        scores, ids = idx.verify_search(query, k=8)
        np.testing.assert_allclose(scores, [[1., 1., 0., -1.]])
        self.assertEqual(set(ids[0, :2]), {0, 3})
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)
            idx.save(path)
            loaded = ExactVectorIndex.read_verified(path, backend, dimension=2, count=4)
            np.testing.assert_array_equal(loaded.vectors, data)
            loaded.verify_search(query)
            with self.assertRaises(CorpusError):
                ExactVectorIndex.read_verified(path, backend, dimension=3, count=4)

    def test_numpy(self):
        self.check_index("numpy")

    def test_faiss_if_available(self):
        if resolve_backend("auto") != "faiss":
            self.skipTest("Optional FAISS not installed")
        self.check_index("faiss")


class BuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.source = Path(cls.temp.name)
        fixture(cls.source)
        build_chunks(cls.source)
        shutil.copyfile(ROOT / CONFIG, cls.source / CONFIG)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name) / "fixture"
        shutil.copytree(self.source, self.root)

    def test_token_overflow(self):
        config = load_embedding_config(self.root / CONFIG)
        chunks = load_verified_chunks(self.root)["chunks"]
        class Overflow(MockEncoder):
            def token_counts(self, texts, **kw):
                result = super().token_counts(texts, **kw)
                result[0] = 513
                return result
        selected, metadata, audit = audit_tokens(chunks, Overflow(config), config)
        self.assertTrue(any(r["status"] == "token_limit_exceeded" for r in audit))
        self.assertTrue(any(r["status"] == "phase18_4_quality_excluded" for r in audit))
        self.assertEqual(len(selected), len(metadata))
        self.assertTrue(all(r["token_count"] <= 512 for r in metadata))

    def test_end_to_end(self):
        summary = build(self.root, backend="numpy", encoder_factory=MockEncoder)
        self.assertEqual(summary["condition_count"], 49)
        self.assertEqual(summary["source_chunks"], summary["indexed_chunks"] +
                         summary["excluded_by_chunk_quality"] + summary["excluded_by_token_limit"])
        self.assertFalse(summary["approved_for_patient_use"])
        self.assertEqual(summary["conditions_with_accepted_specific_research_vectors"], 0)
        self.assertGreater(summary["conditions_with_specific_candidate_vectors"], 0)
        saved = load_verified_index(self.root)
        self.assertEqual(len(saved["rows"]), summary["indexed_chunks"])
        self.assertTrue(all("text" not in r and r["research_only"] and
                            not r["approved_for_patient_use"] for r in saved["rows"]))

    def test_end_to_end_faiss_if_available(self):
        if resolve_backend("auto") != "faiss":
            self.skipTest("Optional FAISS not installed")
        summary = build(self.root, backend="faiss", encoder_factory=MockEncoder)
        saved = load_verified_index(self.root)
        self.assertEqual(saved["manifest"]["backend"], "faiss")
        self.assertEqual(len(saved["rows"]), summary["indexed_chunks"])

    def test_tampered_payload_rejected(self):
        summary = build(self.root, backend="numpy", encoder_factory=MockEncoder)
        path = self.root / BASE / "runs" / summary["index_build_id"] / "embeddings.npy"
        with path.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(CorpusError):
            load_verified_index(self.root)

    def test_stale_chunks_rejected(self):
        build(self.root, backend="numpy", encoder_factory=MockEncoder)
        build_chunks(self.root)
        with self.assertRaisesRegex(CorpusError, "Stale vector index"):
            load_verified_index(self.root)

    def test_tampered_chunk_build_rejected_without_new_pointer(self):
        chunk_base = self.root / "datasets/processed/medical_knowledge/chunks"
        m = json.loads((chunk_base / "chunk_manifest.json").read_text())
        target = chunk_base / m["files"]["medical_chunks.jsonl"]["path"]
        with target.open("ab") as stream:
            stream.write(b"x")
        with self.assertRaises(CorpusError):
            build(self.root, backend="numpy", encoder_factory=MockEncoder)
        self.assertFalse((self.root / BASE / "index_manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
