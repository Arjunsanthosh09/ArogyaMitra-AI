"""Offline evaluation mechanics with fictional documents and synthetic embeddings."""
from __future__ import annotations

import csv
import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from test_medical_indexing import (fixture, topic, TEXT, scan, build_corpus,
                                   build_mapping, build_coverage)
from test_medical_retrieval import ControlledEncoder
from rag.build_medical_chunks import build as build_chunks
from rag.build_medical_index import build as build_index, CONFIG as EMBEDDING_CONFIG
from rag.document_loader import CorpusError
from rag.evaluate_retrieval import evaluate
from rag.medical_vector_index import resolve_backend
from rag.optimize_retrieval import optimize, SELECTION
from rag.prepare_retrieval_benchmark import (CONFIG, BENCHMARK, REPORT_DIR, group_documents, prepare)
from rag.retrieval_evaluation_runtime import (EvaluationService, choose_threshold, evaluate_threshold,
                                              read_reviewed_pool, write_csv, POOL_FIELDS)
from rag.retrieval_metrics import aggregate_metrics, metrics_at_k, unique_documents
from rag.retrieval_policy import POLICY_PATH


class MetricTests(unittest.TestCase):
    def test_known_binary_metrics(self):
        m = metrics_at_k(["a","x","b"], {"a":1,"b":1}, 3)
        self.assertAlmostEqual(m["precision"], 2/3)
        self.assertEqual(m["recall"], 1)
        self.assertEqual(m["reciprocal_rank"], 1)
        self.assertAlmostEqual(m["average_precision"], (1+2/3)/2)
        self.assertAlmostEqual(m["ndcg"], 1.5/(1+1/1.584962500721156))
        self.assertEqual(m["unjudged_returned"], 1)

    def test_graded_metrics(self):
        m = metrics_at_k(["low","high"], {"low":1,"high":2}, 2)
        self.assertLess(m["ndcg"], 1)
        self.assertGreater(m["ndcg"], 0)
        self.assertEqual(m["hit_rate"], 1)
        self.assertEqual(metrics_at_k(["high","low"], {"low":1,"high":2}, 2)["ndcg"], 1)

    def test_short_and_empty_results(self):
        m = metrics_at_k(["a"], {"a":1,"b":1}, 5)
        self.assertEqual(m["precision"], .2)
        self.assertEqual(m["precision_returned"], 1)
        self.assertEqual(m["recall"], .5)
        empty = metrics_at_k([], {"a":1}, 5)
        self.assertEqual(empty["ndcg"], 0)
        self.assertEqual(empty["abstained"], 1)

    def test_duplicate_and_no_positive_rejected(self):
        for ids,qrels in ((["a","a"],{"a":1}), (["a"],{"a":0}), ([],{"a":True})):
            with self.assertRaises(CorpusError):
                metrics_at_k(ids, qrels, 2)

    def test_no_known_positives_reported(self):
        result = aggregate_metrics([dict(ranked_ids=["a"], judgments={"a":0})], [1])
        self.assertEqual(result["no_known_positive_queries"], 1)
        self.assertIsNone(result["at_k"]["1"])

    def test_unique_documents(self):
        ranking = [{"document_id":"a","score":.9},{"document_id":"a","score":.8},
                   {"document_id":"b","score":.7}]
        self.assertEqual([r["document_id"] for r in unique_documents(ranking)], ["a","b"])

    def test_grouping_transitive(self):
        docs = {"1":dict(title="Same", document_text_sha256="x"),
                "2":dict(title=" same ", document_text_sha256="y"),
                "3":dict(title="Other", document_text_sha256="y"),
                "4":dict(title="Separate", document_text_sha256="z")}
        self.assertEqual(sorted(group_documents(docs)), [["1","2","3"],["4"]])

    def test_threshold_selection_uses_hit_floor(self):
        config = dict(selection_k=5, maximum_development_hit_rate_drop=.02)
        ex = [dict(threshold=t, at_k={"5":dict(hit_rate=h, f1_returned=f)})
              for t,h,f in [(.55,.9,.4),(.65,.89,.5),(.75,.6,.9)]]
        self.assertEqual(choose_threshold(ex,config,.55)["selected_threshold"], .65)

    def test_threshold_filtering(self):
        rows = [dict(query_id="x", judgments={"a":1}, documents=[
            dict(document_id="b", score=.9),dict(document_id="a", score=.7)])]
        low = evaluate_threshold(rows,.55,[5])
        high = evaluate_threshold(rows,.8,[5])
        self.assertEqual(low["at_k"]["5"]["hit_rate"],1)
        self.assertEqual(high["at_k"]["5"]["hit_rate"],0)

    def test_review_pool_requires_complete_labels(self):
        pool = [dict(query_id="q",query="fixture",document_id="a",title="fixture",url="",
                     grade="",reviewer_id="")]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"pool.csv"
            write_csv(p,pool,POOL_FIELDS)
            with self.assertRaises(CorpusError):
                read_reviewed_pool(p,pool)
            write_csv(p,[dict(pool[0],grade="2",reviewer_id="researcher-fixture")],POOL_FIELDS)
            self.assertEqual(read_reviewed_pool(p,pool),{"q":{"a":2}})


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        fixture(cls.root)
        # Replace identical artificial fixture texts with distinct public-style
        # fictional text, then replay all previous source integrity stages.
        articles = []
        for i,title in enumerate(("Flu","Edema","Esophagus Disorders","Anemia","Pneumonia","Tuberculosis"),1):
            body = (f"Fictional entry number {i}. This invented abstract concerns sample topic {i}. "
                    "Only artificial test material is included. ") * 6
            articles.append(topic(i,title,f"https://medlineplus.gov/fixture{i}.html",body))
        xml = ('<?xml version="1.0"?><!DOCTYPE health-topics SYSTEM "https://medlineplus.gov/xml/mplus_topics_2012-06-01.dtd">'
               f'<health-topics total="{len(articles)}" date-generated="12/10/2026 10:00:00">'
               + "".join(articles) + "</health-topics>")
        with zipfile.ZipFile(cls.root/"datasets/medlineplus/topics.zip","w") as z:
            z.writestr("topics.xml",xml)
        scan(cls.root, cls.root/"reports/medical_dataset_inspection")
        build_corpus(cls.root)
        build_mapping(cls.root)
        build_coverage(cls.root)
        build_chunks(cls.root)
        for rel in (EMBEDDING_CONFIG,POLICY_PATH,CONFIG):
            shutil.copyfile(ROOT/rel, cls.root/rel)
        backend = resolve_backend("auto")
        build_index(cls.root, backend=backend, encoder_factory=ControlledEncoder)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.copy = tempfile.TemporaryDirectory()
        self.addCleanup(self.copy.cleanup)
        self.work = Path(self.copy.name)/"fixture"
        shutil.copytree(self.root,self.work)

    @staticmethod
    def service(root):
        return EvaluationService(root,encoder_factory=ControlledEncoder)

    def test_frozen_end_to_end(self):
        a = prepare(self.work)
        b = prepare(self.work)
        self.assertEqual(a,b)
        benchmark = json.loads((self.work/BENCHMARK).read_text())
        dev = {d for c in benchmark["cases"] if c["split"]=="development" for d in c["group_documents"]}
        test = {d for c in benchmark["cases"] if c["split"]=="heldout" for d in c["group_documents"]}
        self.assertTrue(dev and test and dev.isdisjoint(test))
        with self.assertRaisesRegex(CorpusError,"development optimization"):
            evaluate(self.work,service_factory=self.service)
        before = (self.work/POLICY_PATH).read_bytes()
        choice = optimize(self.work,service_factory=self.service)
        self.assertFalse(choice["heldout_queries_used"])
        self.assertEqual(choice,optimize(self.work,service_factory=self.service))
        result = evaluate(self.work,service_factory=self.service)
        self.assertEqual(result["heldout_queries"],len(test))
        self.assertEqual(result["status"],"heldout_proxy_evaluated")
        self.assertFalse(result["clinical_accuracy_measured"])
        self.assertEqual(result,evaluate(self.work,service_factory=self.service))
        self.assertEqual(before,(self.work/POLICY_PATH).read_bytes())
        self.assertTrue((self.work/REPORT_DIR/"threshold_comparison.svg").is_file())
        # Review annotations supplied only by a synthetic test reviewer.
        with (self.work/REPORT_DIR/"heldout_review_pool.csv").open(encoding="utf-8-sig",newline="") as f:
            pool = list(csv.DictReader(f))
        qrels = {c["query_id"]:c["judgments"] for c in benchmark["cases"] if c["split"]=="heldout"}
        reviewed = self.work/"reviewed.csv"
        write_csv(reviewed, [dict(row,grade=str(qrels[row["query_id"]].get(row["document_id"],0)),
                                  reviewer_id="fixture") for row in pool], POOL_FIELDS)
        report = evaluate(self.work,reviewed_csv=reviewed,service_factory=self.service)
        self.assertEqual(report["status"],"heldout_pooled_research_judgments_evaluated")
        self.assertFalse(report["clinical_reviewer_verified"])
        self.assertEqual(report["judged_pairs"],len(pool))

    def test_modified_benchmark_rejected(self):
        prepare(self.work)
        p = self.work/BENCHMARK
        b = json.loads(p.read_text())
        b["cases"][0]["query"] = "changed"
        p.write_text(json.dumps(b))
        with self.assertRaisesRegex(CorpusError,"Benchmark changed"):
            optimize(self.work,service_factory=self.service)

    def test_tampered_development_rankings_rejected(self):
        prepare(self.work)
        optimize(self.work,service_factory=self.service)
        p = self.work/REPORT_DIR/"development_rankings.json"
        with p.open("ab") as f:
            f.write(b" ")
        with self.assertRaises(CorpusError):
            evaluate(self.work,service_factory=self.service)

    def test_prefix_matches_live_policy(self):
        service = self.service(self.work)
        result = service.experiment("academic fixture", minimum_threshold=.5)
        direct = service.search("academic fixture", research_only=True, top_k=20)
        expected = unique_documents([dict(document_id=r["citation"]["document_id"],score=r["score"])
                                     for r in direct["results"]])
        self.assertEqual([r for r in result["documents"] if r["score"]>=.55],expected)


if __name__ == "__main__":
    unittest.main()
