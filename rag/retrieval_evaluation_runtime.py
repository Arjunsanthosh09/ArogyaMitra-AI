"""Shared Phase 18.7 evaluator: score once, apply identical Phase 18.6 filters."""
from __future__ import annotations

import csv
import math
import os
import tempfile
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from .document_loader import read_json, require, verify_sha
from .embedding_model import validate_normalized_vectors
from .inspect_medical_datasets import digest
from .medical_retrieval_service import MedicalRetrievalService
from .prepare_medical_corpus import safe_csv_cell
from .prepare_retrieval_benchmark import BENCHMARK, CONFIG, document_catalog, load_config, make_benchmark
from .retrieval_metrics import aggregate_metrics, unique_documents
from .retrieval_policy import rank_results

POOL_FIELDS = ("query_id", "query", "document_id", "title", "url", "grade", "reviewer_id")


class EvaluationService(MedicalRetrievalService):
    """Research harness on the existing verified cached service. No runtime changes."""

    def experiment(self, query, *, minimum_threshold):
        require(isinstance(query, str) and 0 < len(query) <= self._policy["max_query_characters"]
                and "\x00" not in query and 0 <= minimum_threshold <= 1, "Invalid benchmark input")
        with self._lock:
            self._assert_current()
            start = perf_counter()
            counts = self._encoder.token_counts([query], query=True)
            require(len(counts) == 1 and type(counts[0]) is int
                    and 1 <= counts[0] <= self._encoder.max_tokens, "Benchmark query exceeds tokenizer limit")
            vector = self._encoder.encode([query], query=True)
            validate_normalized_vectors(vector, rows=1, dimension=self._config["dimension"])
            encoded = perf_counter()
            scores, ids = self._index.search(vector, k=len(self._rows))
            searched = perf_counter()
            scored = [(self._rows[int(i)], float(s), []) for s, i in zip(scores[0], ids[0])]
            policy = dict(self._policy, min_cosine_similarity=minimum_threshold)
            kept, counts = rank_results(scored, policy, self._policy["max_top_k"])
            ranked = perf_counter()
            self._assert_current()
            # For all higher thresholds the greedy result is a prefix of this
            # ranking: removing lower ranked scores cannot affect earlier decisions.
            docs = unique_documents([dict(document_id=r["document_id"], score=s)
                                     for r, s, _ in kept])
            return dict(documents=docs, eligible_passages_at_minimum=counts["eligible_after_filters"],
                        latency_ms=dict(encoding=(encoded-start)*1000, vector_search=(searched-encoded)*1000,
                                        ranking=(ranked-searched)*1000, core_total=(ranked-start)*1000))

    def benchmark_context(self, root):
        root = Path(root).resolve()
        self._assert_current()
        self._encoder.verify_model_files()
        config_hash = digest(root / CONFIG)
        config = load_config(root / CONFIG, self._policy)
        benchmark_path = root / BENCHMARK
        bh = digest(benchmark_path)
        benchmark = read_json(benchmark_path)
        expected = make_benchmark(self._rows, config, self._policy, self._manifest,
                                  self._manifest_hash, config_hash, self._policy_hash)
        require(benchmark == expected, "Benchmark changed or stale; prepare a new versioned experiment")
        verify_sha(root / CONFIG, config_hash)
        verify_sha(benchmark_path, bh)
        return dict(benchmark=benchmark, benchmark_sha256=bh, config=config,
                    baseline=self._policy["min_cosine_similarity"],
                    catalog=document_catalog(self._rows),
                    index_manifest_sha256=self._manifest_hash,
                    retrieval_policy_sha256=self._policy_hash,
                    evaluation_config_sha256=config_hash,
                    index_build_id=self._manifest["index_build_id"])

    def check_context(self, root, ctx):
        self._assert_current()
        self._encoder.verify_model_files()
        verify_sha(Path(root) / BENCHMARK, ctx["benchmark_sha256"])
        verify_sha(Path(root) / CONFIG, ctx["evaluation_config_sha256"])


def identity(ctx):
    return {k: ctx[k] for k in ("benchmark_sha256", "index_manifest_sha256",
                               "retrieval_policy_sha256", "evaluation_config_sha256", "index_build_id")}


def collect(service, ctx, split, *, minimum_threshold):
    require(split in ("development", "heldout"), "Invalid evaluation split")
    # warm one public academic label, not a counted query
    service.experiment("Medical information overview", minimum_threshold=minimum_threshold)
    rows, timings = [], []
    cases = [q for q in ctx["benchmark"]["cases"] if q["split"] == split]
    for i, case in enumerate(cases, 1):
        result = service.experiment(case["query"], minimum_threshold=minimum_threshold)
        rows.append(dict(query_id=case["query_id"], judgments=case["judgments"],
                         documents=result["documents"]))
        timings.append(result["latency_ms"])
        if i % 10 == 0 or i == len(cases):
            print(f"{split}: {i}/{len(cases)} queries", flush=True)
    return rows, latency_summary(timings)


def latency_summary(timings):
    result = {}
    for key in ("encoding", "vector_search", "ranking", "core_total"):
        values = sorted(t[key] for t in timings)
        require(bool(values), "No latency samples")
        result[key] = dict(mean_ms=mean(values), median_ms=median(values),
                           p95_ms=values[math.ceil(.95*len(values))-1], max_ms=max(values))
    return dict(samples=len(timings), measurements=result,
                scope="Warm query encoding + all-vector search + ranking at minimum threshold; excludes startup, integrity checks and file output.")


def evaluate_threshold(rows, threshold, ks, *, judgments_override=None):
    examples = []
    for row in rows:
        ranked = [d["document_id"] for d in row["documents"] if d["score"] >= threshold]
        judgments = row["judgments"] if judgments_override is None else judgments_override[row["query_id"]]
        examples.append(dict(ranked_ids=ranked, judgments=judgments))
    return aggregate_metrics(examples, ks)


def validate_rankings(rows, ctx, split, minimum):
    cases = [q for q in ctx["benchmark"]["cases"] if q["split"] == split]
    require([r["query_id"] for r in rows] == [q["query_id"] for q in cases], "Ranking query set mismatch")
    for row, case in zip(rows, cases):
        require(row["judgments"] == case["judgments"], "Ranking target mismatch")
        docs = row["documents"]
        require(isinstance(docs, list) and len(docs) <= 20
                and len({d["document_id"] for d in docs}) == len(docs)
                and all(d["document_id"] in ctx["catalog"] and type(d["score"]) in (int, float)
                        and math.isfinite(d["score"]) and minimum <= d["score"] <= 1.0001 for d in docs)
                and all(a["score"] >= b["score"] for a,b in zip(docs,docs[1:])),
                "Invalid recorded document ranking")


def choose_threshold(experiments, config, baseline):
    """Development-only: maximize known-target F1, retaining baseline hit rate.

    Reject thresholds with a hit-rate drop greater than the configured tolerance.
    Ties prefer higher hit rate, then a higher threshold. Never modify live policy.
    """
    k = str(config["selection_k"])
    base = next(e["at_k"][k] for e in experiments if e["threshold"] == baseline)
    floor = max(0.0, base["hit_rate"] - config["maximum_development_hit_rate_drop"])
    allowed = [e for e in experiments if e["at_k"][k]["hit_rate"] + 1e-12 >= floor]
    require(bool(allowed), "No eligible threshold")
    best = max(allowed, key=lambda e: (e["at_k"][k]["f1_returned"],
                                      e["at_k"][k]["hit_rate"], e["threshold"]))
    return dict(selected_threshold=best["threshold"], hit_rate_floor=floor,
                baseline_threshold=baseline, selection_k=config["selection_k"],
                objective="development macro known-target F1 using precision among returned documents",
                tie_break="higher development hit rate, then higher threshold",
                clinical_threshold_calibrated=False, runtime_policy_modified=False)


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", newline="", dir=path.parent, delete=False) as f:
            temp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for row in rows:
                writer.writerow({key: safe_csv_cell(row.get(key, "")) for key in fields})
        os.replace(temp, path)
    finally:
        if temp is not None and temp.exists():
            temp.unlink()


def metrics_csv_rows(experiments):
    for exp in experiments:
        for k, values in exp["at_k"].items():
            if values is not None:
                yield dict(threshold=exp["threshold"], k=int(k), **values)


def review_pool(rows, ctx):
    cases = {q["query_id"]: q for q in ctx["benchmark"]["cases"]}
    result = []
    for row in rows:
        # Include known title targets even when retrieval misses them.
        ids = sorted(set(row["judgments"]) | {d["document_id"] for d in row["documents"]})
        for doc in ids:
            ref = ctx["catalog"][doc]
            result.append(dict(query_id=row["query_id"], query=cases[row["query_id"]]["query"],
                               document_id=doc, title=ref["title"], url=ref["url"],
                               grade="", reviewer_id=""))
    return result


def read_reviewed_pool(path, expected_pool):
    """All frozen pool pairs need an explicit 0/1/2 and a reviewer identifier.

    These are self-declared research judgments; reviewer identity and clinical
    qualification are not verified. No approval of medical care is inferred.
    """
    expected = {(r["query_id"], r["document_id"]) for r in expected_pool}
    found, judgments = set(), {}
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == list(POOL_FIELDS), "Reviewed CSV columns do not match the frozen pool")
        for row in reader:
            key = (row["query_id"], row["document_id"])
            require(key in expected and key not in found, "Unknown or duplicate judged pair")
            require(row["grade"].strip() in ("0","1","2") and bool(row["reviewer_id"].strip()),
                    "Every pooled document needs a grade 0/1/2 and reviewer_id")
            found.add(key)
            judgments.setdefault(key[0], {})[key[1]] = int(row["grade"].strip())
    require(found == expected, "Incomplete review pool")
    return judgments


def threshold_chart(path, experiments, k):
    """Dependency-free SVG plot of actual development proxy metrics."""
    width, height, left, top, right, bottom = 760, 420, 65, 78, 720, 345
    n = len(experiments)
    xs = [left+i*(right-left)/(n-1) for i in range(n)]
    y = lambda v: bottom-(bottom-top)*v
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" fill="#152637">',
             '<text x="32" y="29" font-size="20" font-weight="bold">Development threshold comparison</text>',
             f'<text x="32" y="48" font-size="12">Title-target proxy metrics at K={k} — not clinical accuracy</text>']
    for tick in (0,.25,.5,.75,1):
        yy=y(tick)
        lines.extend([f'<line x1="{left}" y1="{yy}" x2="{right}" y2="{yy}" stroke="#dde4ea"/>',
                      f'<text x="{left-12}" y="{yy+4}" font-size="12" text-anchor="end">{tick:.2f}</text>'])
    for x, exp in zip(xs, experiments):
        lines.append(f'<text x="{x}" y="{bottom+20}" font-size="12" text-anchor="middle">{exp["threshold"]:.2f}</text>')
    for field, color, label, lx in (("f1_returned","#2563eb","Known-target F1",200),
                                   ("hit_rate","#0e856d","Hit rate",450)):
        values = [exp["at_k"][str(k)][field] for exp in experiments]
        points = " ".join(f"{x:.2f},{y(v):.2f}" for x,v in zip(xs,values))
        lines.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for x,v in zip(xs,values):
            lines.append(f'<circle cx="{x}" cy="{y(v)}" r="4" fill="{color}"/>')
        lines.append(f'<circle cx="{lx}" cy="397" r="4" fill="{color}"/><text x="{lx+10}" y="401" font-size="13">{label}</text>')
    lines.append('<text x="392" y="382" font-size="13" text-anchor="middle">Minimum cosine similarity</text></g></svg>')
    Path(path).write_text("\n".join(lines), encoding="utf-8")
