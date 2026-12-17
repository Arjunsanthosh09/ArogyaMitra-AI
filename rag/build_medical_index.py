"""Phase 18.5: build a local, research-only exact cosine vector index."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.chunk_index_loader import (load_verified_chunks, read_jsonl, verified_run, verify_inputs)
from rag.document_loader import read_json, require, verify_sha
from rag.embedding_model import BGEEncoder, load_embedding_config, package_version, validate_normalized_vectors
from rag.inspect_medical_datasets import digest
from rag.medical_vector_index import ExactVectorIndex, resolve_backend
from rag.prepare_medical_corpus import csv_file, json_file, jsonl

PHASE = "18.5"
BASE = "datasets/processed/medical_knowledge/vector_index"
CONFIG = "datasets/custom/embedding_config.json"
REPORTS = ("embedding_summary.json", "token_audit.csv", "condition_index_coverage.csv",
           "retrieval_smoke_report.json")
ARTIFACTS = set(REPORTS) | {"embeddings.npy", "vector_metadata.jsonl",
                          "embedding_config_snapshot.json", "embedding_model_metadata.json"}


def index_files(backend):
    require(backend in {"faiss", "numpy"}, "Invalid index backend")
    return ARTIFACTS | ({"medical_index.faiss"} if backend == "faiss" else set())


def vector_row(c, number, tokens):
    fields = ("chunk_id", "document_id", "title", "url", "source", "source_attribution", "terms_url",
              "text_sha256", "document_text_sha256", "char_start", "char_end",
              "section_heading_at_start", "previous_chunk_id", "next_chunk_id",
              "candidate_links", "baseline_research_links", "exact_duplicate", "duplicate_of")
    return dict(row_id=number, token_count=tokens, **{k: c[k] for k in fields},
                research_only=True, approved_for_patient_use=False, clinical_accuracy_measured=False)


def batches(items, n):
    for start in range(0, len(items), n):
        yield items[start:start+n]


def audit_tokens(chunks, encoder, config):
    eligible = [c for c in chunks if c["eligible_for_research_index"]]
    counts = {}
    for batch in batches(eligible, config["batch_size"]):
        values = encoder.token_counts([c["text"] for c in batch])
        require(len(values) == len(batch) and all(type(n) is int and n > 0 for n in values),
                "Invalid tokenizer counts")
        counts.update((c["chunk_id"], n) for c, n in zip(batch, values))
    selected, metadata, audit = [], [], []
    for c in chunks:
        tokens = counts.get(c["chunk_id"])
        status = ("phase18_4_quality_excluded" if tokens is None else
                  "token_limit_exceeded" if tokens > config["max_tokens"] else "indexed")
        row = len(selected) if status == "indexed" else None
        if row is not None:
            selected.append(c)
            metadata.append(vector_row(c, row, tokens))
        audit.append(dict(chunk_id=c["chunk_id"], document_id=c["document_id"], title=c["title"],
                          token_count=tokens, status=status, row_id=row,
                          indexed=row is not None, approved_for_patient_use=False))
    require(bool(selected), "No structurally eligible passages within the actual tokenizer limit")
    return selected, metadata, audit


def condition_coverage(conditions, rows):
    result = []
    for condition in sorted(conditions):
        row = dict(condition=condition)
        for key, links, value in (
            ("specific_candidate", "candidate_links", "specific_candidate"),
            ("context_candidate", "candidate_links", "context_candidate"),
            ("lexical_hint", "candidate_links", "lexical_suggestion"),
            ("accepted_specific_research", "baseline_research_links", "accept_specific_for_research"),
            ("accepted_context_research", "baseline_research_links", "accept_context_for_research")):
            field = "tier" if links == "candidate_links" else "decision"
            matched = [r for r in rows if any(l["condition"] == condition and l[field] == value for l in r[links])]
            row[key + "_indexed_chunks"] = len(matched)
            row[key + "_indexed_documents"] = len({r["document_id"] for r in matched})
        row.update(clinically_approved_chunks=0, approved_for_patient_use=False)
        result.append(row)
    return result


def retrieval_smoke(index, metadata, encoder=None):
    # Self-search tests serialization, row alignment, normalization and exact search—not retrieval quality.
    samples = np.linspace(0, len(metadata)-1, min(16, len(metadata)), dtype=int)
    scores, _ = index.verify_search(np.ascontiguousarray(index.vectors[samples]), k=10)
    require(bool(np.allclose(scores[:, 0], 1.0, atol=2e-5, rtol=0)), "Self-search failed")
    title_tests = []
    if encoder is not None:
        docs = list({r["document_id"]: r for r in metadata}.values())
        doc_indices = np.linspace(0, len(docs)-1, min(6, len(docs)), dtype=int)
        for pos in doc_indices:
            doc = docs[pos]
            q = [doc["title"]]
            n = encoder.token_counts(q, query=True)[0]
            if n > encoder.max_tokens:
                title_tests.append(dict(document_id=doc["document_id"], title=doc["title"], status="query_too_long"))
                continue
            query_vectors = encoder.encode(q, query=True)
            _, ids = index.verify_search(query_vectors, k=10)
            hit = any(metadata[int(i)]["document_id"] == doc["document_id"] for i in ids[0])
            title_tests.append(dict(document_id=doc["document_id"], title=doc["title"],
                                    status="evaluated", source_document_in_top_10=hit))
    return dict(status="passed", self_queries=len(samples), exact_cosine_parity=True,
                self_score_matches=len(samples), title_query_checks=title_tests,
                title_queries_evaluated=sum(r["status"] == "evaluated" for r in title_tests),
                title_query_source_hits=sum(r.get("source_document_in_top_10", False) for r in title_tests),
                clinical_accuracy_measured=False, approved_for_patient_use=False,
                limitation="Self-search and title retrieval smoke checks only; no clinical or relevance benchmark.")


def load_verified_index(root, *, expected=49):
    """Reload only trusted local generated artifacts; fail if upstream build changed."""
    root = Path(root).resolve()
    base = root / BASE
    preliminary = read_json(base / "index_manifest.json")
    m, h, run, inputs = verified_run(base, "index_manifest.json", "index_build_id",
                                    index_files(preliminary["backend"]))
    require(m.get("phase") == PHASE and m.get("status") == "research_vector_index_ready"
            and m.get("research_only") is True and m.get("approved_for_patient_use") is False
            and m.get("clinical_accuracy_measured") is False, "Unexpected index scope")
    upstream = load_verified_chunks(root, expected=expected)
    require(m["chunk_build_id"] == upstream["manifest"]["chunk_build_id"]
            and m["chunk_manifest_sha256"] == upstream["manifest_hash"]
            and m["corpus_build_id"] == upstream["manifest"]["corpus_build_id"], "Stale vector index")
    config = load_embedding_config(root / CONFIG)
    verify_sha(root / CONFIG, m["embedding_config_sha256"])
    verify_sha(run / "embedding_config_snapshot.json", m["embedding_config_sha256"])
    require(m["dimension"] == config["dimension"] and m["max_tokens"] == config["max_tokens"]
            and m["model_id"] == config["model_id"] and m["model_revision"] == config["model_revision"],
            "Index model configuration mismatch")
    rows = read_jsonl(run / "vector_metadata.jsonl")
    by_id = {c["chunk_id"]: c for c in upstream["chunks"]}
    seen = set()
    for i, row in enumerate(rows):
        chunk = by_id.get(row["chunk_id"])
        tokens = row["token_count"]
        require(chunk is not None and chunk["eligible_for_research_index"] and row["chunk_id"] not in seen
                and type(tokens) is int and 1 <= tokens <= config["max_tokens"]
                and row == vector_row(chunk, i, tokens), "Vector row metadata mismatch")
        seen.add(row["chunk_id"])
    require([r["chunk_id"] for r in rows] == [c["chunk_id"] for c in upstream["chunks"] if c["chunk_id"] in seen],
            "Vector row ordering mismatch")
    require(len(rows) == m["indexed_chunks"], "Index row count mismatch")
    summary = read_json(run / "embedding_summary.json")
    require(summary.get("index_build_id") == m["index_build_id"]
            and summary.get("chunk_manifest_sha256") == upstream["manifest_hash"]
            and summary.get("indexed_chunks") == len(rows)
            and summary.get("backend") == m["backend"]
            and summary.get("approved_for_patient_use") is False
            and summary.get("clinical_accuracy_measured") is False, "Embedding summary mismatch")
    verify_inputs(inputs + upstream["input_hashes"])
    idx = ExactVectorIndex.read_verified(run, m["backend"], dimension=m["dimension"], count=len(rows))
    retrieval_smoke(idx, rows)
    return dict(index=idx, rows=rows, manifest=m, manifest_hash=h, summary=summary)


def build(root, *, expected=49, backend=None, allow_download=False, encoder_factory=BGEEncoder):
    root = Path(root).resolve()
    upstream = load_verified_chunks(root, expected=expected)
    config_path = root / CONFIG
    config_hash = digest(config_path)
    config = load_embedding_config(config_path)
    backend = resolve_backend(backend or config["backend"])
    print(f"[1/5] Verified {len(upstream['chunks']):,} source passages. Backend: {backend}")
    encoder = encoder_factory(config, allow_download=allow_download)
    require(encoder.dimension == config["dimension"] and encoder.max_tokens == config["max_tokens"],
            "Encoder model shape mismatch")
    selected, metadata, audit = audit_tokens(upstream["chunks"], encoder, config)
    counts = Counter(r["status"] for r in audit)
    print(f"[2/5] Token checks complete: {len(selected):,} eligible; {len(audit)-len(selected):,} excluded")
    parts = []
    for i, group in enumerate(batches(selected, config["batch_size"]), 1):
        vectors = encoder.encode([c["text"] for c in group])
        validate_normalized_vectors(vectors, rows=len(group), dimension=config["dimension"])
        parts.append(vectors)
        if i % 10 == 0:
            print(f"Encoded {min(i*config['batch_size'],len(selected)):,}/{len(selected):,} passages", flush=True)
    vectors = np.ascontiguousarray(np.concatenate(parts))
    validate_normalized_vectors(vectors, rows=len(selected), dimension=config["dimension"])
    index = ExactVectorIndex(vectors, backend)
    coverage = condition_coverage(upstream["conditions"], metadata)
    print(f"[3/5] {len(vectors):,} normalized vectors, {vectors.shape[1]} dimensions")
    base = root / BASE
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    rid = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10]
    stage = Path(tempfile.mkdtemp(prefix=".stage_", dir=runs))
    final = runs / rid
    try:
        index.save(stage)
        # Roundtrip the files written here, before publishing the pointer.
        restored = ExactVectorIndex.read_verified(stage, backend, dimension=config["dimension"], count=len(metadata))
        require(bool(np.array_equal(restored.vectors, vectors)), "Serialized vectors changed")
        smoke = retrieval_smoke(restored, metadata, encoder)
        print("[4/5] Saved index roundtrip and exact cosine smoke checks passed")
        um = upstream["manifest"]
        summary = dict(project="ArogyaMitra AI", phase=PHASE, status="research_vector_index_ready",
            index_build_id=rid, chunk_build_id=um["chunk_build_id"], corpus_build_id=um["corpus_build_id"],
            chunk_manifest_sha256=upstream["manifest_hash"], embedding_config_sha256=config_hash,
            backend=backend, metric="cosine", model_id=config["model_id"], model_revision=config["model_revision"],
            dimension=config["dimension"], max_tokens=config["max_tokens"], source_chunks=len(audit),
            structurally_eligible_chunks=um["eligible_research_chunks"], indexed_chunks=len(metadata),
            excluded_by_chunk_quality=counts["phase18_4_quality_excluded"],
            excluded_by_token_limit=counts["token_limit_exceeded"],
            maximum_indexed_tokens=max(r["token_count"] for r in metadata),
            indexed_documents=len({r["document_id"] for r in metadata}), condition_count=len(coverage),
            conditions_with_specific_candidate_vectors=sum(r["specific_candidate_indexed_chunks"] > 0 for r in coverage),
            conditions_with_context_candidate_vectors=sum(r["context_candidate_indexed_chunks"] > 0 for r in coverage),
            conditions_with_accepted_specific_research_vectors=sum(r["accepted_specific_research_indexed_chunks"] > 0 for r in coverage),
            conditions_with_accepted_context_research_vectors=sum(r["accepted_context_research_indexed_chunks"] > 0 for r in coverage),
            vector_matrix_bytes=vectors.nbytes, exact_cosine_parity=True,
            title_queries_evaluated=smoke["title_queries_evaluated"], title_query_source_hits=smoke["title_query_source_hits"],
            guideline_pages_indexed=0, clinically_approved_chunks=0, clinical_accuracy_measured=False,
            approved_for_patient_use=False, research_only=True,
            limitations=["General-purpose embeddings do not establish medical meaning, equivalence or diagnostic accuracy.",
                         "Oversized token sequences excluded without truncating source text.",
                         "Mapping candidates remain document-level review tags.",
                         "Exact cosine and title smoke checks are not clinical or retrieval relevance validation.",
                         "Only MedlinePlus research passages; no real patient input, PDF guidelines, advice or MySQL writes."])
        jsonl(stage / "vector_metadata.jsonl", metadata)
        require(read_jsonl(stage / "vector_metadata.jsonl") == metadata, "Metadata serialization mismatch")
        shutil.copyfile(config_path, stage / "embedding_config_snapshot.json")
        verify_sha(stage / "embedding_config_snapshot.json", config_hash)
        json_file(stage / "embedding_model_metadata.json", dict(encoder.metadata, backend=backend,
                  faiss_version=package_version("faiss-cpu") if backend == "faiss" else None))
        json_file(stage / "embedding_summary.json", summary)
        json_file(stage / "retrieval_smoke_report.json", smoke)
        csv_file(stage / "token_audit.csv", audit, list(audit[0]))
        csv_file(stage / "condition_index_coverage.csv", coverage, list(coverage[0]))
        require({p.name for p in stage.iterdir()} == index_files(backend), "Unexpected output files")
        manifest = {k: summary[k] for k in ("project", "phase", "status", "index_build_id", "chunk_build_id",
            "corpus_build_id", "chunk_manifest_sha256", "embedding_config_sha256", "backend", "metric",
            "model_id", "model_revision", "dimension", "max_tokens", "indexed_chunks",
            "approved_for_patient_use", "clinical_accuracy_measured", "research_only")}
        manifest["files"] = {p.name: dict(path=f"runs/{rid}/{p.name}", sha256=digest(p), size_bytes=p.stat().st_size)
                             for p in sorted(stage.iterdir())}
        json_file(stage / "index_manifest.json", manifest)
        encoder.verify_model_files()
        verify_inputs(upstream["input_hashes"] + [(config_path, config_hash)])
        stage.rename(final)
        reports = root / "reports/medical_embeddings"
        reports.mkdir(parents=True, exist_ok=True)
        for name in REPORTS:
            tmp = reports / ("." + rid + "_" + name)
            shutil.copyfile(final / name, tmp)
            os.replace(tmp, reports / name)
        tmp = base / ("." + rid + ".tmp")
        json_file(tmp, manifest)
        os.replace(tmp, base / "index_manifest.json")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"[5/5] Research index committed: {final}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--backend", choices=("auto", "faiss", "numpy"))
    p.add_argument("--download-model", action="store_true", help="Opt in to download the pinned public model files")
    p.add_argument("--verify-only", action="store_true", help="Verify the saved index and source hashes without loading the encoder")
    args = p.parse_args()
    if args.verify_only and (args.download_model or args.backend):
        p.error("--verify-only cannot change backend or download a model")
    try:
        if args.verify_only:
            result = load_verified_index(args.root)
            print("Saved index verification: PASSED")
            print(f"Backend: {result['manifest']['backend']} | Vectors: {len(result['rows'])} | Source and roundtrip checks passed")
        else:
            print(json.dumps(build(args.root, backend=args.backend, allow_download=args.download_model),
                             indent=2, ensure_ascii=True))
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
