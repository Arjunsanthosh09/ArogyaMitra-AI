"""Verify the active Phase 18.4 build before embedding its exact source text."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

from .build_medical_chunks import chunk_summary_stats
from .chunk_metadata import association_index, document_metadata, load_mapping_context
from .chunk_validator import validate_document_chunks, validate_exact_duplicates
from .corpus_loader import load_verified_corpus
from .document_loader import read_json, require, verify_sha
from .inspect_medical_datasets import digest
from .text_chunker import load_chunk_config

CHUNK_FILES = {
    "medical_chunks.jsonl", "chunk_config_snapshot.json", "chunking_summary.json",
    "document_chunk_statistics.csv", "disease_chunk_coverage.csv", "chunk_quality_report.csv",
}
RUN_PATTERN = r"[0-9]{8}T[0-9]{6}Z_[a-f0-9]{10}"


def verified_run(base, pointer_name, id_key, expected_files):
    """Return a manifest and its verified run directory; never follow arbitrary paths."""
    base = Path(base)
    pointer = base / pointer_name
    m = read_json(pointer)
    h = digest(pointer)
    rid = m.get(id_key)
    require(isinstance(rid, str) and re.fullmatch(RUN_PATTERN, rid) is not None,
            "Invalid versioned build identifier")
    run = base / "runs" / rid
    require(run.is_dir() and not run.is_symlink()
            and run.resolve().is_relative_to(base.resolve()), "Invalid run directory")
    inner = run / pointer_name
    require(inner.is_file() and not inner.is_symlink(), "Run manifest absent")
    verify_sha(inner, h)
    require(set(m["files"]) == set(expected_files), "Unexpected manifest artifacts")
    inputs = [(pointer, h), (inner, h)]
    for name in sorted(expected_files):
        rec = m["files"][name]
        path = run / name
        require(rec["path"] == f"runs/{rid}/{name}" and path.is_file()
                and not path.is_symlink() and path.resolve().is_relative_to(run.resolve())
                and path.stat().st_size == rec["size_bytes"], f"Invalid artifact: {name}")
        verify_sha(path, rec["sha256"])
        inputs.append((path, rec["sha256"]))
    verify_sha(pointer, h)
    return m, h, run, inputs


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        result = [json.loads(line) for line in stream]
    require(bool(result) and all(isinstance(r, dict) for r in result), "Empty or invalid JSONL")
    return result


def verify_inputs(inputs):
    for path, h in inputs:
        verify_sha(path, h)


def load_verified_chunks(root, *, expected=49):
    root = Path(root).resolve()
    base = root / "datasets/processed/medical_knowledge/chunks"
    m, h, run, inputs = verified_run(base, "chunk_manifest.json", "chunk_build_id", CHUNK_FILES)
    require(m.get("phase") == "18.4" and m.get("status") == "research_chunks_ready"
            and m.get("approved_for_patient_use") is False
            and m.get("clinical_accuracy_measured") is False, "Invalid chunk scope")
    corpus = load_verified_corpus(root, expected=expected)
    context = load_mapping_context(root, corpus, mode=m["mapping_mode"])
    relations = dict(corpus_build_id=corpus["manifest"]["build_id"],
        corpus_manifest_sha256=corpus["manifest_sha256"],
        baseline_mapping_id=context["baseline_mapping_id"],
        baseline_mapping_manifest_sha256=context["baseline_mapping_manifest_sha256"],
        coverage_audit_id=context["coverage_audit_id"],
        coverage_manifest_sha256=context["coverage_manifest_sha256"],
        mapping_terminology_sha256=context["terminology_sha256"])
    require(all(m.get(k) == v for k, v in relations.items()), "Stale corpus or mapping: rebuild chunks")
    config_path = root / "datasets/custom/chunking_config.json"
    config_hash = m["chunk_config_sha256"]
    verify_sha(config_path, config_hash)
    verify_sha(run / "chunk_config_snapshot.json", config_hash)
    config = load_chunk_config(config_path)
    chunks = read_jsonl(run / "medical_chunks.jsonl")
    docs = sorted(corpus["documents"], key=lambda d: d["document_id"])
    links = association_index(context, docs)
    grouped = defaultdict(list)
    for c in chunks:
        grouped[c["document_id"]].append(c)
    require(set(grouped) == {d["document_id"] for d in docs}, "Chunk document IDs mismatch")
    require(chunks == [c for d in docs for c in grouped[d["document_id"]]], "Chunk ordering mismatch")
    for doc in docs:
        did = doc["document_id"]
        metadata = document_metadata(doc, context, relations["corpus_build_id"], links[did])
        validate_document_chunks(doc, grouped[did], metadata, config, config_hash, relations["corpus_build_id"])
    validate_exact_duplicates(chunks)
    stats = chunk_summary_stats(chunks)
    summary = read_json(run / "chunking_summary.json")
    require(all(summary.get(k) == v for k, v in stats.items())
            and summary.get("chunk_build_id") == m["chunk_build_id"]
            and all(summary.get(k) == v for k, v in relations.items())
            and summary.get("condition_count") == len(corpus["conditions"])
            and summary.get("medlineplus_documents") == len(docs)
            and summary.get("approved_for_patient_use") is False
            and summary.get("clinical_accuracy_measured") is False
            and summary.get("guideline_pages_chunked") == 0
            and summary.get("clinically_approved_chunks") == 0
            and m["total_chunks"] == stats["total_chunks"]
            and m["eligible_research_chunks"] == stats["eligible_research_chunks"], "Chunk summary mismatch")
    cm = corpus["manifest"]
    inputs += context["input_hashes"] + [(config_path, config_hash),
                                         (corpus["pointer"], corpus["manifest_sha256"])]
    inputs += [(corpus["pointer"].parent / e["path"], e["sha256"]) for e in cm["files"].values()]
    inputs += [(root / p, sha) for p, sha in cm["source_hashes"].items()]
    inputs += [(root / "reports/medical_dataset_inspection" / p, sha)
               for p, sha in cm["inspection_report_hashes"].items()]
    inputs.append((root / "datasets/ddxplus/release_conditions.json", cm["condition_metadata_sha256"]))
    verify_inputs(inputs)
    return dict(chunks=chunks, conditions=corpus["conditions"], manifest=m,
                manifest_hash=h, input_hashes=inputs, documents=docs)
