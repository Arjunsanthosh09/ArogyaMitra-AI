"""Phase 18.4 — prepare lossless, traceable research chunks from local MedlinePlus.
No guideline text, external pages, patient records, model training or database writes.
"""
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
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.chunk_metadata import association_index, document_metadata, load_mapping_context
from rag.chunk_validator import (make_document_chunks, mark_exact_duplicates,
                                 validate_document_chunks, validate_exact_duplicates)
from rag.corpus_loader import load_verified_corpus
from rag.document_loader import require, verify_sha
from rag.inspect_medical_datasets import digest
from rag.prepare_medical_corpus import csv_file, json_file, jsonl
from rag.text_chunker import load_chunk_config

PHASE = "18.4"


def disease_statistics(context, docs, chunks):
    """Count document candidate links separately from baseline research acceptance.
    Document-level labels are not evidence that a given chunk explains the condition.
    """
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["document_id"], []).append(c)
    documents = {d["document_id"]: d for d in docs}
    old = {r["condition"]: r for r in context["baseline_results"]}
    baseline_reviews = {r["candidate_id"]: r["decision"] for r in context["baseline_reviews"]}
    rows = []
    for result in context["selected_results"]:
        row = dict(condition=result["condition"], candidate_status=result["status"],
                   baseline_status=old[result["condition"]]["status"])
        for tier, label in (("specific_candidate", "specific_candidate"),
                            ("context_candidate", "context_candidate"),
                            ("lexical_suggestion", "lexical_hint")):
            ids = {c["document_id"] for c in result["candidates"] if c["tier"] == tier}
            require(ids <= set(documents), "Missing mapped document")
            row[label + "_documents"] = len(ids)
            row[label + "_eligible_chunks"] = sum(
                c["eligible_for_research_index"] for did in ids for c in by_doc[did])
        for decision, key in (("accept_specific_for_research", "accepted_specific_research"),
                              ("accept_context_for_research", "accepted_context_research")):
            ids = {c["document_id"] for c in old[result["condition"]]["candidates"]
                   if baseline_reviews[c["candidate_id"]] == decision}
            row[key + "_documents"] = len(ids)
            row[key + "_eligible_chunks"] = sum(c["eligible_for_research_index"] for did in ids for c in by_doc[did])
        row["clinically_approved_chunks"] = 0
        row["approved_for_patient_use"] = False
        rows.append(row)
    return rows


def chunk_summary_stats(chunks):
    values = [c["word_count"] for c in chunks]
    return dict(total_chunks=len(chunks),
                eligible_research_chunks=sum(c["eligible_for_research_index"] for c in chunks),
                review_required_chunks=sum(not c["eligible_for_research_index"] for c in chunks),
                exact_duplicate_occurrences=sum(c["exact_duplicate"] for c in chunks),
                unique_chunk_texts=len({c["text_sha256"] for c in chunks}),
                minimum_words=min(values), maximum_words=max(values),
                mean_words=round(mean(values), 2),
                maximum_characters=max(c["character_count"] for c in chunks),
                chunks_with_overlap=sum(c["overlap_with_previous_characters"] > 0 for c in chunks))


def build(root, *, expected=49, mapping_mode="coverage-proposal"):
    root = Path(root).resolve()
    corpus = load_verified_corpus(root, expected=expected)
    build_id = corpus["manifest"]["build_id"]
    context = load_mapping_context(root, corpus, mode=mapping_mode)
    config_path = root / "datasets/custom/chunking_config.json"
    config_hash = digest(config_path)
    config = load_chunk_config(config_path)
    docs = sorted(corpus["documents"], key=lambda d: d["document_id"])
    require(bool(docs), "Empty verified corpus")
    links = association_index(context, docs)
    print(f"[1/4] Verified {len(docs)} MedlinePlus documents, {len(corpus['conditions'])} model classes, mapping mode: {mapping_mode}")
    chunks = []
    grouped = {}
    metadata = {}
    for doc in docs:
        did = doc["document_id"]
        metadata[did] = document_metadata(doc, context, build_id, links[did])
        rows = make_document_chunks(doc, metadata[did], config, config_hash, build_id)
        grouped[did] = rows
        chunks.extend(rows)
    print(f"[2/4] Created {len(chunks)} exact source passages. Validating offsets and links.")
    mark_exact_duplicates(chunks)
    for doc in docs:
        did = doc["document_id"]
        validate_document_chunks(doc, grouped[did], metadata[did], config, config_hash, build_id)
    validate_exact_duplicates(chunks)
    diseases = disease_statistics(context, docs, chunks)
    statistics = chunk_summary_stats(chunks)
    docs_report = []
    for doc in docs:
        did = doc["document_id"]
        rows = grouped[did]
        docs_report.append(dict(document_id=did, title=doc["title"], url=doc["url"],
                document_text_sha256=doc["text_sha256"], source_characters=len(doc["text"]),
                reconstructed_character_coverage=1.0, **chunk_summary_stats(rows)))
    quality_report = [dict(chunk_id=c["chunk_id"], document_id=c["document_id"], title=c["title"],
        char_start=c["char_start"], char_end=c["char_end"], word_count=c["word_count"],
        character_count=c["character_count"], quality_status=c["quality_status"],
        blocking_quality_issues=c["blocking_quality_issues"], quality_notices=c["quality_notices"],
        exact_duplicate=c["exact_duplicate"], duplicate_of=c["duplicate_of"],
        eligible_for_research_index=c["eligible_for_research_index"], approved_for_patient_use=False)
        for c in chunks]
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10]
    summary = dict(project="ArogyaMitra AI", phase=PHASE, status="research_chunks_ready",
        chunk_build_id=run_id, corpus_build_id=build_id, corpus_manifest_sha256=corpus["manifest_sha256"],
        mapping_mode=mapping_mode, baseline_mapping_id=context["baseline_mapping_id"],
        baseline_mapping_manifest_sha256=context["baseline_mapping_manifest_sha256"],
        coverage_audit_id=context["coverage_audit_id"], coverage_manifest_sha256=context["coverage_manifest_sha256"],
        mapping_terminology_sha256=context["terminology_sha256"], chunk_config_sha256=config_hash,
        chunk_config=config, condition_count=len(corpus["conditions"]), medlineplus_documents=len(docs),
        documents_chunked=len(grouped), documents_with_complete_exact_source_coverage=len(grouped),
        documents_with_no_eligible_chunks=sum(not any(r["eligible_for_research_index"] for r in group)
                                              for group in grouped.values()),
        **statistics,
        blocking_quality_issue_counts=dict(Counter(i for c in chunks for i in c["blocking_quality_issues"])),
        quality_notice_counts=dict(Counter(i for c in chunks for i in c["quality_notices"])),
        selected_mapping_status_counts=dict(Counter(r["status"] for r in context["selected_results"])),
        selected_conditions_with_specific_candidates=sum(r["specific_candidates"] > 0 for r in context["selected_results"]),
        selected_conditions_with_context_only=sum(r["status"] == "context_only_review" for r in context["selected_results"]),
        selected_conditions_unmatched=[r["condition"] for r in context["selected_results"] if r["status"] == "unmatched"],
        conditions_with_eligible_specific_candidate_chunks=sum(r["specific_candidate_eligible_chunks"] > 0 for r in diseases),
        conditions_with_eligible_context_candidate_chunks=sum(r["context_candidate_eligible_chunks"] > 0 for r in diseases),
        conditions_with_eligible_accepted_specific_research_chunks=sum(r["accepted_specific_research_eligible_chunks"] > 0 for r in diseases),
        conditions_with_eligible_accepted_context_research_chunks=sum(r["accepted_context_research_eligible_chunks"] > 0 for r in diseases),
        guideline_pages_chunked=0, external_pages_downloaded=0,
        clinically_approved_chunks=0, clinical_accuracy_measured=False, approved_for_patient_use=False,
        limitations=["Word and character budgets are not embedding tokenizer limits; validate token lengths during indexing.",
                     "Sentence and paragraph segmentation is heuristic, not a clinically validated preservation of meaning.",
                     "Source slices are exact; overlap and neighboring IDs provide context but do not guarantee safe interpretation.",
                     "Document-level mapping candidates are not chunk-level evidence or condition equivalence.",
                     "Baseline research decisions are separate from proposed candidates and are not clinical authorizations.",
                     "Oversized atomic units remain verbatim but are excluded from research indexing pending review.",
                     "No guideline pages, external reference pages, patient records, prediction, treatment, triage or database writes."])
    base = root / "datasets/processed/medical_knowledge/chunks"
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stage_", dir=runs))
    final = runs / run_id
    try:
        jsonl(stage / "medical_chunks.jsonl", chunks)
        # Validate serialized content, not just the in-memory records.
        with (stage / "medical_chunks.jsonl").open(encoding="utf-8") as f:
            roundtrip = [json.loads(line) for line in f]
        require(roundtrip == chunks, "Serialized chunk records differ")
        shutil.copyfile(config_path, stage / "chunk_config_snapshot.json")
        verify_sha(stage / "chunk_config_snapshot.json", config_hash)
        json_file(stage / "chunking_summary.json", summary)
        csv_file(stage / "document_chunk_statistics.csv", docs_report, list(docs_report[0]))
        csv_file(stage / "disease_chunk_coverage.csv", diseases, list(diseases[0]))
        csv_file(stage / "chunk_quality_report.csv", quality_report, list(quality_report[0]))
        manifest = dict(project="ArogyaMitra AI", phase=PHASE, status=summary["status"], chunk_build_id=run_id,
            corpus_build_id=build_id, corpus_manifest_sha256=corpus["manifest_sha256"],
            mapping_mode=mapping_mode, baseline_mapping_id=context["baseline_mapping_id"],
            baseline_mapping_manifest_sha256=context["baseline_mapping_manifest_sha256"],
            coverage_audit_id=context["coverage_audit_id"], coverage_manifest_sha256=context["coverage_manifest_sha256"],
            mapping_terminology_sha256=context["terminology_sha256"], chunk_config_sha256=config_hash,
            total_chunks=len(chunks), eligible_research_chunks=statistics["eligible_research_chunks"],
            approved_for_patient_use=False, clinical_accuracy_measured=False,
            files={p.name: dict(path=f"runs/{run_id}/{p.name}", sha256=digest(p), size_bytes=p.stat().st_size)
                   for p in sorted(stage.iterdir())})
        json_file(stage / "chunk_manifest.json", manifest)
        print("[3/4] Exact source coverage, metadata, duplicate links and serialized output checks passed.")
        # Every input is rechecked just before publishing.
        input_hashes = context["input_hashes"] + [(config_path, config_hash),
                                                  (corpus["pointer"], corpus["manifest_sha256"])]
        cbase = corpus["pointer"].parent
        input_hashes += [(cbase / entry["path"], entry["sha256"]) for entry in corpus["manifest"]["files"].values()]
        input_hashes += [(root / path, h) for path, h in corpus["manifest"]["source_hashes"].items()]
        input_hashes += [(root / "reports/medical_dataset_inspection" / path, h)
                         for path, h in corpus["manifest"]["inspection_report_hashes"].items()]
        input_hashes.append((root / "datasets/ddxplus/release_conditions.json",
                             corpus["manifest"]["condition_metadata_sha256"]))
        for file, expected_hash in input_hashes:
            verify_sha(file, expected_hash)
        stage.rename(final)
        report = root / "reports/medical_chunking"
        report.mkdir(parents=True, exist_ok=True)
        for name in ("chunking_summary.json", "document_chunk_statistics.csv",
                     "disease_chunk_coverage.csv", "chunk_quality_report.csv"):
            tmp = report / ("." + run_id + "_" + name)
            shutil.copyfile(final / name, tmp)
            os.replace(tmp, report / name)
        tmp = base / ("." + run_id + ".tmp")
        json_file(tmp, manifest)
        os.replace(tmp, base / "chunk_manifest.json")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    print(f"[4/4] Chunk build committed: {final}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--mapping-mode", choices=("coverage-proposal", "baseline"), default="coverage-proposal",
                   help="Use verified Phase 18.3.2 proposals as candidate tags, or explicitly select the baseline")
    args = p.parse_args()
    try:
        summary = build(args.root, mapping_mode=args.mapping_mode)
    except Exception as exc:
        print(f"[ERROR] Chunk build stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, indent=2, ensure_ascii=True))
    print("Reports:", args.root.resolve() / "reports/medical_chunking")
    return 0


if __name__ == "__main__":
    sys.exit(main())
