"""Load and verify the current Phase 18.2 corpus (research only)."""
import json
import re
from pathlib import Path

from .document_loader import load_inputs, read_json, require, verify_sha
from .inspect_medical_datasets import digest
from .xml_parser import parse_xml

FILES = {"medlineplus_documents.jsonl", "icmr_documents.jsonl",
         "who_documents.jsonl", "extraction_review_queue.csv", "parsing_summary.json"}


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_verified_corpus(root, *, expected=49):
    root = Path(root).resolve()
    base = root / "datasets/processed/medical_knowledge"
    pointer = base / "corpus_manifest.json"
    require(pointer.is_file(), "Run Phase 18.2 first")
    pointer_hash = digest(pointer)
    manifest = read_json(pointer)
    build_id = manifest.get("build_id", "")
    require(isinstance(build_id, str) and re.fullmatch(r"\d{8}T\d{6}Z_[a-f0-9]{10}", build_id),
            "Invalid corpus build ID")
    run = base / "runs" / build_id
    require(run.resolve().is_relative_to(base.resolve()) and not run.is_symlink(),
            "Invalid corpus run path")
    require(read_json(run / "corpus_manifest.json") == manifest, "Corpus manifests disagree")
    require(manifest.get("phase") == "18.2" and
            manifest.get("status") == "corpus_prepared_for_research_review" and
            manifest.get("approved_for_patient_use") is False and
            manifest.get("clinical_accuracy_measured") is False and
            manifest.get("research_index_scope") == "medlineplus_only_pending_mapping_review",
            "Unexpected corpus scope or approval")
    require(set(manifest["files"]) == FILES, "Unexpected corpus files")
    for name, entry in manifest["files"].items():
        path = run / name
        require(entry["path"] == f"runs/{build_id}/{name}" and path.is_file()
                and not path.is_symlink() and path.resolve().is_relative_to(run.resolve()),
                f"Unsafe corpus path: {name}")
        require(path.stat().st_size == entry["size_bytes"], f"Corpus size mismatch: {name}")
        verify_sha(path, entry["sha256"])
    inputs = load_inputs(root, expected=expected)
    require(manifest["source_hashes"] == inputs["source_hashes"] and
            manifest["inspection_report_hashes"] == inputs["report_hashes"] and
            manifest["condition_metadata_sha256"] == inputs["summary"]["condition_metadata_sha256"],
            "Corpus is stale. Rerun Phase 18.2.")
    summary = read_json(run / "parsing_summary.json")
    require(summary["build_id"] == build_id and summary["condition_count"] == expected
            and summary["guideline_index_eligible_pages"] == 0 and
            summary["patient_care_content_approved"] is False and
            summary["approved_condition_mappings"] == 0,
            "Invalid corpus summary")
    docs = read_jsonl(run / "medlineplus_documents.jsonl")
    # Replay extraction from verified XML; compare all fields except duplicate marker.
    replay, _ = parse_xml(inputs)
    seen = {}
    for doc in replay:
        doc["duplicate_of"] = seen.get(doc["text_sha256"])
        seen.setdefault(doc["text_sha256"], doc["document_id"])
    require(docs == replay and len({d["document_id"] for d in docs}) == len(docs),
            "Medical corpus does not match verified source extraction")
    require(len(docs) == manifest["records"]["medlineplus"] == summary["medlineplus_documents"],
            "MedlinePlus counts mismatch")
    for source in ("icmr", "who"):
        pages = read_jsonl(run / f"{source}_documents.jsonl")
        require(len(pages) == manifest["records"][source] == summary[f"{source}_pdf_pages"],
                "PDF counts mismatch")
        require(all(p.get("source") == source and p.get("approved_for_patient_use") is False
                    and p.get("eligible_for_research_index") is False for p in pages),
                "Unexpected guideline eligibility")
    require(digest(pointer) == pointer_hash, "Corpus changed during loading")
    return dict(conditions=[c["condition"] for c in inputs["conditions"]], documents=docs,
                manifest=manifest, manifest_sha256=pointer_hash, pointer=pointer)
