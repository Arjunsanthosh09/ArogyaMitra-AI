"""Verified mapping inputs and document-level candidate provenance for Phase 18.4."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .audit_mapping_coverage import (BUILD_ID, coverage_metrics, load_baseline,
                                      load_extensions, propose_terms)
from .build_disease_mapping import apply_reviews, review_rows
from .condition_mapper import load_terminology, map_conditions, fingerprint
from .document_loader import read_json, require, verify_sha, sha_text
from .inspect_medical_datasets import digest
from .text_chunker import heading_positions

COVERAGE_FILES = {"proposed_medical_terminology.json", "coverage_comparison.csv",
                  "terminology_audit.csv", "candidate_review_changes.csv", "source_gap_report.csv",
                  "search_hints.csv", "external_reference_queue.csv", "proposed_mapping_review.csv",
                  "proposed_mapping_candidates.json", "coverage_summary.json"}


def load_mapping_context(root: Path, corpus, *, mode="coverage-proposal"):
    """Replay both artifacts against the verified corpus. Never switch active dictionaries."""
    require(mode in {"coverage-proposal", "baseline"}, "Unknown mapping mode")
    terms_path = root / "datasets/custom/medical_terminology.json"
    original_hash = digest(terms_path)
    terms = load_terminology(terms_path, corpus["conditions"])
    baseline = load_baseline(root, corpus, terms, original_hash)
    inputs = [(terms_path, original_hash), (baseline["pointer"], baseline["pointer_hash"]),
              (baseline["run"] / "mapping_manifest.json", digest(baseline["run"] / "mapping_manifest.json"))]
    inputs.extend((baseline["run"] / name, rec["sha256"])
                  for name, rec in baseline["manifest"]["files"].items())
    ids = corpus["manifest"]["build_id"]
    baseline_id = baseline["manifest"]["mapping_id"]
    baseline_counts = coverage_metrics(baseline["results"])
    selected = baseline["results"]
    selected_reviews = baseline["reviews"]
    coverage_id = None
    coverage_hash = None
    term_hash = original_hash
    if mode == "coverage-proposal":
        path = root / "datasets/processed/medical_knowledge/mapping_coverage/coverage_manifest.json"
        require(path.is_file(), "Run Phase 18.3.2 first, or explicitly select --mapping-mode baseline")
        coverage_hash = digest(path)
        manifest = read_json(path)
        coverage_id = manifest.get("audit_id", "")
        require(isinstance(coverage_id, str) and BUILD_ID.fullmatch(coverage_id), "Invalid coverage audit ID")
        base = path.parent
        run = base / "runs" / coverage_id
        require(not run.is_symlink() and run.resolve().is_relative_to(base.resolve()), "Unsafe coverage run")
        require(read_json(run / "coverage_manifest.json") == manifest, "Coverage manifest copies disagree")
        require(manifest.get("phase") == "18.3.2" and manifest.get("status") == "coverage_proposal_ready"
                and manifest.get("baseline_mapping_id") == baseline_id
                and manifest.get("baseline_manifest_sha256") == baseline["pointer_hash"]
                and manifest.get("corpus_manifest_sha256") == corpus["manifest_sha256"]
                and manifest.get("approved_for_patient_use") is False, "Stale or invalid coverage proposal")
        require(set(manifest["files"]) == COVERAGE_FILES, "Unexpected coverage files")
        for name, rec in manifest["files"].items():
            file = run / name
            require(rec["path"] == f"runs/{coverage_id}/{name}" and file.is_file()
                    and not file.is_symlink() and file.resolve().is_relative_to(run.resolve())
                    and file.stat().st_size == rec["size_bytes"], f"Invalid coverage file: {name}")
            verify_sha(file, rec["sha256"])
            inputs.append((file, rec["sha256"]))
        inputs.extend([(path, coverage_hash), (run / "coverage_manifest.json", digest(run / "coverage_manifest.json"))])
        ext_path = root / "datasets/custom/coverage_extensions.json"
        ext_hash = digest(ext_path)
        extensions = load_extensions(ext_path, corpus["conditions"])
        inputs.append((ext_path, ext_hash))
        proposed_path = run / "proposed_medical_terminology.json"
        term_hash = digest(proposed_path)
        require(term_hash == manifest["proposed_terminology_sha256"], "Proposed terminology hash mismatch")
        proposed = load_terminology(proposed_path, corpus["conditions"])
        replay_terms, _ = propose_terms(terms, extensions, baseline["results"], corpus["documents"])
        require(replay_terms == proposed, "Coverage terminology replay mismatch")
        selected = map_conditions(corpus["conditions"], corpus["documents"], proposed,
                                  corpus_build_id=ids, terminology_sha256=term_hash)
        payload = read_json(run / "proposed_mapping_candidates.json")
        require(payload == dict(audit_id=coverage_id, corpus_build_id=ids, terminology_sha256=term_hash,
                                approved_for_patient_use=False, conditions=selected),
                "Coverage candidate replay mismatch")
        selected_reviews = apply_reviews(review_rows(selected, ids, term_hash), run / "proposed_mapping_review.csv")
        require(all(r["decision"] == "pending" for r in selected_reviews),
                "Coverage proposal contains nonpending reviews")
        summary = read_json(run / "coverage_summary.json")
        require(summary.get("audit_id") == coverage_id
                and summary.get("corpus_build_id") == ids
                and summary.get("corpus_manifest_sha256") == corpus["manifest_sha256"]
                and summary.get("baseline_mapping_id") == baseline_id
                and summary.get("baseline_manifest_sha256") == baseline["pointer_hash"]
                and summary.get("original_terminology_sha256") == original_hash
                and summary.get("proposed_terminology_sha256") == term_hash
                and summary.get("extension_sha256") == ext_hash
                and summary.get("before") == baseline_counts
                and summary.get("after") == coverage_metrics(selected)
                and summary.get("approved_for_patient_use") is False
                and summary.get("clinical_accuracy_measured") is False
                and summary.get("clinically_approved_mappings") == 0
                and summary.get("reviews_carried_forward") == 0
                and summary.get("proposed_review_counts") == ({"pending": len(selected_reviews)} if selected_reviews else {}),
                "Coverage summary replay mismatch")
    for file, h in inputs:
        verify_sha(file, h)
    return dict(mode=mode, baseline_mapping_id=baseline_id,
                baseline_mapping_manifest_sha256=baseline["pointer_hash"],
                coverage_audit_id=coverage_id, coverage_manifest_sha256=coverage_hash,
                terminology_sha256=term_hash, original_terminology_sha256=original_hash,
                baseline_results=baseline["results"], baseline_reviews=baseline["reviews"],
                selected_results=selected, selected_reviews=selected_reviews,
                input_hashes=inputs)


def association_index(context, documents):
    """Separate selected mapping candidate metadata from committed research decisions."""
    ids = {d["document_id"]: d for d in documents}
    baseline = {(c["condition"], c["document_id"]): c for r in context["baseline_results"] for c in r["candidates"]}
    prior = {r["candidate_id"]: r for r in context["baseline_reviews"]}
    current = {r["candidate_id"]: r for r in context["selected_reviews"]}
    result = {did: {"candidate_links": [], "baseline_research_links": []} for did in ids}

    def verify_candidate(c):
        doc = ids.get(c["document_id"])
        require(doc is not None and c.get("text_sha256") == doc["text_sha256"]
                and c.get("url") == doc["url"] and c.get("title") == doc["title"]
                and c.get("source") == doc["source"] == "medlineplus"
                and c.get("clinical_equivalence_verified") is False
                and c.get("approved_for_patient_use") is False, "Mapping candidate source mismatch")

    for row in context["selected_results"]:
        for c in row["candidates"]:
            verify_candidate(c)
            review = current[c["candidate_id"]]
            old = baseline.get((c["condition"], c["document_id"]))
            old_review = prior[old["candidate_id"]]["decision"] if old else None
            result[c["document_id"]]["candidate_links"].append(dict(
                condition=c["condition"], candidate_id=c["candidate_id"], tier=c["tier"],
                mapping_mode=context["mode"], decision=review["decision"], baseline_decision_reference=old_review,
                source_level="document_candidate_not_chunk_evidence",
                approved_for_patient_use=False, clinical_equivalence_verified=False,
                eligible_for_condition_specific_research_retrieval=False))
    for c in baseline.values():
        verify_candidate(c)
        decision = prior[c["candidate_id"]]["decision"]
        if decision.startswith("accept_"):
            require((decision == "accept_specific_for_research" and c["tier"] == "specific_candidate")
                    or (decision == "accept_context_for_research" and c["tier"] == "context_candidate"),
                    "Baseline research decision scope mismatch")
            result[c["document_id"]]["baseline_research_links"].append(dict(
                condition=c["condition"], candidate_id=c["candidate_id"], tier=c["tier"],
                decision=decision, source_level="document_research_review_not_chunk_evidence",
                mapping_id=context["baseline_mapping_id"], approved_for_patient_use=False,
                clinical_equivalence_verified=False))
    for links in result.values():
        for key in links:
            links[key].sort(key=lambda x: (x["condition"], x["candidate_id"]))
    return result


def section_metadata(document, start, end):
    headings = heading_positions(document["text"], document["headings"])
    earlier = [h for a, _, h in headings if a <= start]
    inside = [h for a, b, h in headings if a < end and b > start]
    return dict(section_heading_at_start=earlier[-1] if earlier else None,
                explicit_headings_in_chunk=inside,
                section_detection="exact_standalone_source_heading_only")


def chunk_identity(document, start, end, config_hash, corpus_build_id, text_hash):
    return "chunk_" + fingerprint(dict(version="18.4.1", corpus_build_id=corpus_build_id,
        document_id=document["document_id"], document_text_sha256=document["text_sha256"],
        start=start, end=end, chunk_text_sha256=text_hash, config_sha256=config_hash))


def document_metadata(document, context, corpus_build_id, links):
    fields = ("document_id", "topic_id", "title", "url", "aliases", "source", "source_path",
              "source_file_sha256", "source_content_sha256", "snapshot_date", "source_attribution",
              "terms_url", "language", "audience", "extraction_method", "extraction_status",
              "authenticity_verified", "clinical_reviewed")
    require(document.get("eligible_for_research_index") is True
            and document.get("approved_for_patient_use") is False
            and document.get("clinical_reviewed") is False
            and document.get("source") == "medlineplus", "Unapproved source type or document")
    require(sha_text(document["text"]) == document["text_sha256"], "Document text hash mismatch")
    return dict(**{k: document[k] for k in fields},
                document_text_sha256=document["text_sha256"],
                document_explicit_headings=document["headings"],
                corpus_build_id=corpus_build_id,
                baseline_mapping_id=context["baseline_mapping_id"],
                coverage_audit_id=context["coverage_audit_id"],
                mapping_mode=context["mode"],
                mapping_terminology_sha256=context["terminology_sha256"],
                candidate_links=links["candidate_links"],
                baseline_research_links=links["baseline_research_links"],
                clinical_accuracy_measured=False, clinical_equivalence_verified=False,
                approved_for_patient_use=False, research_only=True)
