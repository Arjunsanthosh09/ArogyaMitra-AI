"""Phase 18.3: generate versioned medical-topic mappings for human research review."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))
from rag.corpus_loader import load_verified_corpus
from rag.condition_mapper import load_terminology, map_conditions
from rag.document_loader import require
from rag.inspect_medical_datasets import digest
from rag.prepare_medical_corpus import json_file, csv_file

COLUMNS = ["candidate_id", "corpus_build_id", "terminology_sha256", "condition",
           "document_id", "title", "url", "tier", "decision", "reviewer", "review_date", "rationale"]
DECISIONS = {"pending", "reject", "accept_specific_for_research", "accept_context_for_research"}


def review_rows(results, corpus_id, term_hash):
    return [dict(**{key: c[key] for key in
                   ("candidate_id", "condition", "document_id", "title", "url", "tier")},
                 corpus_build_id=corpus_id, terminology_sha256=term_hash,
                 decision="pending", reviewer="", review_date="", rationale="")
            for result in results for c in result["candidates"]]


def apply_reviews(rows, path=None):
    if path is None:
        return rows
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == COLUMNS, "Review CSV header changed")
        incoming = list(reader)
    expected = {r["candidate_id"]: r for r in rows}
    require(len(incoming) == len(expected) and
            len({r["candidate_id"] for r in incoming}) == len(incoming) and
            {r["candidate_id"] for r in incoming} == set(expected),
            "Review CSV is incomplete, duplicated or stale")
    accepted_specific = set()
    reviews = {}
    for row in incoming:
        original = expected[row["candidate_id"]]
        require(all(isinstance(row.get(k), str) for k in COLUMNS), "Review CSV malformed")
        # Compare immutable IDs and attributes; title and URL are also protected.
        for k in COLUMNS[:-4]:
            # The CSV writer prefixes formula-like values for spreadsheet safety.
            from rag.inspect_medical_datasets import safe_csv_cell
            require(row[k] == str(safe_csv_cell(original[k])), f"Review row modified: {k}")
        decision = row["decision"].strip()
        require(decision in DECISIONS, f"Unknown review decision: {decision}")
        if decision != "pending":
            require(row["reviewer"].strip() and len(row["rationale"].strip()) >= 12,
                    "Decision requires reviewer and meaningful rationale")
            try:
                parsed_date = date.fromisoformat(row["review_date"])
                require(parsed_date.isoformat() == row["review_date"], "Review date must be YYYY-MM-DD")
            except ValueError:
                raise ValueError("Review date must be YYYY-MM-DD") from None
        if decision == "accept_specific_for_research":
            require(original["tier"] == "specific_candidate", "Only specific candidates may receive specific research acceptance")
            require(original["condition"] not in accepted_specific, "Select at most one specific topic per condition")
            accepted_specific.add(original["condition"])
        elif decision == "accept_context_for_research":
            require(original["tier"] == "context_candidate", "Context acceptance requires a curated context candidate")
        reviews[row["candidate_id"]] = dict(original, decision=decision,
                   reviewer=row["reviewer"].strip(), review_date=row["review_date"].strip(),
                   rationale=row["rationale"].strip())
    return [reviews[row["candidate_id"]] for row in rows]


def build(root, *, review_path=None, expected=49):
    root = Path(root).resolve()
    corpus = load_verified_corpus(root, expected=expected)
    print(f"Verified corpus: {len(corpus['documents'])} MedlinePlus summaries; PDF indexing excluded.")
    terms_path = root / "datasets/custom/medical_terminology.json"
    term_hash = digest(terms_path)
    terms = load_terminology(terms_path, corpus["conditions"])
    corpus_id = corpus["manifest"]["build_id"]
    results = map_conditions(corpus["conditions"], corpus["documents"], terms,
                             corpus_build_id=corpus_id, terminology_sha256=term_hash)
    reviews = apply_reviews(review_rows(results, corpus_id, term_hash), review_path)
    reviewed = {r["candidate_id"]: r for r in reviews}
    maps = []
    for result in results:
        specific, context = [], []
        for candidate in result["candidates"]:
            review = reviewed[candidate["candidate_id"]]
            decision = review["decision"]
            if decision.startswith("accept_"):
                record = dict(**{k: candidate[k] for k in ("candidate_id", "document_id",
                              "title", "url", "source_attribution", "text_sha256", "tier")},
                              decision=decision, reviewer=review["reviewer"],
                              review_date=review["review_date"], rationale=review["rationale"])
                (specific if decision == "accept_specific_for_research" else context).append(record)
        maps.append(dict(condition=result["condition"], specific_research_topics=specific,
                         context_research_topics=context, approved_for_patient_use=False))
    mapping_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10]
    counts = dict(Counter(r["status"] for r in results))
    summary = dict(project="ArogyaMitra AI", phase="18.3", status="mapping_review_ready",
                   mapping_id=mapping_id, corpus_build_id=corpus_id,
                   corpus_manifest_sha256=corpus["manifest_sha256"],
                   terminology_version=terms["version"], terminology_sha256=term_hash,
                   condition_count=len(results), medlineplus_documents=len(corpus["documents"]),
                   model_class_names_verified=True, status_counts=counts,
                   conditions_with_any_candidate=sum(bool(r["candidates"]) for r in results),
                   conditions_with_specific_candidates=sum(r["specific_candidates"] > 0 for r in results),
                   conditions_with_context_candidates=sum(r["context_candidates"] > 0 for r in results),
                   candidates_total=len(reviews), decision_counts=dict(Counter(r["decision"] for r in reviews)),
                   research_specific_conditions=sum(bool(r["specific_research_topics"]) for r in maps),
                   research_context_conditions=sum(bool(r["context_research_topics"]) for r in maps),
                   clinically_approved_mappings=0, approved_for_patient_use=False,
                   clinical_accuracy_measured=False, guideline_pages_indexed=0,
                   limitations=["Candidate retrieval is not verified clinical equivalence.",
                                "Research acceptance is a self-declared review, not verified clinician approval.",
                                "Context topics are never promoted to condition-specific links.",
                                "Lexical hints cannot be accepted by this workflow; revise the curated rules after review.",
                                "No treatment, triage, patient advice, model training or MySQL write is performed."])
    base = root / "datasets/processed/medical_knowledge/mappings"
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".stage_", dir=runs))
    final = runs / mapping_id
    try:
        json_file(stage / "mapping_summary.json", summary)
        json_file(stage / "mapping_candidates.json", dict(mapping_id=mapping_id,
                  corpus_build_id=corpus_id, terminology_sha256=term_hash,
                  approved_for_patient_use=False, conditions=results))
        json_file(stage / "research_condition_mappings.json", dict(mapping_id=mapping_id,
                  corpus_build_id=corpus_id, corpus_manifest_sha256=corpus["manifest_sha256"],
                  terminology_sha256=term_hash, approved_for_patient_use=False,
                  clinical_accuracy_measured=False, conditions=maps))
        csv_file(stage / "condition_mapping_summary.csv", results,
                 ["condition", "scope", "status", "specific_candidates", "context_candidates", "lexical_candidates"])
        csv_file(stage / "mapping_review.csv", reviews, COLUMNS)
        manifest = dict(phase="18.3", mapping_id=mapping_id, status=summary["status"],
                        corpus_build_id=corpus_id, corpus_manifest_sha256=corpus["manifest_sha256"],
                        terminology_sha256=term_hash, approved_for_patient_use=False,
                        clinical_accuracy_measured=False,
                        files={p.name: dict(path=f"runs/{mapping_id}/{p.name}",
                              sha256=digest(p), size_bytes=p.stat().st_size) for p in sorted(stage.iterdir())})
        json_file(stage / "mapping_manifest.json", manifest)
        require(digest(corpus["pointer"]) == corpus["manifest_sha256"], "Corpus changed during mapping")
        require(digest(terms_path) == term_hash, "Terminology changed during mapping")
        stage.rename(final)
        tmp = base / ("." + mapping_id + ".tmp")
        json_file(tmp, manifest)
        os.replace(tmp, base / "mapping_manifest.json")
        report = root / "reports/disease_mapping"
        report.mkdir(parents=True, exist_ok=True)
        for name in manifest["files"]:
            tmp = report / ("." + mapping_id + "_" + name)
            shutil.copyfile(final / name, tmp)
            os.replace(tmp, report / name)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--reviews", type=Path, help="Optional completed copy of mapping_review.csv")
    args = parser.parse_args()
    try:
        result = build(args.root, review_path=args.reviews)
    except Exception as exc:
        print(f"[ERROR] Mapping failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("Resolve the issue before using any earlier mapping artifact.", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=True, indent=2))
    print("Reports:", args.root.resolve() / "reports/disease_mapping")
    return 0


if __name__ == "__main__":
    sys.exit(main())
