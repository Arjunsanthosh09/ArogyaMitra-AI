"""Phase 18.3.2 — conservative, read-only audit of the current medical mapping.
Outputs separate, versioned research proposals. Does not change the live mapping,
train models, download source content, approve reviews, or offer medical advice.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.build_disease_mapping import COLUMNS, apply_reviews, review_rows
from rag.condition_mapper import DOMAINS, RELATIONS, lexical_score, load_terminology, map_conditions, normalize
from rag.corpus_loader import load_verified_corpus
from rag.document_loader import read_json, require, verify_sha
from rag.inspect_medical_datasets import digest
from rag.prepare_medical_corpus import csv_file, json_file

BASELINE_FILES = {"mapping_summary.json", "mapping_candidates.json",
                  "research_condition_mappings.json", "condition_mapping_summary.csv", "mapping_review.csv"}
BUILD_ID = re.compile(r"\d{8}T\d{6}Z_[a-f0-9]{10}")
PHASE = "18.3.2"


def safe_reference(url):
    parsed = urlparse(url)
    require(parsed.scheme == "https" and parsed.netloc in DOMAINS and parsed.path.startswith("/")
            and not parsed.query and not parsed.fragment, "Reference is outside approved source domains")
    return (parsed.netloc.removeprefix("www."), parsed.path.rstrip("/"))


def local_url_key(url):
    # Noncanonical local URLs must never be equated with a curated reference.
    parsed = urlparse(url)
    if (parsed.scheme != "https" or parsed.netloc not in DOMAINS
            or parsed.query or parsed.fragment):
        return None
    return (parsed.netloc.removeprefix("www."), parsed.path.rstrip("/"))


def load_extensions(path, names):
    data = read_json(path)
    require(data.get("schema_version") == 1 and data.get("version") == PHASE, "Invalid coverage extensions")
    entries = data.get("conditions")
    require(isinstance(entries, dict) and entries and set(entries) <= set(names), "Unknown extension condition")
    for name, rule in entries.items():
        require(set(rule) == {"proposed_terms", "search_terms", "references"}, "Invalid extension fields")
        require(isinstance(rule["proposed_terms"], list) and isinstance(rule["search_terms"], list)
                and isinstance(rule["references"], list) and rule["references"], "Invalid extension lists")
        seen = set()
        for term in rule["proposed_terms"]:
            require(set(term) == {"term", "relationship", "reference_url", "note"}
                    and term["relationship"] in RELATIONS and normalize(term["term"])
                    and normalize(term["term"]) not in seen and term["note"].strip(),
                    "Invalid extension term")
            seen.add(normalize(term["term"]))
            host, path_part = safe_reference(term["reference_url"])
            require(host == "medlineplus.gov" and "/" not in path_part.lstrip("/")
                    and path_part.endswith(".html"), "New mapping terms must reference a MedlinePlus health topic")
            if "/" in name or name.casefold().startswith("possible "):
                require(term["relationship"] != "specific_terminology_candidate", "Compound label cannot be promoted")
        require(all(isinstance(t, str) and t.strip() for t in rule["search_terms"]), "Invalid search phrase")
        for ref in rule["references"]:
            require(set(ref) == {"url", "type", "scope"} and ref["type"] in
                    {"health_topic", "medical_encyclopedia", "terminology_reference"} and ref["scope"].strip(),
                    "Invalid reference metadata")
            safe_reference(ref["url"])
    return data


def load_baseline(root, corpus, terms, term_hash):
    base = root / "datasets/processed/medical_knowledge/mappings"
    pointer = base / "mapping_manifest.json"
    require(pointer.is_file(), "Run Phase 18.3 first")
    pointer_hash = digest(pointer)
    manifest = read_json(pointer)
    mapping_id = manifest.get("mapping_id", "")
    require(isinstance(mapping_id, str) and BUILD_ID.fullmatch(mapping_id), "Invalid mapping ID")
    run = base / "runs" / mapping_id
    require(not run.is_symlink() and run.resolve().is_relative_to(base.resolve()), "Unsafe mapping run path")
    require(read_json(run / "mapping_manifest.json") == manifest, "Baseline manifests disagree")
    require(manifest.get("phase") == "18.3" and manifest.get("status") == "mapping_review_ready"
            and manifest.get("approved_for_patient_use") is False
            and manifest.get("clinical_accuracy_measured") is False, "Invalid baseline status")
    require(manifest.get("corpus_build_id") == corpus["manifest"]["build_id"]
            and manifest.get("corpus_manifest_sha256") == corpus["manifest_sha256"]
            and manifest.get("terminology_sha256") == term_hash,
            "Baseline is stale. Rebuild Phase 18.3 using the current corpus and terminology.")
    require(set(manifest["files"]) == BASELINE_FILES, "Unexpected baseline files")
    for name, meta in manifest["files"].items():
        path = run / name
        require(meta["path"] == f"runs/{mapping_id}/{name}" and path.is_file()
                and not path.is_symlink() and path.resolve().is_relative_to(run.resolve()),
                f"Invalid baseline file: {name}")
        require(path.stat().st_size == meta["size_bytes"], f"Baseline size mismatch: {name}")
        verify_sha(path, meta["sha256"])
    results = map_conditions(corpus["conditions"], corpus["documents"], terms,
                             corpus_build_id=corpus["manifest"]["build_id"], terminology_sha256=term_hash)
    payload = read_json(run / "mapping_candidates.json")
    require(payload == dict(mapping_id=mapping_id, corpus_build_id=corpus["manifest"]["build_id"],
                            terminology_sha256=term_hash, approved_for_patient_use=False, conditions=results),
            "Baseline candidate replay mismatch")
    rows = review_rows(results, corpus["manifest"]["build_id"], term_hash)
    reviews = apply_reviews(rows, run / "mapping_review.csv")
    summary = read_json(run / "mapping_summary.json")
    metrics = coverage_metrics(results)
    require(summary.get("mapping_id") == mapping_id and summary.get("condition_count") == len(results)
            and summary.get("status_counts") == metrics["status_counts"]
            and summary.get("conditions_with_any_candidate") == metrics["any_candidate"]
            and summary.get("candidates_total") == len(rows)
            and summary.get("decision_counts") == dict(Counter(r["decision"] for r in reviews))
            and summary.get("clinically_approved_mappings") == 0
            and summary.get("approved_for_patient_use") is False, "Baseline summary inconsistent")
    approved = read_json(run / "research_condition_mappings.json")
    require(approved.get("mapping_id") == mapping_id and approved.get("approved_for_patient_use") is False
            and approved.get("clinical_accuracy_measured") is False
            and {m["condition"] for m in approved["conditions"]} == set(corpus["conditions"]),
            "Baseline research mapping is inconsistent")
    accepted = {(r["condition"], r["candidate_id"], r["decision"])
                for r in reviews if r["decision"].startswith("accept_")}
    saved = set()
    for row in approved["conditions"]:
        require(row.get("approved_for_patient_use") is False, "Unexpected patient approval")
        for key, expected_decision in (("specific_research_topics", "accept_specific_for_research"),
                                       ("context_research_topics", "accept_context_for_research")):
            for record in row[key]:
                require(record["decision"] == expected_decision, "Baseline accepted scope mismatch")
                saved.add((row["condition"], record["candidate_id"], record["decision"]))
    require(saved == accepted and digest(pointer) == pointer_hash, "Baseline review data changed or mismatched")
    return dict(manifest=manifest, pointer=pointer, pointer_hash=pointer_hash, run=run,
                results=results, reviews=reviews)


def coverage_metrics(results):
    n = len(results)
    any_count = sum(bool(r["candidates"]) for r in results)
    specific = sum(r["specific_candidates"] > 0 for r in results)
    return dict(condition_count=n, status_counts=dict(Counter(r["status"] for r in results)),
                any_candidate=any_count, specific_candidates=specific,
                context_only=sum(r["status"] == "context_only_review" for r in results),
                lexical_only=sum(r["status"] == "lexical_suggestions_review" for r in results),
                unmatched=sum(r["status"] == "unmatched" for r in results),
                candidate_count=sum(len(r["candidates"]) for r in results),
                retrieval_coverage_percent=round(100 * any_count / n, 4) if n else 0,
                specific_candidate_percent=round(100 * specific / n, 4) if n else 0)


def propose_terms(terms, extensions, results, docs):
    """Append only URL-verified exact title/alias matches in the current corpus.
    Never replace existing terms, change disease scope, or use external pages as corpus data.
    """
    proposed = copy.deepcopy(terms)
    proposed["version"] = PHASE + "-proposed"
    proposed["description"] = "Research-only coverage proposal; review required; no patient-care approval."
    audit = []
    unresolved = {r["condition"] for r in results if not r["specific_candidates"]}
    for condition, rule in sorted(extensions["conditions"].items()):
        original = proposed["condition_rules"][condition]["terms"]
        existing = {normalize(r["term"]): r for r in original}
        for term in rule["proposed_terms"]:
            name = normalize(term["term"])
            matches = [d for d in docs if name in
                       {normalize(s) for s in [d["title"], *d["aliases"]]}]
            match_ids = [d["document_id"] for d in matches]
            added = False
            if condition not in unresolved:
                status = "specific_candidate_already_exists"
            elif name in existing:
                status = ("already_in_terminology" if existing[name]["relationship"] == term["relationship"]
                          else "conflicting_existing_rule_preserved")
            elif not matches:
                status = "no_matching_local_topic"
            elif len(matches) != 1 or local_url_key(matches[0]["url"]) != safe_reference(term["reference_url"]):
                status = "ambiguous_or_url_mismatch_review"
            else:
                original.append(copy.deepcopy(term))
                existing[name] = term
                status = "added_to_proposed_dictionary"
                added = True
            audit.append(dict(condition=condition, term=term["term"], relationship=term["relationship"],
                              reference_url=term["reference_url"], matched_document_ids=match_ids,
                              status=status, added=added))
    return proposed, audit


def compare_results(before, after):
    old = {r["condition"]: r for r in before}
    new = {r["condition"]: r for r in after}
    require(set(old) == set(new), "Condition set changed")
    rows = []
    for name in sorted(old, key=normalize):
        a, b = old[name], new[name]
        rows.append(dict(condition=name, before_status=a["status"], after_status=b["status"],
                         before_specific=a["specific_candidates"], after_specific=b["specific_candidates"],
                         before_context=a["context_candidates"], after_context=b["context_candidates"],
                         before_lexical=a["lexical_candidates"], after_lexical=b["lexical_candidates"],
                         before_total=len(a["candidates"]), after_total=len(b["candidates"]),
                         status_changed=a["status"] != b["status"],
                         newly_covered=not a["candidates"] and bool(b["candidates"]),
                         newly_specific=not a["specific_candidates"] and bool(b["specific_candidates"])))
    return rows


def semantic_candidate(candidate):
    return {k: v for k, v in candidate.items() if k != "candidate_id"}


def candidate_changes(old, new, baseline_reviews):
    """History only: old review decisions are NEVER copied to the new review worksheet."""
    a = {(c["condition"], c["document_id"]): c for r in old for c in r["candidates"]}
    b = {(c["condition"], c["document_id"]): c for r in new for c in r["candidates"]}
    reviews = {r["candidate_id"]: r for r in baseline_reviews}
    rows = []
    for key in sorted(a.keys() | b.keys()):
        old_c, new_c = a.get(key), b.get(key)
        prior = reviews[old_c["candidate_id"]]["decision"] if old_c else ""
        status = ("new_candidate" if not old_c else "removed_candidate" if not new_c else
                  "same_evidence_new_version" if semantic_candidate(old_c) == semantic_candidate(new_c)
                  else "changed_evidence_or_tier")
        rows.append(dict(condition=key[0], document_id=key[1],
                         title=(new_c or old_c)["title"], change=status,
                         baseline_candidate_id=old_c["candidate_id"] if old_c else "",
                         baseline_tier=old_c["tier"] if old_c else "",
                         baseline_decision_reference=prior,
                         proposed_candidate_id=new_c["candidate_id"] if new_c else "",
                         proposed_tier=new_c["tier"] if new_c else "",
                         proposed_decision="pending" if new_c else "not_applicable"))
    return rows


def phrase_found(text, phrase):
    return re.search(r"(?<!\w)" + re.escape(normalize(phrase)) + r"(?!\w)", normalize(text)) is not None


def investigate_gaps(after, docs, terms, extensions, limit=5):
    """Find search hints, never new mappings; mention counts and lexical scores are not clinical confidence."""
    hints, refs, gaps = [], [], []
    for r in after:
        if r["specific_candidates"]:
            continue
        name = r["condition"]
        rule = extensions["conditions"].get(name, {})
        # Use specific labels and curated specific terms; broader labels would pollute search hints.
        phrases = sorted(set([name, *rule.get("search_terms", []), *[
            t["term"] for t in terms["condition_rules"][name]["terms"]
            if t["relationship"] == "specific_terminology_candidate"]]), key=normalize)
        found = []
        mapped = {c["document_id"] for c in r["candidates"]}
        for doc in docs:
            names = [doc["title"], *doc["aliases"]]
            exact = [p for p in phrases if normalize(p) in {normalize(s) for s in names}]
            mentions = [p for p in phrases if len(normalize(p)) >= 5 and phrase_found(doc.get("text", ""), p)]
            score = max((lexical_score(p, title) for p in phrases for title in names), default=0)
            if exact or mentions or score >= .58:
                found.append(dict(condition=name, document_id=doc["document_id"], title=doc["title"],
                                  url=doc["url"], exact_name_hits=exact, summary_phrase_hits=mentions,
                                  lexical_score=round(score, 6), already_mapped=doc["document_id"] in mapped,
                                  disposition="search_hint_not_mapping"))
        found.sort(key=lambda h: (-bool(h["exact_name_hits"]), -bool(h["summary_phrase_hits"]),
                                   -h["lexical_score"], h["document_id"]))
        hints.extend(found[:limit])
        for ref in rule.get("references", []):
            matches = [d["document_id"] for d in docs if local_url_key(d["url"]) == safe_reference(ref["url"])]
            refs.append(dict(condition=name, **ref, in_local_corpus=bool(matches),
                             local_document_ids=matches, downloaded_by_this_phase=False,
                             approved_for_patient_use=False,
                             disposition="reference_only_review_required"))
        gaps.append(dict(condition=name, status=r["status"], search_phrases=phrases,
                         hint_count=len(found[:limit]), available_hint_count=len(found),
                         external_reference_count=len(rule.get("references", [])),
                         action="review_specific_source_coverage"))
    return gaps, hints, refs


def build(root, *, expected=49, extension_path=None):
    root = Path(root).resolve()
    corpus = load_verified_corpus(root, expected=expected)
    term_path = root / "datasets/custom/medical_terminology.json"
    ext_path = Path(extension_path) if extension_path else root / "datasets/custom/coverage_extensions.json"
    term_hash, ext_hash = digest(term_path), digest(ext_path)
    terms = load_terminology(term_path, corpus["conditions"])
    extensions = load_extensions(ext_path, corpus["conditions"])
    baseline = load_baseline(root, corpus, terms, term_hash)
    print(f"Verified baseline {baseline['manifest']['mapping_id']}; {len(corpus['documents'])} local documents")
    proposed, term_audit = propose_terms(terms, extensions, baseline["results"], corpus["documents"])

    base = root / "datasets/processed/medical_knowledge/mapping_coverage"
    runs = base / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    audit_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:10]
    stage = Path(tempfile.mkdtemp(prefix=".stage_", dir=runs))
    final = runs / audit_id
    try:
        proposed_path = stage / "proposed_medical_terminology.json"
        json_file(proposed_path, proposed)
        proposed_hash = digest(proposed_path)
        verified_terms = load_terminology(proposed_path, corpus["conditions"])
        updated = map_conditions(corpus["conditions"], corpus["documents"], verified_terms,
                                 corpus_build_id=corpus["manifest"]["build_id"],
                                 terminology_sha256=proposed_hash)
        changes = compare_results(baseline["results"], updated)
        candidates = candidate_changes(baseline["results"], updated, baseline["reviews"])
        gaps, hints, refs = investigate_gaps(updated, corpus["documents"], verified_terms, extensions)
        # Include verified references for newly covered conditions too.
        by_condition = {r["condition"] for r in refs}
        for name, rule in extensions["conditions"].items():
            if name not in by_condition:
                for ref in rule["references"]:
                    present = [d["document_id"] for d in corpus["documents"]
                               if local_url_key(d["url"]) == safe_reference(ref["url"])]
                    refs.append(dict(condition=name, **ref, in_local_corpus=bool(present),
                        local_document_ids=present, downloaded_by_this_phase=False,
                        approved_for_patient_use=False, disposition="reference_only_review_required"))
        proposed_reviews = review_rows(updated, corpus["manifest"]["build_id"], proposed_hash)
        before, after = coverage_metrics(baseline["results"]), coverage_metrics(updated)
        summary = dict(project="ArogyaMitra AI", phase=PHASE, status="coverage_proposal_ready",
            audit_id=audit_id, corpus_build_id=corpus["manifest"]["build_id"],
            corpus_manifest_sha256=corpus["manifest_sha256"],
            baseline_mapping_id=baseline["manifest"]["mapping_id"],
            baseline_manifest_sha256=baseline["pointer_hash"],
            original_terminology_sha256=term_hash, proposed_terminology_sha256=proposed_hash,
            extension_sha256=ext_hash, medlineplus_documents=len(corpus["documents"]),
            before=before, after=after,
            newly_covered_conditions=[r["condition"] for r in changes if r["newly_covered"]],
            newly_specific_conditions=[r["condition"] for r in changes if r["newly_specific"]],
            remaining_unmatched_conditions=[r["condition"] for r in updated if r["status"] == "unmatched"],
            conditions_without_specific_candidate=[r["condition"] for r in updated if not r["specific_candidates"]],
            terminology_additions=sum(row["added"] for row in term_audit),
            search_hints=len(hints), reference_pointers=len(refs),
            baseline_review_counts=dict(Counter(r["decision"] for r in baseline["reviews"])),
            proposed_review_counts=dict(Counter(r["decision"] for r in proposed_reviews)),
            baseline_modified=False, reviews_carried_forward=0, clinical_accuracy_measured=False,
            clinically_approved_mappings=0, approved_for_patient_use=False, external_pages_downloaded=0,
            guideline_pages_indexed=0,
            limitations=["Coverage counts retrieval candidates, not diagnostic accuracy.",
                         "Broad context and text mentions are not condition equivalence or care guidance.",
                         "External reference links are not indexed or licensed for reuse by this audit.",
                         "All proposed candidate IDs belong to the new terminology hash. Review again before any research acceptance.",
                         "No active terminology, mapping pointer, review decisions, corpus, models or database altered."])
        csv_file(stage / "coverage_comparison.csv", changes, list(changes[0]))
        csv_file(stage / "terminology_audit.csv", term_audit,
                 ["condition", "term", "relationship", "reference_url", "matched_document_ids", "status", "added"])
        csv_file(stage / "candidate_review_changes.csv", candidates,
                 ["condition", "document_id", "title", "change", "baseline_candidate_id", "baseline_tier",
                  "baseline_decision_reference", "proposed_candidate_id", "proposed_tier", "proposed_decision"])
        csv_file(stage / "source_gap_report.csv", gaps,
                 ["condition", "status", "search_phrases", "hint_count", "available_hint_count",
                  "external_reference_count", "action"])
        csv_file(stage / "search_hints.csv", hints,
                 ["condition", "document_id", "title", "url", "exact_name_hits", "summary_phrase_hits",
                  "lexical_score", "already_mapped", "disposition"])
        csv_file(stage / "external_reference_queue.csv", refs,
                 ["condition", "url", "type", "scope", "in_local_corpus", "local_document_ids",
                  "downloaded_by_this_phase", "approved_for_patient_use", "disposition"])
        csv_file(stage / "proposed_mapping_review.csv", proposed_reviews, COLUMNS)
        json_file(stage / "proposed_mapping_candidates.json",
                  dict(audit_id=audit_id, corpus_build_id=corpus["manifest"]["build_id"],
                       terminology_sha256=proposed_hash, approved_for_patient_use=False, conditions=updated))
        json_file(stage / "coverage_summary.json", summary)
        manifest = dict(phase=PHASE, audit_id=audit_id, status=summary["status"],
                        baseline_mapping_id=summary["baseline_mapping_id"],
                        baseline_manifest_sha256=baseline["pointer_hash"],
                        corpus_manifest_sha256=corpus["manifest_sha256"],
                        proposed_terminology_sha256=proposed_hash, approved_for_patient_use=False,
                        files={p.name: dict(path=f"runs/{audit_id}/{p.name}", sha256=digest(p),
                                           size_bytes=p.stat().st_size) for p in sorted(stage.iterdir())})
        json_file(stage / "coverage_manifest.json", manifest)
        for path, hash_value in ((baseline["pointer"], baseline["pointer_hash"]),
                                 (corpus["pointer"], corpus["manifest_sha256"]),
                                 (term_path, term_hash), (ext_path, ext_hash)):
            require(digest(path) == hash_value, f"Input changed during audit: {path.name}")
        for name, meta in baseline["manifest"]["files"].items():
            verify_sha(baseline["run"] / name, meta["sha256"])
        stage.rename(final)
        report = root / "reports/disease_mapping_coverage"
        report.mkdir(parents=True, exist_ok=True)
        for name in (*manifest["files"].keys(), "coverage_manifest.json"):
            temp_report = report / ("." + audit_id + "_" + name)
            shutil.copyfile(final / name, temp_report)
            os.replace(temp_report, report / name)
        temp_pointer = base / ("." + audit_id + ".tmp")
        json_file(temp_pointer, manifest)
        os.replace(temp_pointer, base / "coverage_manifest.json")
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        summary = build(args.root)
    except Exception as exc:
        print(f"[ERROR] Coverage audit stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=True, indent=2))
    print("Reports:", args.root.resolve() / "reports/disease_mapping_coverage")
    return 0


if __name__ == "__main__":
    sys.exit(main())
