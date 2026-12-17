"""Offline Phase 18.8 technical audit and source review queue. No real patient input."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.document_loader import require
from rag.evidence_selector import INTENTS
from rag.medical_information_engine import MedicalInformationEngine
from rag.prepare_retrieval_benchmark import atomic_json
from rag.retrieval_evaluation_runtime import write_csv

REPORT_DIR = "reports/care_information"
REVIEW_FIELDS = ("condition", "intent", "mapping_scope", "candidate_id", "document_id",
                 "title", "url", "retrieval_score", "section_status", "explicit_headings",
                 "index_build_id", "index_manifest_sha256", "decision", "reviewer_id", "notes")


def validate_packet(packet):
    require(packet["research_only"] is True and packet["approved_for_patient_use"] is False
            and packet["clinical_care_content_approved"] is False
            and packet["generated_medical_advice"] is False and packet["treatment_recommendations"] == [],
            "Unexpected patient-care output")
    for scope, group in packet["source_groups"].items():
        for source in group["sources"]:
            require(source["mapping_scope"] == scope and source["approved_for_patient_use"] is False,
                    "Source scope mismatch")
            for section in source["matching_source_sections"]:
                if packet["intent"] in ("care", "prevention") or scope.endswith("context") or scope.startswith("context"):
                    require(section["preview"] is None, "Restricted section preview")
    return packet


def review_rows(packets):
    rows = []
    for p in packets:
        for scope, group in p["source_groups"].items():
            for source in group["sources"]:
                for link in source["mapping_links"]:
                    rows.append(dict(condition=p["condition"], intent=p["intent"], mapping_scope=scope,
                        candidate_id=link["candidate_id"], document_id=source["document_id"],
                        title=source["title"], url=source["url"], retrieval_score=source["best_cosine_similarity"],
                        section_status=source["section_status"], explicit_headings=[
                            s["heading"] for s in source["matching_source_sections"]],
                        index_build_id=p["identity"]["index_build_id"],
                        index_manifest_sha256=p["identity"]["index_manifest_sha256"],
                        decision="pending", reviewer_id="", notes=""))
    return rows


def smoke_and_audit(engine, root):
    """Inventory all 49 conditions, plus fixed research-only smoke examples.

    Does not auto-approve any mappings or transform review notes into clinical advice.
    """
    info = engine.describe()
    coverage = engine.condition_coverage()
    rows, totals = [], Counter()
    for c in coverage:
        if c["reviewed_specific"]:
            category = "accepted_specific_research_mapping_available"
        elif c["specific_candidates"]:
            category = "pending_specific_mapping_available"
        elif c["reviewed_context"] or c["context_candidates"]:
            category = "broader_context_mapping_only"
        else:
            category = "no_condition_mapping"
        totals[category] += 1
        rows.append(dict(c, category=category, approved_for_patient_use=False))
    selected = []
    for cat in sorted(totals):
        choices = [c["condition"] for c in rows if c["category"] == cat]
        preferred = {"pending_specific_mapping_available": "Anemia",
                     "broader_context_mapping_only": "Acute COPD exacerbation / infection",
                     "no_condition_mapping": "Influenza",
                     "accepted_specific_research_mapping_available": "Anemia"}.get(cat)
        selected.append(preferred if preferred in choices else choices[0])
    packets = []
    # For all conditions, search "overview" once across the four strictly separate scopes.
    # Then sample all remaining intents for one example per available category.
    requests = [(c["condition"], "overview") for c in rows]
    requests += [(c, i) for c in selected for i in INTENTS if i != "overview"]
    for n, (condition, intent) in enumerate(requests, 1):
        p = validate_packet(engine.build_packet(condition, intent=intent, research_only=True))
        packets.append(p)
        if n % 10 == 0 or n == len(requests):
            print(f"Information checks: {n}/{len(requests)}", flush=True)
    overviews = {p["condition"]: p for p in packets if p["intent"] == "overview"}
    for row in rows:
        p = overviews[row["condition"]]
        row["overview_retrieval_status"] = p["status"]
        row["overview_source_count"] = sum(len(g["sources"]) for g in p["source_groups"].values())
    source_rows = review_rows(packets)
    examples = [p for p in packets if p["condition"] in selected]
    summary = dict(project="ArogyaMitra AI", phase="18.8", status="research_information_engine_ready",
                   identity={k: info[k] for k in ("index_build_id", "index_manifest_sha256",
                       "chunk_manifest_sha256", "corpus_build_id", "retrieval_policy_sha256",
                       "care_information_policy_sha256")},
                   condition_count=len(rows), mapping_coverage_counts=dict(totals),
                   information_requests=len(packets), sample_conditions=selected,
                   technical_packet_checks_passed=len(packets),
                   packet_status_counts=dict(Counter(p["status"] for p in packets)),
                   review_queue_rows=len(source_rows), manual_review_completed=False,
                   retrieval_threshold=info["retrieval_threshold"], experimental_threshold_applied=False,
                   runtime_policy_modified=False, research_only=True, approved_for_patient_use=False,
                   clinical_care_content_approved=False, clinical_accuracy_measured=False,
                   guideline_pages_indexed=0, treatment_recommendations_generated=0,
                   limitation="Technical source, scope and packet checks only. No human medical relevance review or clinical validation.")
    engine.describe()  # Refuse stale inputs before publication.
    out = Path(root) / REPORT_DIR
    write_csv(out / "condition_information_coverage.csv", rows, list(rows[0]))
    write_csv(out / "source_review_queue.csv", source_rows, REVIEW_FIELDS)
    atomic_json(out / "research_examples.json", examples)
    atomic_json(out / "care_information_summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--research-only", action="store_true")
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--smoke-test", action="store_true")
    actions.add_argument("--condition")
    p.add_argument("--intent", choices=INTENTS, default="overview")
    p.add_argument("--research-previews", action="store_true",
                   help="Include eligible exact educational sections for local researcher inspection only")
    args = p.parse_args()
    if not args.research_only:
        p.error("--research-only is required")
    if args.smoke_test and args.research_previews:
        p.error("Previews are available only for an explicit condition query")
    try:
        engine = MedicalInformationEngine(args.root)
        result = (smoke_and_audit(engine, args.root) if args.smoke_test else
                  validate_packet(engine.build_packet(args.condition, intent=args.intent,
                    research_only=True, previews=args.research_previews)))
        print(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False))
        if args.smoke_test:
            print("Reports:", args.root.resolve() / REPORT_DIR)
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
