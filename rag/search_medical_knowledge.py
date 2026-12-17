"""Phase 18.6 local CLI. Use artificial or public academic queries only."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from rag.document_loader import require
from rag.medical_retrieval_service import MedicalRetrievalService
from rag.retrieval_policy import MODES


def smoke_test(service):
    """Run public fixed/derived research labels; no medical relevance judgment."""
    description = service.describe()
    coverage = service.condition_coverage()
    cases = [("general", None, "Anemia")]
    for mode in MODES[1:]:
        key = mode.replace("-", "_")
        # Exercise a populated scope if available and an empty scope if available.
        for populated in (True, False):
            row = next((r for r in coverage if bool(r[key]) == populated), None)
            if row:
                cases.append((mode, row["condition"], row["condition"]))
    checks = []
    for mode, condition, query in cases:
        result = service.search(query, research_only=True, mode=mode, condition=condition)
        expected_scope = (description["indexed_chunks"] if mode == "general" else
                          next(r[mode.replace("-", "_")] for r in coverage if r["condition"] == condition))
        rows = result["results"]
        require(result["scoped_chunks"] == expected_scope and len(rows) == result["returned_count"]
                and len(rows) <= result["top_k"] and result["research_only"] is True
                and result["approved_for_patient_use"] is False, "Retrieval result contract failed")
        require(all(r["approved_for_patient_use"] is False
                    and r["citation"]["source"] == "medlineplus"
                    and r["score"] >= result["min_cosine_similarity"] for r in rows),
                "Unexpected source, approval or score")
        require(len({r["citation"]["text_sha256"] for r in rows}) == len(rows)
                and all(a["score"] >= b["score"] for a, b in zip(rows, rows[1:])),
                "Deduplication or rank order failed")
        if mode != "general":
            require(all(r["matching_mapping_links"] and
                        all(link["condition"] == condition for link in r["matching_mapping_links"])
                        for r in rows), "Scope leaked")
        if not expected_scope:
            require(not rows and result["status"] == "insufficient_information", "Empty scope failed open")
        checks.append(dict(mode=mode, condition=condition, scoped_chunks=expected_scope,
                           status=result["status"], reason=result["reason"], returned=result["returned_count"],
                           best_returned_cosine=rows[0]["score"] if rows else None,
                           passed=True))
    return dict(project="ArogyaMitra AI", phase="18.6", status="research_retrieval_smoke_passed",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                index_build_id=description["index_build_id"],
                index_manifest_sha256=description["index_manifest_sha256"],
                retrieval_policy_sha256=description["retrieval_policy_sha256"],
                backend=description["index_backend"], indexed_chunks=description["indexed_chunks"],
                condition_count=len(coverage), mode_coverage=description["mode_coverage"],
                executed_cases=len(checks), passed_cases=len(checks), checks=checks,
                clinical_accuracy_measured=False, relevance_benchmark_performed=False,
                approved_for_patient_use=False, research_only=True,
                limitation="Behavioral smoke checks on public academic labels. No clinical or semantic relevance benchmark.")


def write_report(root, result):
    dest = root / "reports/medical_retrieval/retrieval_runtime_summary.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=dest.parent, delete=False) as f:
            tmp = Path(f.name)
            json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        os.replace(tmp, dest)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink()
    return dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=ROOT, type=Path)
    p.add_argument("--research-only", action="store_true",
                   help="Acknowledge academic-only use; no real patient queries")
    actions = p.add_mutually_exclusive_group(required=True)
    actions.add_argument("--query", help="Public or artificial academic query (no personal details)")
    actions.add_argument("--list-conditions", action="store_true")
    actions.add_argument("--smoke-test", action="store_true")
    actions.add_argument("--describe", action="store_true")
    p.add_argument("--mode", choices=MODES, default="general")
    p.add_argument("--condition")
    p.add_argument("--top-k", type=int)
    args = p.parse_args()
    if not args.research_only:
        p.error("--research-only is required")
    if args.query is None and (args.condition is not None or args.top_k is not None or args.mode != "general"):
        p.error("Search options require --query")
    try:
        service = MedicalRetrievalService(args.root)
        if args.list_conditions:
            result = service.condition_coverage()
        elif args.describe:
            result = service.describe()
        elif args.smoke_test:
            result = smoke_test(service)
            path = write_report(args.root.resolve(), result)
            print(f"Report saved: {path}")
        else:
            result = service.search(args.query, research_only=True, mode=args.mode,
                                    condition=args.condition, top_k=args.top_k)
        # ASCII escaping preserves Unicode in JSON and works on Windows consoles.
        print(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        print(f"[ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
