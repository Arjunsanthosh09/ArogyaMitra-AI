"""Verify Phase 19.3.2 against installed model labels and query taxonomy.

Optional --verify-catalog checks Phase 19.1 metadata. No real patient data,
source retrieval, model inference, database writes or network are used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import importlib
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = "_phase1932_smoke_services"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PACKAGE] = pkg
service = importlib.import_module(PACKAGE + ".chatbot_context_service")


class FixtureClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def run(verify_catalog=False):
    clock = FixtureClock()
    engine = service.create_chatbot_context_service(ROOT, clock=clock)
    verified = False
    if verify_catalog:
        from rag.offline_catalog import OfflineMedicalCatalog
        catalog = OfflineMedicalCatalog(ROOT, research_only=True)
        meta = catalog.describe()
        check(meta["conditions"] == list(engine.labels), "Catalog/runtime label order mismatch")
        check(meta["intents"] == list(service.INTENTS), "Catalog intent mismatch")
        check(meta["research_only"] is True and meta["approved_for_patient_use"] is False
              and meta["clinical_use_permitted"] is False, "Catalog scope mismatch")
        verified = True

    counts = Counter()
    total = 0

    def step(state, raw, expected_status, expected_requests=(), *, consent=True, resolution=None):
        nonlocal total
        out, updated = engine.process_turn(raw, state,
                         conversation_id=state.conversation_id,
                         confirmed_simulated_input=consent)
        check(out["status"] == expected_status,
              "Unexpected status: " + out["status"] + " vs " + expected_status)
        check(out["query_plan"]["requests"] ==
              [{"condition": n, "intent": i} for n, i in expected_requests], "Incorrect structured requests")
        if resolution is not None:
            check(out["context_resolution"] == resolution,"Incorrect context resolution")
        check(out["clinical_use_permitted"] is False and out["retrieval_performed"] is False
              and out["clinical_triage_performed"] is False and out["emergency_clearance"] is False
              and out["raw_query_saved"] is False and out["model_invoked"] is False,
              "Unsafe output flags")
        check(state.conversation_id not in json.dumps(out), "Server context identifier exposed")
        total += 1
        counts[out["context_resolution"]] += 1
        return updated

    # Exercise every actual canonical label with an independent context.
    for name in engine.labels:
        state = step(engine.new_context(), "What is " + name + "?", "educational_query_ready",
                     [(name, "overview")], resolution="explicit_topic")
        step(state, "What are its causes?", "educational_query_ready",
             [(name, "causes")], resolution="followup_resolved")
    canonical_checks = total

    a = step(engine.new_context(), "What is flu?", "educational_query_ready", [("Influenza", "overview")])
    a = step(a, "What are its symptoms?", "educational_query_ready", [("Influenza", "symptoms")],
             resolution="followup_resolved")
    a = step(a, "Thanks", "thanks", resolution="context_preserved")
    a = step(a, "What are its causes and prevention?", "educational_query_ready",
             [("Influenza", "causes"), ("Influenza", "prevention")])
    b = step(engine.new_context(), "What is pneumonia?", "educational_query_ready", [("Pneumonia", "overview")])
    b = step(b, "Symptoms?", "educational_query_ready", [("Pneumonia", "symptoms")])
    a = step(a, "and care", "educational_query_ready", [("Influenza", "care")])
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")], resolution="topic_switched")
    a = step(a, "What is sinusitis?", "ambiguous_topic", resolution="cleared_unresolved_topic")
    a = step(a, "Causes?", "context_required", resolution="no_active_context")
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")])
    a = step(a, "I cannot breathe", "safety_sensitive_phrase", resolution="cleared_safety_or_invalid")
    a = step(a, "What are its symptoms?", "context_required")
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")])
    a = step(a, "Which medicine should I take for it?", "medication_or_remedy_request")
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")])
    a = step(a, "Symptoms?", "simulated_confirmation_required", consent=False)
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")])
    a = step(a, "clear context", "context_reset")
    a = step(a, "Symptoms", "context_required")
    clock.now += engine.ttl_seconds
    b = step(b, "Causes?", "context_required", resolution="context_expired")
    # Direct topic plus maximum bounded number of consecutive follow-ups.
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")])
    for _ in range(engine.max_followups):
        a = step(a, "Causes?", "educational_query_ready", [("Anemia", "causes")])
    a = step(a, "Causes?", "context_required", resolution="followup_limit_reached")
    cross = engine.new_context()
    a = step(a, "Anemia", "educational_query_ready", [("Anemia", "overview")])
    out, updated = engine.process_turn("Symptoms?", a, conversation_id=cross.conversation_id,
                                      confirmed_simulated_input=True)
    check(out["status"] == "context_invalid" and not out["query_plan"]["requests"]
          and updated.active_condition is None, "Cross-conversation context was accepted")

    meta = engine.describe()
    summary = {"project": "ArogyaMitra AI", "status": "technical_smoke_passed", **meta,
               "canonical_topic_followup_checks": canonical_checks,
               "fixed_conversation_turn_checks": total-canonical_checks,
               "total_turn_checks_passed": total, "resolution_counts": dict(counts),
               "offline_catalog_metadata_verified": verified,
               "cross_conversation_context_blocked": True, "clinical_validation_performed": False,
               "diagnostic_accuracy_measured": False, "raw_queries_saved": False,
               "database_history_written": False, "retrieval_performed": False,
               "model_invoked": False, "network_required": False}
    output = ROOT / "reports/chatbot_context/smoke_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Saved:",output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-catalog", action="store_true",
                        help="Check installed offline catalog metadata")
    args = parser.parse_args()
    run(args.verify_catalog)
