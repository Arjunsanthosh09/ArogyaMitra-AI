"""Phase 19.3.3 installed-artifact smoke test. Run in env1.

Checks all 49 x 5 canonical educational requests, follow-ups, source
projection and rejection paths. Does not open the reserved patient test
split, run inference, save chat messages, use MySQL or contact the network.
"""
from __future__ import annotations

from collections import Counter
import importlib
import json
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PACKAGE = "_phase1933_smoke_services"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PACKAGE] = pkg
service = importlib.import_module(PACKAGE + ".chatbot_answer_service")
from rag.offline_catalog import medline_url


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(engine):
    meta = engine.describe()
    section_counts = Counter()
    catalog_counts = Counter()
    intent_counts = {i: Counter() for i in service.INTENTS}
    total = 0
    false_flags = (
        "clinical_use_permitted", "approved_for_patient_use",
        "clinical_care_content_approved", "clinical_accuracy_measured",
        "diagnosis_performed", "clinical_triage_performed", "emergency_clearance",
        "medical_advice_generated", "model_invoked", "raw_query_saved",
    )

    def step(state, question, *, consent=True):
        out, updated = engine.process_turn(question, state,
                      conversation_id=state.conversation_id, confirmed_simulated_input=consent)
        check(all(out[k] is False for k in false_flags)
              and out["research_only"] is True and out["treatment_recommendations"] == [],
              "Unexpected clinical or storage flags")
        check(state.conversation_id not in json.dumps(out), "Context identifier leaked")
        return out, updated

    templates = {
        "overview": "What is {label}?",
        "symptoms": "Symptoms of {label}",
        "causes": "Causes of {label}",
        "prevention": "Prevention of {label}",
        "care": "General care for {label}",
    }
    for label in engine.labels:
        for intent in service.INTENTS:
            out, _ = step(engine.new_context(), templates[intent].format(label=label))
            check(out["retrieval_performed"] is True
                  and out["condition"] == label and len(out["sections"]) == 1,
                  f"Failed canonical educational routing: {label} / {intent} ({out['status']})")
            section = out["sections"][0]
            check(section["intent"] == intent, "Intent mismatch")
            check(section["status"] in {
                "curated_education", "reference_only", "insufficient_information"}, "Unexpected section status")
            has_text = section["status"] == "curated_education"
            check(out["answer_available"] is has_text, "Incorrect answer availability")
            check(bool(section["paragraphs"]) is has_text
                  and bool(section["education_sources"]) is has_text,
                  "Text without its own sources")
            check(not has_text or section["education_scope"] in ("specific", "broader_background"),
                  "Unlabeled education scope")
            if intent in ("symptoms", "causes"):
                check(not has_text, "Unsupported curated intent was filled with text")
            if section["status"] == "reference_only":
                check(bool(section["reference_groups"]), "Reference-only section missing links")
            if section["status"] == "insufficient_information":
                check(not section["reference_groups"], "Unexpected reference links")
            for group in section["reference_groups"]:
                check(all(medline_url(s["url"])
                          for s in group["sources"]), "Unexpected reference domain")
            section_counts[section["status"]] += 1
            catalog_counts[section["catalog_status"]] += 1
            intent_counts[intent][section["status"]] += 1
            total += 1
        print(f"[OK] {total:3d}/245 canonical requests verified", flush=True)

    expected = engine.catalog.describe()["packet_status_counts"]
    check(total == 245 and dict(catalog_counts) == expected, "Catalog matrix/status count mismatch")

    out, state = step(engine.new_context(), "What is anemia?")
    check(out["status"] == "educational_answer_ready", "Curated overview missing")
    out, state = step(state, "How is it treated?")
    check(out["status"] == "educational_answer_ready" and out["context_used"] is True
          and out["condition"] == "Anemia", "Context care follow-up failed")
    out, state = step(state, "What are its overview and symptoms?")
    check(out["status"] == "partial_educational_answer"
          and [s["intent"] for s in out["sections"]] == ["overview", "symptoms"],
          "Multi-intent projection failed")
    out, state = step(state, "What is pneumonia?")
    check(out["condition"] == "Pneumonia" and out["context_resolution"] == "topic_switched",
          "Topic switch failed")
    rejected_checks = 0
    for question, expected_status in (
            ("I cannot breathe", "safety_sensitive_phrase"),
            ("What are its symptoms?", "context_required"),
            ("Which medicine should I take for anemia?", "medication_or_remedy_request"),
            ("What is sinusitis?", "ambiguous_topic"),
            ("What is shingles?", "unknown_topic"),
            ("Hello", "greeting")):
        out, state = step(state, question)
        check(out["status"] == expected_status and not out["sections"]
              and not out["retrieval_performed"], "Blocked or social request reached catalog")
        rejected_checks += 1
    out, _ = step(state, "Anemia", consent=False)
    check(out["status"] == "simulated_confirmation_required" and not out["sections"]
          and not out["retrieval_performed"], "Consent guard failed")
    rejected_checks += 1
    return dict(project="ArogyaMitra AI", status="technical_smoke_passed", **meta,
                canonical_requests_verified=total, catalog_packet_status_counts=dict(catalog_counts),
                section_status_counts=dict(section_counts),
                sections_by_intent={i: dict(c) for i, c in intent_counts.items()},
                followup_and_topic_switch_checks=4, blocked_and_social_checks=rejected_checks,
                external_api_called=False, model_invoked=False,
                clinical_accuracy_measured=False, actual_patient_data_used=False,
                database_written=False, reserved_test_records_read=False,
                raw_chat_saved=False,
                limitation="Technical educational routing and source-schema verification only; not a clinical evaluation.")


def main():
    engine = service.create_chatbot_answer_service(ROOT)
    report = run(engine)
    target = ROOT / "reports/chatbot_answers/smoke_summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    print("Saved:", target)


if __name__ == "__main__":
    main()
