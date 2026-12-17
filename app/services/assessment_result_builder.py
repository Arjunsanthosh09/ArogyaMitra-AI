"""Phase 19.2: project verified, source-only information for an owned demo case.

No model calls, emergency clearance, generated advice, or database access.
The caller must load the server-owned case after authorization.
"""
from __future__ import annotations

import hashlib
import json

from rag.offline_catalog import INTENTS, SCOPES, compact_packet
from .care_recommendation import build_care_information

PHASE = "19.2"
READY = "research_assessment_ready"
SCOPE_LABELS = {
    "reviewed-specific": "Specific mapping accepted for research only",
    "reviewed-context": "Broader context accepted for research only",
    "specific-candidates": "Specific mapping candidate — pending review",
    "context-candidates": "Broader context candidate — pending review",
}


def fingerprint(result):
    """Local consistency checksum, not authentication or a clinical approval."""
    data = json.dumps(result, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def base(status):
    return dict(phase=PHASE, status=status, research_only=True,
                clinical_use_permitted=False, approved_for_patient_use=False,
                clinical_accuracy_measured=False, clinical_care_content_approved=False,
                generated_medical_advice=False, treatment_recommendations=[],
                condition_information=[], catalog_build_id=None,
                packet_count=0, source_available_packets=0,
                limitation="Fictional research case only. Model scores are not clinical disease probabilities. "
                           "Unreviewed references are not a diagnosis, remedy, or urgency assessment.")


def project_packet(packet, name, intent, identity):
    # Reuse Phase 19.1's exact scope/URL/citation constraints. Never display previews.
    checked = compact_packet(packet, name, intent, identity)
    groups = []
    for scope in SCOPES:
        sources = []
        for src in checked["source_groups"][scope]["sources"]:
            sources.append(dict(title=src["title"], url=src["url"],
                                attribution=src["source_attribution"],
                                snapshot_date=src["snapshot_date"],
                                headings=list(dict.fromkeys(s["heading"] for s in
                                                           src["matching_source_sections"])),
                                section_status=src["section_status"]))
        if sources:
            groups.append(dict(scope=scope, label=SCOPE_LABELS[scope], sources=sources))
    return dict(intent=intent, status=checked["status"], groups=groups)


def build_result(record, catalog, *, runtime_digest, catalog_build_id, labels,
                 confirmed_simulated_input=False):
    """Construct only a transient view; do not attach it to persisted state."""
    if confirmed_simulated_input is not True:
        return base("simulated_confirmation_required")
    if not isinstance(record, dict) or record.get("stage") != "result":
        return base("no_accepted_research_result")
    state = record.get("state")
    if not isinstance(state, dict) or state.get("stage") != "result":
        return base("no_accepted_research_result")
    result = state.get("result")
    if not isinstance(result, dict) or result.get("status") != READY or result.get("warning_labels") != []:
        return base("no_accepted_research_result")
    gate = state.get("unified_gate")
    if not isinstance(gate, dict):
        return base("legacy_result_not_linked")
    if (gate.get("phase") != PHASE or gate.get("runtime_manifest_sha256") != runtime_digest
            or gate.get("catalog_build_id") != catalog_build_id
            or gate.get("warning_status") != "no_configured_warning_reported"
            or gate.get("model_invoked") is not True
            or gate.get("research_only") is not True
            or gate.get("clinical_use_permitted") is not False
            or gate.get("result_sha256") != fingerprint(result)):
        return base("result_provenance_mismatch")
    description = catalog.describe()
    if (description.get("catalog_build_id") != catalog_build_id
            or description.get("conditions") != list(labels)
            or description.get("intents") != list(INTENTS)
            or description.get("clinical_use_permitted") is not False
            or description.get("approved_for_patient_use") is not False
            or description.get("research_only") is not True):
        return base("catalog_scope_mismatch")
    # The Phase 18.8 adapter checks exact names, sorted bounded scores and accepted state.
    information = build_care_information(record, catalog, confirmed_simulated_input=True, intents=INTENTS)
    if information["status"] != "research_information_packet_ready":
        return base(information["status"])
    projected = []
    for candidate in information["condition_information"]:
        name = candidate["research_condition_candidate"]
        packets = candidate["information"]
        if len(packets) != len(INTENTS):
            raise ValueError("Unexpected packet count")
        refs = [project_packet(p, name, intent, description["identity"])
                for p, intent in zip(packets, INTENTS)]
        projected.append(dict(condition=name, model_score=candidate["research_model_score"],
                              score_is_clinical_probability=False, information=refs))
    # Check the active catalog again after all packet reads; never return partial data.
    if catalog.describe() != description:
        return base("catalog_scope_mismatch")
    out = base("research_source_navigation_ready")
    out.update(condition_information=projected, catalog_build_id=catalog_build_id,
               packet_count=sum(len(c["information"]) for c in projected),
               source_available_packets=sum(bool(p["groups"]) for c in projected
                                            for p in c["information"]))
    return out
