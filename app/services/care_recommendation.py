"""Bridge the server-owned Phase 17 research result to Phase 18.8 information.

Historical filename retained from the project structure. This does NOT
recommend care. The caller must authenticate, authorize ownership, confirm
simulated use and load a trusted server-side Phase 17 state, never raw POST JSON.
No routes, model changes, persistence, or external calls are added here.
"""
from __future__ import annotations

import math

INTENTS = ("overview", "symptoms", "causes", "prevention", "care")


def _base(status):
    return dict(project="ArogyaMitra AI", phase="18.8", status=status,
                research_only=True, approved_for_patient_use=False,
                clinical_use_permitted=False, clinical_accuracy_measured=False,
                clinical_care_content_approved=False, treatment_recommendations=[],
                generated_medical_advice=False, condition_information=[],
                limitation="Simulated research only. Model scores and retrieved source links are not a diagnosis or treatment recommendation.")


def build_care_information(record, engine, *, confirmed_simulated_input=False,
                           intents=("overview", "care")):
    if confirmed_simulated_input is not True:
        raise ValueError("Explicit simulated research confirmation required")
    if not isinstance(intents, (list, tuple)) or not intents or len(intents) > len(INTENTS) or any(
            not isinstance(i, str) or i not in INTENTS for i in intents) or len(set(intents)) != len(intents):
        raise ValueError("Invalid research information intents")
    state = record.get("state") if isinstance(record, dict) else None
    if not isinstance(state, dict) or state.get("stage") != "result" or record.get("stage", "result") != "result":
        return _base("blocked_no_accepted_research_result")
    result = state.get("result")
    if (not isinstance(result, dict) or result.get("status") != "research_assessment_ready"
            or result.get("warning_labels") != []):
        return _base("blocked_no_accepted_research_result")
    prediction = result.get("prediction")
    candidates = prediction.get("candidates") if isinstance(prediction, dict) else None
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
        return _base("blocked_invalid_research_candidates")
    names, scores = [], []
    for c in candidates:
        if not isinstance(c, dict):
            return _base("blocked_invalid_research_candidates")
        name, score = c.get("condition"), c.get("score")
        if (not isinstance(name, str) or not name or len(name) > 180
                or type(score) not in (int, float) or not 0 <= score <= 1 or not math.isfinite(score)):
            return _base("blocked_invalid_research_candidates")
        names.append(name)
        scores.append(score)
    if len(set(names)) != len(names) or any(a < b for a, b in zip(scores, scores[1:])):
        return _base("blocked_invalid_research_candidates")
    info = engine.describe()
    if (info.get("research_only") is not True or info.get("approved_for_patient_use") is not False
            or any(c not in info["conditions"] for c in names)):
        return _base("blocked_invalid_research_scope")
    output = _base("research_information_packet_ready")
    for name, score in zip(names, scores):
        # Only constant intents and canonical labels, never raw patient text or model scores.
        packets = [engine.build_packet(name, intent=i, research_only=True, previews=False) for i in intents]
        if any(p.get("condition") != name or p.get("intent") != i
               or p.get("research_only") is not True or p.get("approved_for_patient_use") is not False
               or p.get("treatment_recommendations") != [] or p.get("generated_medical_advice") is not False
               for p, i in zip(packets, intents)):
            return _base("blocked_invalid_information_packet")
        output["condition_information"].append(dict(research_condition_candidate=name,
            research_model_score=score, score_is_clinical_probability=False, information=packets))
    # The terminal state gate preserves Phase 17's result policy; it is not a
    # new triage or emergency screening operation in this information engine.
    return output
