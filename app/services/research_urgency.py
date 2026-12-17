"""Phase 19.2.1: offline, simulated-case urgency classification.

This is an EXERCISE POLICY, not a clinically reviewed triage protocol.
The thresholds are illustrative for testing branches; never use them to
determine real medical urgency, eligibility for home care, or referral.
No external calls, patient history access, model scoring, or new database.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy

POLICY_VERSION = "19.2.1-research-v1"
TERMINAL = {"result", "abstained", "blocked", "unavailable"}
FIELD_PREFIX = "urgency__"

# The same allowlists drive the template and the POST parser. No default
# answer is treated as negative. "Unknown" is an explicit valid choice.
FIELDS = (
    ("severity", "Reported severity in the fictional scenario", (
        ("mild", "Mild"), ("moderate", "Moderate"), ("severe", "Severe"),
        ("unknown", "Unknown / not specified"))),
    ("duration", "Duration described in the fictional scenario", (
        ("under_day", "Less than one day"), ("one_to_seven_days", "One to seven days"),
        ("over_seven_days", "More than seven days"), ("recurrent", "Repeated episodes"),
        ("unknown", "Unknown / not specified"))),
    ("progression", "How have the fictional symptoms changed?", (
        ("improving", "Improving"), ("unchanged", "Unchanged"),
        ("worsening", "Worsening"), ("unknown", "Unknown / not specified"))),
    ("risk", "Does the fictional case explicitly specify a relevant risk factor or vulnerability?", (
        ("yes", "Yes — e.g. specified chronic illness, immune vulnerability or pregnancy"),
        ("no", "No — explicitly absent from this fictional scenario"),
        ("unknown", "Unknown / not specified"))),
)
OPTIONS = {key: frozenset(value for value, _ in choices) for key, _, choices in FIELDS}

CATEGORIES = {
    "emergency": ("Emergency — warning reported",
        "A configured warning was reported. The prediction gate stays blocked.",
        "For a real emergency, use local emergency services; do not wait for a prediction."),
    "doctor_consultation": ("Doctor consultation — research category",
        "One or more defined escalation factors matched the illustrative policy.",
        "This is not a referral or a validated assessment of how soon care is needed."),
    "lower_urgency": ("Lower urgency — fictional rule exercise",
        "The fictional context matched the restricted demonstration pattern.",
        "This label does not establish safety, exclude emergencies, or authorize waiting or home treatment."),
    "insufficient_information": ("Insufficient information",
        "The workflow cannot assign a supported research category.",
        "Missing information cannot rule out urgent illness. Do not rely on this result for medical decisions."),
}
REASONS = {
    "WARNING_REPORTED": "A configured emergency warning was reported.",
    "CHECKLIST_NOT_VERIFIED": "An explicitly completed, negative warning checklist was not verified.",
    "MODEL_ABSTAINED": "The disease prediction workflow abstained; no lower-urgency label can be assigned.",
    "RESULT_UNAVAILABLE": "The research workflow did not return an accepted result.",
    "LEGACY_OR_INVALID": "No valid summary from the current research urgency policy is available.",
    "MISSING_SEVERITY": "Severity is missing, unknown or invalid.",
    "MISSING_DURATION": "Duration is missing, unknown or invalid.",
    "MISSING_PROGRESSION": "Progression is missing, unknown or invalid.",
    "MISSING_RISK": "Risk-factor context is missing, unknown or invalid.",
    "SEVERITY_ESCALATION": "Moderate or severe severity matched the demonstration rule.",
    "DURATION_ESCALATION": "An ongoing or recurrent duration matched the demonstration rule.",
    "PROGRESSION_ESCALATION": "Unchanged or worsening progression matched the demonstration rule.",
    "RISK_ESCALATION": "A vulnerability was explicitly reported in the fictional scenario.",
    "LOWER_DEMO_PATTERN": "All four fields matched the deliberately restricted fictional pattern: mild, less than one day, improving, no declared risk.",
}
ESCALATION = frozenset({"SEVERITY_ESCALATION", "DURATION_ESCALATION",
                        "PROGRESSION_ESCALATION", "RISK_ESCALATION"})
MISSING = frozenset({"MISSING_SEVERITY", "MISSING_DURATION",
                    "MISSING_PROGRESSION", "MISSING_RISK"})

LIMITATION = ("Fictional academic exercise only. Rules and time buckets are illustrative, "
              "not clinically validated. They cannot establish whether real symptoms are urgent "
              "or whether it is safe to wait. Disease names and model scores do not set this category.")


def urgency_fields():
    return FIELDS


def parse_context(form):
    """Read only named enumerations from a server-side form; duplicates are unknown."""
    read = getattr(form, "getlist", None)
    if not callable(read):
        return {key: "unknown" for key in OPTIONS}
    out = {}
    for key, allowed in OPTIONS.items():
        vals = read(FIELD_PREFIX + key)
        out[key] = (vals[0] if len(vals) == 1 and isinstance(vals[0], str)
                    and vals[0] in allowed else "unknown")
    return out


def normalize_context(context):
    """Never infer severity, time, progression or negatives from symptom text."""
    if not isinstance(context, dict):
        context = {}
    return {key: value if isinstance(value := context.get(key), str)
            and value in allowed else "unknown" for key, allowed in OPTIONS.items()}


def _view(category, reasons):
    name, description, caution = CATEGORIES[category]
    return dict(policy_version=POLICY_VERSION, category=category, label=name,
                description=description, caution=caution,
                reason_codes=list(reasons), reasons=[REASONS[r] for r in reasons],
                research_only=True, clinical_use_permitted=False,
                clinical_validation_performed=False, clinical_clearance=False,
                treatment_recommendations=[], limitation=LIMITATION)


def classify(context, *, warning_status, accepted_result, confirmed_simulated_input=False):
    """Separate deterministic demo rules; accepts no disease label or confidence.

    A positive warning always wins. Unknown context blocks low category.
    An accepted model result is an additional conservative prerequisite for
    lower urgency, never a contribution to its score/classification. The
    demo doctor category can be assigned when prediction abstains.
    """
    if confirmed_simulated_input is not True:
        raise ValueError("Explicit simulated confirmation required")
    if warning_status == "emergency_warning_reported":
        return _view("emergency", ["WARNING_REPORTED"])
    if warning_status != "no_configured_warning_reported":
        return _view("insufficient_information", ["CHECKLIST_NOT_VERIFIED"])
    ctx = normalize_context(context)
    missing = ["MISSING_" + key.upper() for key, value in ctx.items() if value == "unknown"]
    if missing:
        return _view("insufficient_information", missing)

    reasons = []
    if ctx["severity"] in ("moderate", "severe"):
        reasons.append("SEVERITY_ESCALATION")
    if ctx["duration"] != "under_day":
        reasons.append("DURATION_ESCALATION")
    if ctx["progression"] in ("unchanged", "worsening"):
        reasons.append("PROGRESSION_ESCALATION")
    if ctx["risk"] == "yes":
        reasons.append("RISK_ESCALATION")
    if reasons:
        return _view("doctor_consultation", reasons)

    if accepted_result is not True:
        return _view("insufficient_information", ["MODEL_ABSTAINED"])
    return _view("lower_urgency", ["LOWER_DEMO_PATTERN"])


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def _status(state):
    result = state.get("result") if isinstance(state, dict) else None
    return result.get("status") if isinstance(result, dict) else None


def _checked_no_warning(screen):
    return (isinstance(screen, dict)
            and screen.get("status") == "no_configured_warning_reported"
            and screen.get("research_prediction_allowed") is True
            and screen.get("checklist_complete") is True
            and screen.get("triggered_rules") == []
            and screen.get("research_only") is True
            and screen.get("clinical_use_permitted") is False)


def _locked_result(state):
    """Phase 19.2 gate and result hash; no model score used in classification."""
    if state.get("stage") != "result" or _status(state) != "research_assessment_ready":
        return False
    result = state["result"]
    gate = state.get("unified_gate")
    if not isinstance(gate, dict) or result.get("warning_labels") != []:
        return False
    try:
        return (gate.get("phase") == "19.2"
                and gate.get("warning_status") == "no_configured_warning_reported"
                and gate.get("research_only") is True
                and gate.get("clinical_use_permitted") is False
                and gate.get("model_invoked") is True
                and gate.get("result_sha256") == _digest(result))
    except (ValueError, TypeError):
        return False


def finalize_transition(previous, next_state, *, confirmed_simulated_input=False):
    """Attach a compact terminal summary, dropping the temporary context.

    Call inside the owner-checked route before the existing versioned save.
    Never write a clinical result, advice, raw text or full context to summary.
    Phase 19.2 result fingerprint remains untouched.
    """
    if confirmed_simulated_input is not True:
        raise ValueError("Explicit simulated confirmation required")
    out = deepcopy(next_state)
    if out.get("stage") not in TERMINAL:
        return out
    ctx = previous.get("urgency_context") if isinstance(previous, dict) else None
    prior_screen = previous.get("screening") if isinstance(previous, dict) else None
    warning = _status(out)
    accepted = _locked_result(out)

    if warning == "emergency_warning_reported" and out.get("stage") == "blocked":
        result = classify({}, warning_status=warning, accepted_result=False,
                          confirmed_simulated_input=True)
    elif (accepted or out.get("stage") == "abstained" and warning == "research_abstained"
          and _checked_no_warning(prior_screen)):
        result = classify(ctx, warning_status="no_configured_warning_reported",
                          accepted_result=accepted, confirmed_simulated_input=True)
    else:
        result = _view("insufficient_information", ["RESULT_UNAVAILABLE"])

    out.pop("urgency_context", None)
    summary = dict(policy_version=POLICY_VERSION, category=result["category"],
                   reason_codes=result["reason_codes"], research_only=True,
                   clinical_use_permitted=False, terminal_stage=out["stage"],
                   result_sha256=_digest(out.get("result")))
    summary["summary_sha256"] = _digest(summary)
    out["urgency_summary"] = summary
    return out


def _valid_reasons(category, codes):
    if (not isinstance(codes, list) or not codes or len(codes) > len(REASONS)
            or any(not isinstance(c, str) or c not in REASONS for c in codes)
            or len(codes) != len(set(codes))):
        return False
    if category == "emergency":
        return codes == ["WARNING_REPORTED"]
    if category == "doctor_consultation":
        return set(codes) <= ESCALATION
    if category == "lower_urgency":
        return codes == ["LOWER_DEMO_PATTERN"]
    if category == "insufficient_information":
        return (set(codes) <= MISSING or codes in (
            ["CHECKLIST_NOT_VERIFIED"], ["MODEL_ABSTAINED"],
            ["RESULT_UNAVAILABLE"], ["LEGACY_OR_INVALID"]))
    return False


def terminal_urgency(state, *, confirmed_simulated_input=False):
    """Read-only rendering of an already owner-authorized terminal record.

    Older missing summaries become insufficient; legacy warnings stay blocked.
    Hashes detect changes/corruption, not malicious replacement by a DB admin.
    """
    if confirmed_simulated_input is not True:
        raise ValueError("Explicit simulated confirmation required")
    if not isinstance(state, dict) or state.get("stage") not in TERMINAL:
        return None
    if state["stage"] == "blocked" and _status(state) == "emergency_warning_reported":
        return _view("emergency", ["WARNING_REPORTED"])

    fallback = _view("insufficient_information", ["LEGACY_OR_INVALID"])
    summary = state.get("urgency_summary")
    if not isinstance(summary, dict):
        return fallback
    try:
        signed = dict(summary)
        checksum = signed.pop("summary_sha256", None)
        category = summary.get("category")
        codes = summary.get("reason_codes")
        if (summary.get("policy_version") != POLICY_VERSION
                or summary.get("research_only") is not True
                or summary.get("clinical_use_permitted") is not False
                or summary.get("terminal_stage") != state["stage"]
                or summary.get("result_sha256") != _digest(state.get("result"))
                or checksum != _digest(signed)
                or not _valid_reasons(category, codes)
                or category == "emergency"
                or category == "lower_urgency" and not _locked_result(state)
                or category == "doctor_consultation" and not (
                    _locked_result(state) or state["stage"] == "abstained"
                    and _status(state) == "research_abstained")):
            return fallback
    except (TypeError, ValueError):
        return fallback
    return _view(category, codes)
