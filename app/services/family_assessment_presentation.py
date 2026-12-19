"""Presentation-only labels; the existing assessment safety gates remain unchanged."""
from .research_assessment_flow import STAGE_LABELS as ORIGINAL_LABELS

DISCLAIMER = ("For sample cases only. AI results do not establish a diagnosis or clinical urgency. "
              "Model scores are not the probability of illness. For real symptoms, consult a qualified professional. In an emergency, seek immediate help; do not wait for an assessment.")
STAGE_LABELS = dict(ORIGINAL_LABELS, result="Assessment results", blocked="Warning reported")


def urgency_view(urgency):
    if urgency is None:
        return None
    out = dict(urgency)
    labels = {"emergency":"Emergency warning reported",
              "doctor_consultation":"Consultation rule matched",
              "lower_urgency":"Lower-urgency rule matched",
              "insufficient_information":"Insufficient information"}
    out["label"] = labels.get(out.get("category"), "Insufficient information")
    out["limitation"] = ("The urgency rules are not clinically validated and cannot establish "
                         "whether it is safe to wait or manage symptoms at home.")
    return out
