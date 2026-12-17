"""Strict structured-input checks for the simulated DDXPlus research service."""
from __future__ import annotations
from numbers import Integral


class PredictionInputError(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


def validate_simulated_input(age, sex, evidences, *, simulated_input, explain):
    # Explicit caller declaration is a guardrail, not identity verification.
    if simulated_input is not True:
        raise PredictionInputError("research_only", "Only explicitly simulated research inputs are supported.")
    if type(explain) is not bool:
        raise PredictionInputError("invalid_explanation_flag", "explain must be boolean.")
    if isinstance(age,bool) or not isinstance(age,Integral) or not 0 <= age <= 109:
        raise PredictionInputError("unsupported_age", "Age must be an integer in the dataset range 0–109.")
    if not isinstance(sex,str) or sex not in ("M","F"):
        raise PredictionInputError("unsupported_sex_encoding", "Only the dataset's M/F feature encoding is supported.")
    if not isinstance(evidences,(list,tuple)) or len(evidences)>990:
        raise PredictionInputError("invalid_evidence_list", "Provide a bounded list of exact DDXPlus evidence tokens.")
    if any(not isinstance(t,str) or not t or len(t)>256 or t.strip()!=t for t in evidences):
        raise PredictionInputError("invalid_evidence_token", "Evidence tokens must be nonempty exact dataset strings.")
    if len(set(evidences))!=len(evidences):
        raise PredictionInputError("duplicate_evidence_token", "Duplicate evidence tokens are not accepted.")
    return int(age),sex,list(evidences)
