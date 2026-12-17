"""Safety gate in front of Phase 13's synchronous research prediction service.

No clinical urgency levels, no patient-facing endpoint, and no automatic calls.
Use the wrapper (not a direct predict call) in future simulated-case routes.
"""
from __future__ import annotations

from collections.abc import Mapping
from .red_flag_engine import (
    DEFAULT_RULES, RedFlagEngine, RuleConfigurationError,
    screening_unavailable, GENERAL_ACTION, LIMITATION,
)


class TriageService:
    def __init__(self, rules_path=DEFAULT_RULES):
        try:
            self._engine = RedFlagEngine(rules_path)
        except RuleConfigurationError:
            # Fail closed, including when the app has not installed the JSON file.
            self._engine = None

    @property
    def available(self):
        return self._engine is not None

    def questions(self):
        return self._engine.questions() if self.available else []

    def screen(self, answers):
        if not self.available:
            return screening_unavailable()
        try:
            return self._engine.screen(answers)
        except Exception:
            return screening_unavailable()

    def assess_simulated_case(self, prediction_service, *, age, sex, evidences,
                              answers=None, simulated_input=False, explain=False):
        """Run checklist before invoking any model, using Phase 13's existing API.

        Only explicit simulated adult examples (18–109) with all answers 'no'
        may continue. This is NOT a clinical clearance. The locked prediction
        service still performs its own feature validation and uncertainty gate.
        """
        screen = self.screen(answers)
        result = {
            "status": screen["status"],
            "screening": screen,
            "prediction": None,
            "prediction_invoked": False,
            "research_only": True,
            "clinical_use_permitted": False,
            "limitation": LIMITATION,
            "action": screen["action"],
        }
        if not screen["research_prediction_allowed"]:
            return result
        if simulated_input is not True:
            result["status"] = "research_input_required"
            result["message"] = "Real patient prediction is blocked."
            return result
        if type(age) is not int or not 18 <= age <= 109:
            result["status"] = "unsupported_age_scope"
            result["message"] = "Only simulated adult ages 18–109 are supported by this wrapper."
            return result
        if type(explain) is not bool:
            result["status"] = "unsupported_input"
            result["message"] = "Invalid explanation option."
            return result
        if not callable(getattr(prediction_service, "predict", None)):
            result["status"] = "prediction_unavailable"
            return result
        try:
            result["prediction_invoked"] = True
            prediction = prediction_service.predict(
                age=age, sex=sex, evidences=evidences,
                simulated_input=True, explain=explain,
            )
            if (not isinstance(prediction, Mapping)
                    or prediction.get("clinical_use_permitted") is not False
                    or prediction.get("research_only") is not True
                    or prediction.get("status") not in {
                        "research_rule_satisfied", "abstained", "insufficient_evidence",
                        "unsupported_input", "model_unavailable",
                    }):
                raise ValueError("Unexpected prediction contract.")
            # Do not expose candidates on a failed prediction gate.
            if prediction["status"] != "research_rule_satisfied":
                result["prediction"] = {
                    "status": prediction["status"],
                    "clinical_use_permitted": False,
                    "research_only": True,
                }
            else:
                result["prediction"] = dict(prediction)
            result["status"] = prediction["status"]
            return result
        except Exception:
            result["status"] = "prediction_unavailable"
            result["prediction"] = None
            result["action"] = GENERAL_ACTION
            return result


def init_triage_service(app):
    """Idempotent app-factory registration. Never loads a prediction model."""
    key = "arogya_triage_service"
    if key not in app.extensions:
        app.extensions[key] = TriageService(app.config.get("EMERGENCY_RULES_PATH", DEFAULT_RULES))
    return app.extensions[key]
