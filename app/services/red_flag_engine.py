"""Limited, source-linked emergency checklist for simulated adult cases.

No diagnosis, urgency clearance, NLP, symptom inference or clinical validation.
No Flask, database, machine-learning or network dependencies.
"""
from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Mapping

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES = ROOT / "datasets" / "custom" / "emergency_rules.json"

EXPECTED_IDS = (
    "breathing_difficulty", "choking", "chest_warning", "stroke_warning",
    "unresponsive_or_fainting", "altered_awareness", "uncontrolled_bleeding",
    "blood_in_vomit_or_cough", "airway_swelling", "sudden_severe_pain",
    "serious_injury", "poisoning", "other_emergency_concern",
)
VALID_ANSWERS = ("yes", "no", "unknown")
LIMITATION = (
    "Limited academic checklist, not a clinically validated triage tool. "
    "No result rules out an emergency, determines a safe waiting time, "
    "or provides a diagnosis or treatment."
)
EMERGENCY_ACTION = (
    "If this is a real situation, seek emergency medical help now. "
    "In India, call 112; elsewhere, use the local emergency number. "
    "Do not wait for an app prediction."
)
GENERAL_ACTION = (
    "This is not medical clearance. For real symptoms, seek advice from "
    "a qualified healthcare professional. If an emergency may be occurring, "
    "seek emergency help immediately; in India call 112."
)


class RuleConfigurationError(ValueError):
    """Missing, malformed or unsupported ruleset."""


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RuleConfigurationError("Duplicate JSON key.")
        result[key] = value
    return result


def load_rules(path=DEFAULT_RULES):
    """Validate the entire catalog; never silently drop a configured rule."""
    try:
        with Path(path).open("r", encoding="utf-8-sig") as handle:
            config = json.load(handle, object_pairs_hook=_unique_object)
        if (not isinstance(config, dict)
                or type(config.get("schema_version")) is not int
                or config["schema_version"] != 1
                or config.get("ruleset_version") != "1.0.0"
                or config.get("clinical_use_permitted") is not False):
            raise RuleConfigurationError("Unsupported ruleset header.")
        sources = config["sources"]
        if not isinstance(sources, dict) or not sources:
            raise RuleConfigurationError("Missing source catalog.")
        for source in sources.values():
            if (not isinstance(source, dict)
                    or not isinstance(source.get("title"), str)
                    or not source["title"].strip()
                    or not isinstance(source.get("url"), str)
                    or not source["url"].startswith("https://")):
                raise RuleConfigurationError("Invalid source entry.")
        contact = config["emergency_contact"]
        if contact != {"country": "India", "number": "112", "source": "india_erss"} or "india_erss" not in sources:
            raise RuleConfigurationError("Invalid emergency contact metadata.")
        rules = config["rules"]
        if not isinstance(rules, list) or len(rules) != len(EXPECTED_IDS):
            raise RuleConfigurationError("Incomplete ruleset.")
        ids = []
        for rule in rules:
            if not isinstance(rule, dict):
                raise RuleConfigurationError("Invalid rule.")
            for key in ("id", "label", "question"):
                if not isinstance(rule.get(key), str) or not rule[key].strip():
                    raise RuleConfigurationError("Invalid rule text.")
            refs = rule.get("sources")
            if (not isinstance(refs, list) or not refs
                    or any(not isinstance(ref, str) or ref not in sources for ref in refs)):
                raise RuleConfigurationError("Rule has invalid sources.")
            ids.append(rule["id"])
        if tuple(ids) != EXPECTED_IDS:
            raise RuleConfigurationError("Ruleset IDs or order differ from expected catalog.")
        return config
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise RuleConfigurationError("Emergency rules unavailable or invalid.") from exc


def screening_unavailable():
    return {
        "status": "screening_unavailable",
        "ruleset_version": None,
        "clinical_use_permitted": False,
        "research_only": True,
        "screening_performed": False,
        "checklist_complete": False,
        "configured_warning_reported": None,
        "research_prediction_allowed": False,
        "triggered_rules": [],
        "missing_answers": [],
        "unknown_answers": [],
        "invalid_answers": [],
        "unexpected_answer_count": 0,
        "message": "Emergency screening is unavailable; no research prediction is permitted.",
        "action": GENERAL_ACTION,
        "limitation": LIMITATION,
    }


class RedFlagEngine:
    def __init__(self, rules_path=DEFAULT_RULES):
        self._config = load_rules(rules_path)

    def questions(self):
        """Fresh copies for an eventual simulated-case Flask form."""
        return [
            {"id": rule["id"], "label": rule["label"], "question": rule["question"]}
            for rule in self._config["rules"]
        ]

    def screen(self, answers):
        """Recognized answers are exactly 'yes', 'no', or 'unknown'.

        Missing/invalid values never imply 'no'. A recognized positive
        overrides incomplete/invalid data. No answer is inferred from DDXPlus.
        """
        malformed = not isinstance(answers, Mapping)
        answers = {} if malformed else answers
        missing, unknown, invalid, triggered = [], [], [], []
        unexpected_count = sum(key not in EXPECTED_IDS for key in answers)
        for rule in self._config["rules"]:
            key = rule["id"]
            if key not in answers:
                missing.append(key)
                continue
            # Flask MultiDict can contain duplicate submitted values. Treat
            # duplicates as invalid, but never ignore an explicit positive.
            getlist = getattr(answers, "getlist", None)
            values = getlist(key) if callable(getlist) else [answers[key]]
            if len(values) != 1 or any(
                not isinstance(v, str) or v not in VALID_ANSWERS for v in values
            ):
                invalid.append(key)
            elif values[0] == "unknown":
                unknown.append(key)
            if any(isinstance(v, str) and v == "yes" for v in values):
                triggered.append({
                    "id": key,
                    "label": rule["label"],
                    "sources": [dict(self._config["sources"][s]) for s in rule["sources"]],
                })
        complete = not (malformed or missing or unknown or invalid or unexpected_count)
        if triggered:
            status = "emergency_warning_reported"
            message = "At least one configured emergency warning was reported. Prediction blocked."
            action = EMERGENCY_ACTION
        elif not complete:
            status = "screening_incomplete"
            message = "Checklist is incomplete or invalid. Prediction blocked."
            action = GENERAL_ACTION
        else:
            status = "no_configured_warning_reported"
            message = (
                "All configured answers are explicitly no. This limited checklist "
                "does not exclude emergencies or indicate that home care is appropriate."
            )
            action = GENERAL_ACTION
        return {
            "status": status,
            "ruleset_version": self._config["ruleset_version"],
            "clinical_use_permitted": False,
            "research_only": True,
            "screening_performed": True,
            "checklist_complete": complete,
            "configured_warning_reported": True if triggered else (False if complete else None),
            "research_prediction_allowed": status == "no_configured_warning_reported",
            "triggered_rules": triggered,
            "missing_answers": missing,
            "unknown_answers": unknown,
            "invalid_answers": invalid,
            "unexpected_answer_count": unexpected_count,
            "malformed_answers": malformed,
            "message": message,
            "action": action,
            "limitation": LIMITATION,
        }
