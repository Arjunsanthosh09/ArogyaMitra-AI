"""Phase 19.2: bridge Phase 17's locked workflow to Phase 19.1's offline catalog.

Only existing server-rendered routes should call this service with trusted
server-owned simulated state. No new REST API, database table or model training.
"""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

from .assessment_result_builder import PHASE, READY, base, build_result, fingerprint
from .research_assessment_flow import apply_output, terminal

ROOT = Path(__file__).resolve().parents[2]
EXTENSION_KEY = "arogya_unified_assessment"
RUNTIME_PATH = ROOT / "trained_models/runtime/prediction_manifest.json"


def read_runtime(path):
    raw = path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    names = manifest.get("disease_names")
    if (manifest.get("schema_version") != 1 or manifest.get("research_only") is not True
            or manifest.get("clinical_use_permitted") is not False
            or not isinstance(names, list) or len(names) != 49
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("Invalid locked prediction manifest")
    return hashlib.sha256(raw).hexdigest(), tuple(names)


class UnifiedAssessmentService:
    def __init__(self, adaptive, catalog, *, manifest_path=RUNTIME_PATH, logger=None):
        if not getattr(adaptive, "available", False):
            raise RuntimeError("Adaptive research service is unavailable")
        self.adaptive, self.catalog = adaptive, catalog
        self.manifest_path = Path(manifest_path)
        self.logger = logger
        self.runtime_digest, self.labels = read_runtime(self.manifest_path)
        info = catalog.describe()
        if (info.get("phase") != "19.1" or info.get("status") != "offline_research_catalog_ready"
                or info.get("conditions") != list(self.labels)
                or info.get("research_only") is not True
                or info.get("clinical_use_permitted") is not False
                or info.get("approved_for_patient_use") is not False
                or not isinstance(info.get("catalog_build_id"), str) or not info["catalog_build_id"]):
            raise RuntimeError("Offline catalog and prediction class order do not match")
        self.catalog_build_id = info["catalog_build_id"]

    def _runtime_current(self):
        return read_runtime(self.manifest_path) == (self.runtime_digest, self.labels)

    def advance(self, state, *, confirmed_simulated_input=False, finish=False, initial_review=False):
        if confirmed_simulated_input is not True:
            raise ValueError("Explicit simulated-use confirmation required")
        # Never reopen terminal state or mutate the caller's state.
        if state.get("stage") not in ("screening", "review", "question"):
            raise ValueError("Only an active research case can advance")
        draft = deepcopy(state)
        out = self.adaptive.next_step(age=draft["age"], sex=draft["sex"],
            emergency_answers=draft["emergency_answers"], evidence_answers=draft["evidence_answers"],
            text=draft["text"], simulated_input=True, confirmed=True,
            text_reviewed=draft["text_reviewed"], finish=finish, explain=True)

        # A positive warning wins even if a future adapter returns contradictory
        # top-level status. Never let that response expose a model candidate.
        if isinstance(out, dict) and isinstance(out.get("screening"), dict):
            screen = out["screening"]
            if (screen.get("status") == "emergency_warning_reported"
                    or isinstance(screen.get("triggered_rules"), list) and screen["triggered_rules"]):
                return terminal(draft, "blocked", "emergency_warning_reported", screening=screen)
        # Preserve the existing gate/abstention/questionnaire behavior.
        try:
            next_state = apply_output(draft, out, initial_review=initial_review)
        except (ValueError, TypeError, KeyError, AttributeError):
            return terminal(draft, "unavailable", "model_unavailable")
        if next_state["stage"] != "result":
            return next_state

        # Additional fail-closed checks for a new unified terminal result.
        try:
            screen = out["screening"]
            # The real Phase 13 runtime has already loaded when a result is accepted.
            loaded_labels = tuple(self.adaptive.prediction.loader.ensure_loaded().disease_names)
            prediction = next_state["result"]["prediction"]
            names = [c["condition"] for c in prediction["candidates"]]
            if (screen.get("status") != "no_configured_warning_reported"
                    or screen.get("triggered_rules") != []
                    or screen.get("research_prediction_allowed") is not True
                    or screen.get("checklist_complete") is not True
                    or screen.get("research_only") is not True
                    or screen.get("clinical_use_permitted") is not False
                    or out.get("model_invoked") is not True
                    or loaded_labels != self.labels or not self._runtime_current()
                    or len(set(names)) != len(names) or any(n not in self.labels for n in names)):
                raise ValueError("Unified acceptance gate mismatch")
            next_state["unified_gate"] = dict(phase=PHASE, research_only=True,
                clinical_use_permitted=False, model_invoked=True,
                warning_status=screen["status"], runtime_manifest_sha256=self.runtime_digest,
                catalog_build_id=self.catalog_build_id,
                result_sha256=fingerprint(next_state["result"]))
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            if self.logger:
                self.logger.warning("Unified assessment acceptance verification failed.")
            return terminal(draft, "unavailable", "model_unavailable")
        return next_state

    def result_for(self, record, *, confirmed_simulated_input=False):
        """Read-only view for a record already authorized by the route."""
        if confirmed_simulated_input is not True:
            return base("simulated_confirmation_required")
        if not isinstance(record, dict) or record.get("stage") != "result":
            return base("no_accepted_research_result")
        try:
            if not self._runtime_current():
                return base("result_provenance_mismatch")
            return build_result(record, self.catalog, runtime_digest=self.runtime_digest,
                labels=self.labels, catalog_build_id=self.catalog_build_id,
                confirmed_simulated_input=True)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
            if self.logger:
                self.logger.warning("Unified assessment source verification failed.")
            return base("source_catalog_unavailable")


def init_unified_assessment(app, *, manifest_path=RUNTIME_PATH):
    """Call after adaptive questioning, Phase 17 and offline catalog initialization."""
    if app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED", False) is not True:
        return None
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Unified assessment already initialized")
    adaptive = app.extensions.get("arogya_adaptive_questioning")
    catalog = app.extensions.get("arogya_offline_medical_catalog")
    if adaptive is None or catalog is None:
        raise RuntimeError("Initialize adaptive questioning and offline catalog first")
    unified = UnifiedAssessmentService(adaptive, catalog, manifest_path=manifest_path, logger=app.logger)
    app.extensions[EXTENSION_KEY] = unified
    return unified
