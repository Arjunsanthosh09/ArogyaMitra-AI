"""Phase 19.3.3: deterministic offline educational answer construction.

Trusted server-owned context only. No prediction, LLM/API call, clinical
triage, patient data, database writes, or Flask route. Catalog references
are navigation links, not evidence that an answer is clinically correct.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from rag.offline_catalog import INTENTS, CatalogError
from .assessment_result_builder import project_packet
from .chatbot_context_service import (
    CONTEXT_VERSION, FALSE_FLAGS, create_chatbot_context_service,
)
from .chatbot_query_service import VERSION as QUERY_VERSION
from .research_care_education import load_library
from .offline_medical_catalog import create_offline_medical_catalog

PHASE = "19.3.3"
VERSION = "19.3.3-v1"
EXTENSION_KEY = "arogya_chatbot_answer"
ROOT = Path(__file__).resolve().parents[2]
READY = "educational_query_ready"
CATALOG_FALSE = (
    "approved_for_patient_use", "clinical_use_permitted",
    "clinical_accuracy_measured", "clinical_care_content_approved",
    "runtime_embedding_required",
)
LIMITATION = (
    "Academic simulated educational questions only. Curated topic text is "
    "general education; retrieved links are unreviewed research navigation, "
    "not a diagnosis, personalized remedy, clinical triage or medical clearance."
)
INTENT_LABELS = dict(overview="Overview", symptoms="Symptoms", causes="Causes",
                     prevention="Prevention", care="General care information")


class AnswerConfigurationError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise AnswerConfigurationError(message)


def base(status, message, *, resolution=None, context_used=False):
    return dict(phase=PHASE, answer_version=VERSION, status=status,
                message=message, context_resolution=resolution,
                context_used=context_used, condition=None, sections=[],
                catalog_build_id=None, education_library_sha256=None,
                retrieval_performed=False, answer_available=False,
                research_only=True, approved_for_patient_use=False,
                clinical_use_permitted=False, clinical_accuracy_measured=False,
                clinical_care_content_approved=False, clinical_triage_performed=False,
                diagnosis_performed=False, emergency_clearance=False,
                medical_advice_generated=False, treatment_recommendations=[],
                model_invoked=False, raw_query_saved=False, limitation=LIMITATION)


class ChatbotAnswerService:
    def __init__(self, context_service, catalog, *, library_path):
        self.context_service = context_service
        self.catalog = catalog
        self.library_path = Path(library_path)
        self.labels = tuple(context_service.labels)
        require(len(self.labels) == len(set(self.labels)) == 49, "Expected 49 locked labels")
        self._context_meta = deepcopy(context_service.describe())
        require(self._context_meta.get("phase") == "19.3.2"
                and self._context_meta.get("context_version") == CONTEXT_VERSION
                and self._context_meta.get("query_policy_version") == QUERY_VERSION
                and self._context_meta.get("supported_intents") == list(INTENTS)
                and self._context_meta.get("research_only") is True
                and self._context_meta.get("clinical_use_permitted") is False,
                "Incompatible context service")
        self._catalog_meta = deepcopy(catalog.describe())
        m = self._catalog_meta
        require(m.get("phase") == "19.1"
                and m.get("status") == "offline_research_catalog_ready"
                and isinstance(m.get("catalog_build_id"), str) and bool(m["catalog_build_id"])
                and isinstance(m.get("identity"), dict) and bool(m["identity"])
                and m.get("conditions") == list(self.labels)
                and m.get("intents") == list(INTENTS)
                and m.get("packet_count") == 49 * len(INTENTS)
                and m.get("backend") == "offline_json"
                and m.get("research_only") is True
                and all(m.get(k) is False for k in CATALOG_FALSE),
                "Incompatible offline catalog")
        self._library, self._library_digest = load_library(self.labels, self.library_path)

    def new_context(self, conversation_id=None):
        return self.context_service.new_context(conversation_id)

    def _assert_current(self):
        require(self.catalog.describe() == self._catalog_meta
                and self.context_service.describe() == self._context_meta
                and tuple(self.context_service.labels) == self.labels,
                "Dependency identity changed")
        _, digest = load_library(self.labels, self.library_path)
        require(digest == self._library_digest, "Education library changed; restart service")

    def describe(self):
        return dict(phase=PHASE, answer_version=VERSION, condition_count=len(self.labels),
                    supported_intents=list(INTENTS), curated_condition_count=len(self._library["entries"]),
                    catalog_build_id=self._catalog_meta["catalog_build_id"],
                    education_library_sha256=self._library_digest,
                    runtime_embedding_required=False, external_api_required=False,
                    research_only=True, clinical_use_permitted=False,
                    approved_for_patient_use=False)

    def _accepted_plan(self, out, next_context, consent):
        require(consent is True and out.get("phase") == "19.3.2"
                and out.get("context_version") == CONTEXT_VERSION
                and out.get("query_plan_ready") is True
                and out.get("status") == READY and out.get("research_only") is True
                and all(out.get(k) is False for k in (
                    "clinical_use_permitted", "approved_for_patient_use", "emergency_clearance",
                    "clinical_triage_performed", "retrieval_performed", "model_invoked", "raw_query_saved"))
                and out.get("context_resolution") in ("explicit_topic", "topic_switched", "followup_resolved")
                and out.get("context_used") is (out["context_resolution"] == "followup_resolved"),
                "Invalid accepted context")
        plan = out["query_plan"]
        require(plan.get("phase") == "19.3.1" and plan.get("policy_version") == QUERY_VERSION
                and plan.get("status") == READY and plan.get("query_plan_ready") is True
                and plan.get("research_only") is True
                and all(plan.get(k) is False for k in FALSE_FLAGS)
                and plan.get("warning_phrase_rule_ids") == []
                and plan.get("match_scope") in ("canonical_label", "specific_search_candidate"),
                "Invalid upstream query plan")
        label = out["active_condition"]
        intents = plan["intents"]
        require(isinstance(label, str) and label in self.labels
                and plan["topic_candidates"] == [label]
                and isinstance(intents, list) and 1 <= len(intents) <= 2
                and all(isinstance(i, str) and i in INTENTS for i in intents)
                and len(set(intents)) == len(intents)
                and plan["requests"] == [{"condition": label, "intent": i} for i in intents]
                and next_context.active_condition == label
                and next_context.last_intents == tuple(intents),
                "Plan/context mismatch")
        return label, intents

    def _section(self, label, intent):
        packet = self.catalog.build_packet(label, intent=intent, research_only=True, previews=False)
        projected = project_packet(packet, label, intent, self._catalog_meta["identity"])
        # The two independent sources have different provenance. Do not
        # present verified navigation links as citations for text in the card.
        card = self._library["entries"].get(label)
        paragraphs = []
        if card:
            if intent == "overview":
                paragraphs = [card["overview"]]
            elif intent == "care":
                paragraphs = [card["care"]]
            elif intent == "prevention":
                paragraphs = list(card["prevention"])
        # No dedicated symptom/cause summaries in the existing card schema.
        # Never turn warning signs or broad background into a symptom list.
        if paragraphs:
            status = "curated_education"
            message = ("General background about a related topic, not exact subtype information."
                       if card["scope"] == "broader_background" else
                       "General educational information about this named condition.")
        elif projected["groups"]:
            status = "reference_only"
            message = ("No curated summary for this question in the local education library. "
                       "The following are research reference links, not a verified answer.")
        else:
            status = "insufficient_information"
            message = "No curated summary or matching local research reference for this question."
        return dict(intent=intent, title=INTENT_LABELS[intent], status=status,
                    message=message, paragraphs=paragraphs,
                    education_scope=card["scope"] if paragraphs else None,
                    education_sources=deepcopy(card["sources"]) if paragraphs else [],
                    source_checked_on=self._library["source_checked_on"] if paragraphs else None,
                    catalog_status=projected["status"], reference_groups=projected["groups"])

    def process_turn(self, query, context, *, conversation_id, confirmed_simulated_input=False):
        """Call after owner authorization; never deserialize a client context.

        All input passes the context/query guard first. No retrieval for
        rejected turns. On any dependency or packet failure discard the
        whole answer (including successful earlier intents) and clear topic.
        """
        try:
            out, updated = self.context_service.process_turn(
                query, context, conversation_id=conversation_id,
                confirmed_simulated_input=confirmed_simulated_input)
            if out["status"] != READY:
                plan = out["query_plan"]
                require(out.get("query_plan_ready") is False
                        and plan.get("query_plan_ready") is False
                        and plan.get("requests") == []
                        and isinstance(plan.get("message"), str), "Inconsistent blocked plan")
                return base(out["status"], plan["message"],
                            resolution=out["context_resolution"],
                            context_used=False), updated
            label, intents = self._accepted_plan(out, updated, confirmed_simulated_input)
            self._assert_current()
            sections = [self._section(label, intent) for intent in intents]
            self._assert_current()
            statuses = {s["status"] for s in sections}
            status = ("educational_answer_ready" if statuses == {"curated_education"} else
                      "partial_educational_answer" if "curated_education" in statuses else
                      "research_references_ready" if "reference_only" in statuses else
                      "insufficient_information")
            result = base(status, {
                "educational_answer_ready": "Educational topic information is available.",
                "partial_educational_answer": "Some requested education is unavailable; see each section.",
                "research_references_ready": "Research reference links are available; no curated answer for the requested information.",
                "insufficient_information": "The local knowledge library cannot answer this question.",
            }[status], resolution=out["context_resolution"], context_used=out["context_used"])
            result.update(condition=label, sections=sections, retrieval_performed=True,
                          answer_available="curated_education" in statuses,
                          catalog_build_id=self._catalog_meta["catalog_build_id"],
                          education_library_sha256=self._library_digest)
            return result, updated
        except (CatalogError, OSError, ValueError, TypeError, KeyError,
                AttributeError, RuntimeError, OverflowError):
            # Do not expose exception messages, paths, query, or partial text.
            return base("knowledge_unavailable",
                        "Local educational knowledge is unavailable. Start a new topic later.",
                        resolution="cleared_knowledge_error"), self.new_context(conversation_id)


def create_chatbot_answer_service(project_root=None, *, context_service=None,
                                  catalog=None, library_path=None):
    root = Path(project_root) if project_root is not None else ROOT
    if context_service is None:
        context_service = create_chatbot_context_service(root)
    if catalog is None:
        catalog = create_offline_medical_catalog(root, research_only=True)
    if library_path is None:
        library_path = root / "datasets/custom/research_care_education.json"
    return ChatbotAnswerService(context_service, catalog, library_path=library_path)


def init_chatbot_answer_service(app, *, project_root=None):
    """Optional Flask registration; call once after context and catalog."""
    require(EXTENSION_KEY not in app.extensions, "Chatbot answer service already initialized")
    context = app.extensions.get("arogya_chatbot_context")
    catalog = app.extensions.get("arogya_offline_medical_catalog")
    require(context is not None and catalog is not None,
            "Initialize the chatbot context and offline medical catalog first")
    service = create_chatbot_answer_service(project_root, context_service=context, catalog=catalog)
    app.extensions[EXTENSION_KEY] = service
    return service
