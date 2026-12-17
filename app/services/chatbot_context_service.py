"""Phase 19.3.2: explicit, short-lived, server-owned educational topic context.

This service wraps the Phase 19.3.1 parser. It does not store raw messages,
access Flask sessions, read patient records, retrieve sources, diagnose, or
perform clinical triage. Context objects must stay on the trusted server.
A future authenticated conversation route must enforce owner binding,
serialization/concurrency rules and authorization before using this service.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re
import secrets
import time
from typing import Callable

from .chatbot_query_service import (
    ChatbotQueryService, INTENTS, VERSION as QUERY_VERSION,
    create_chatbot_query_service, tokenize,
)

PHASE = "19.3.2"
CONTEXT_VERSION = "19.3.2-v1"
EXTENSION_KEY = "arogya_chatbot_context"
DEFAULT_TTL_SECONDS = 900
DEFAULT_MAX_FOLLOWUPS = 8
ID_PATTERN = re.compile(r"[a-f0-9]{32}")
LIMITATION = (
    "Simulated English information routing only. Topic context is not a "
    "patient history, diagnosis, treatment plan, clinical triage, or emergency clearance. "
    "Only a limited, explicit follow-up grammar is supported."
)
SAFETY_HOLD_STATUSES = {
    "safety_sensitive_phrase", "medication_or_remedy_request",
    "personal_assessment_request", "simulated_confirmation_required",
    "invalid_query", "unsupported_query",
}
# Only these exact, closed forms may inherit a topic. Other unknown text
# must not be reinterpreted as a question about the remembered condition.
FOLLOWUP_FORMS = {
    "overview": {
        "overview", "definition", "meaning", "what is it", "what is this",
        "what is that", "what does it mean", "explain it", "describe it",
        "tell me about it", "about it", "more about it",
        "overview of it", "its overview", "and what is it",
    },
    "symptoms": {
        "symptoms", "signs", "what are the symptoms", "what are its symptoms",
        "what are the signs", "what are its signs", "what are the symptoms of it",
        "symptoms of it", "its symptoms", "signs of it", "list its symptoms",
        "and symptoms", "and the symptoms", "what about symptoms", "how about symptoms",
        "what about its symptoms", "signs and symptoms", "symptoms and signs",
    },
    "causes": {
        "causes", "risk factors", "what are the causes", "what are its causes",
        "what causes it", "causes of it", "its causes", "why does it occur",
        "what are its risk factors", "what are the risk factors",
        "and causes", "and the causes", "what about causes", "how about causes",
        "what about its causes", "causes and risk factors",
    },
    "prevention": {
        "prevention", "how to prevent it", "how can people prevent it",
        "how do people prevent it", "how is it prevented", "can it be prevented",
        "ways to prevent it", "its prevention", "prevention of it",
        "and prevention", "what about prevention", "how about prevention",
    },
    "care": {
        "care", "general care", "care information", "treatment", "treatment options",
        "management", "how is it treated", "how is it managed",
        "how do clinicians treat it", "what are its treatment options",
        "what are the treatment options", "treatment of it", "management of it",
        "and treatment", "and care", "what about treatment", "what about care",
        "how about treatment",
    },
}
FOLLOWUP_INDEX = {phrase: intent for intent, phrases in FOLLOWUP_FORMS.items()
                  for phrase in phrases}
MULTI_FOLLOWUP = re.compile(
    r"(?:and |what are (?:its |the )?|what about )?"
    r"(overview|symptoms|causes|prevention|treatment) and "
    r"(overview|symptoms|causes|prevention|treatment)(?: of it)?"
)
RESET_FORMS = {
    "reset", "reset context", "clear context", "new topic",
    "start over", "forget previous topic", "clear conversation",
}
# The prior accepted query is never retained. Reconstruct only allowlisted
# templates from exact canonical catalog labels and allowlisted intents.
SINGLE_TEMPLATE = {
    "overview": "overview of {label}",
    "symptoms": "symptoms of {label}",
    "causes": "causes of {label}",
    "prevention": "prevention of {label}",
    "care": "general care for {label}",
}
FALSE_FLAGS = (
    "clinical_use_permitted", "approved_for_patient_use", "diagnosis_performed",
    "clinical_triage_performed", "emergency_clearance", "clinical_accuracy_measured",
    "medical_advice_generated", "retrieval_performed", "model_invoked",
)


class ContextConfigurationError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ConversationContext:
    """In-process object, not a browser cookie, database row or signed token."""
    conversation_id: str
    engine_instance_id: str
    context_version: str
    active_condition: str | None = None
    last_intents: tuple[str, ...] = ()
    expires_at: float | None = None
    consecutive_followups: int = 0


def normalize_followup(query):
    # Called only after Phase 19.3.1 accepted the input as sufficiently valid
    # to return context_required or unknown_topic.
    text = " ".join(tokenize(query))
    if text.startswith("please "):
        text = text[7:]
    if text.endswith(" please"):
        text = text[:-7]
    return text


def followup_intents(text):
    if text in FOLLOWUP_INDEX:
        return (FOLLOWUP_INDEX[text],)
    match = MULTI_FOLLOWUP.fullmatch(text)
    if not match:
        return ()
    return tuple(dict.fromkeys("care" if v == "treatment" else v for v in match.groups()))


def blocked_plan(base, status, message):
    """Keep upstream safety flags and discard any actionable search fields."""
    result = dict(base)
    result.update(status=status, message=message, query_plan_ready=False,
                  topic_candidates=[], requests=[], intents=[], match_scope=None)
    return result


class ChatbotContextService:
    def __init__(self, query_service: ChatbotQueryService, *,
                 ttl_seconds=DEFAULT_TTL_SECONDS,
                 max_followups=DEFAULT_MAX_FOLLOWUPS,
                 clock: Callable[[], float] = time.monotonic):
        meta = query_service.describe()
        if (meta.get("policy_version") != QUERY_VERSION
                or meta.get("research_only") is not True
                or meta.get("clinical_use_permitted") is not False
                or meta.get("intents") != list(INTENTS)):
            raise ContextConfigurationError("Incompatible research query service")
        if (type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 3600
                or type(max_followups) is not int or not 1 <= max_followups <= 30
                or not callable(clock)):
            raise ContextConfigurationError("Invalid context limits")
        self.query_service = query_service
        self.labels = tuple(query_service.labels)
        self.identity = dict(meta.get("identity", {}))
        self.ttl_seconds = ttl_seconds
        self.max_followups = max_followups
        self._clock = clock
        self._instance_id = secrets.token_hex(16)

    @staticmethod
    def _check_id(conversation_id):
        if not isinstance(conversation_id, str) or not ID_PATTERN.fullmatch(conversation_id):
            raise ContextConfigurationError("Invalid trusted conversation identifier")

    def new_context(self, conversation_id=None):
        """Create an empty context. Caller must keep it isolated per owner."""
        identifier = secrets.token_hex(16) if conversation_id is None else conversation_id
        self._check_id(identifier)
        return ConversationContext(identifier, self._instance_id, CONTEXT_VERSION)

    def describe(self):
        return dict(phase=PHASE, context_version=CONTEXT_VERSION,
                    query_policy_version=QUERY_VERSION, condition_count=len(self.labels),
                    supported_intents=list(INTENTS), followup_forms=len(FOLLOWUP_INDEX),
                    ttl_seconds=self.ttl_seconds, max_consecutive_followups=self.max_followups,
                    identity=dict(self.identity), research_only=True,
                    clinical_use_permitted=False, raw_query_storage=False)

    def _now(self):
        value = self._clock()
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ContextConfigurationError("Invalid monotonic clock")
        return float(value)

    def _validate_context(self, context, conversation_id, now):
        if (not isinstance(context, ConversationContext)
                or context.conversation_id != conversation_id
                or context.engine_instance_id != self._instance_id
                or context.context_version != CONTEXT_VERSION
                or type(context.consecutive_followups) is not int
                or not 0 <= context.consecutive_followups <= self.max_followups
                or type(context.last_intents) is not tuple):
            return "invalid"
        if context.active_condition is None:
            return ("empty" if context.last_intents == () and context.expires_at is None
                    and context.consecutive_followups == 0 else "invalid")
        if (not isinstance(context.active_condition, str)
                or context.active_condition not in self.labels
                or not 1 <= len(context.last_intents) <= 2
                or any(intent not in INTENTS for intent in context.last_intents)
                or len(set(context.last_intents)) != len(context.last_intents)
                or type(context.expires_at) not in (int, float)
                or not math.isfinite(context.expires_at)
                or context.expires_at - now > self.ttl_seconds):
            return "invalid"
        return "expired" if now >= context.expires_at else "active"

    def _accepted(self, plan):
        if (not isinstance(plan, dict)
                or plan.get("phase") != "19.3.1"
                or plan.get("policy_version") != QUERY_VERSION
                or plan.get("status") != "educational_query_ready"
                or plan.get("query_plan_ready") is not True
                or plan.get("research_only") is not True
                or any(plan.get(k) is not False for k in FALSE_FLAGS)
                or plan.get("warning_phrase_rule_ids") != []
                or plan.get("match_scope") not in ("canonical_label", "specific_search_candidate")):
            return None
        topics, intents, requests = (plan.get(k) for k in ("topic_candidates", "intents", "requests"))
        if (not isinstance(topics, list) or len(topics) != 1 or topics[0] not in self.labels
                or not isinstance(intents, list) or not 1 <= len(intents) <= 2
                or any(intent not in INTENTS for intent in intents)
                or len(set(intents)) != len(intents)
                or requests != [{"condition": topics[0], "intent": i} for i in intents]):
            return None
        return topics[0], tuple(intents)

    def _active(self, conversation_id, accepted, now, count):
        label, intents = accepted
        return ConversationContext(conversation_id, self._instance_id, CONTEXT_VERSION,
                                   label, intents, now + self.ttl_seconds, count)

    def _out(self, plan, context, resolution):
        # Return state separately from the public-facing plan. No session ID,
        # expiry, internal context object or raw text is exposed in result.
        if plan["status"] != "educational_query_ready" and (
                plan.get("query_plan_ready") is not False or plan.get("requests") != []
                or plan.get("intents") != []):
            plan = blocked_plan(plan, plan["status"], plan["message"])
        return ({
            "phase": PHASE, "context_version": CONTEXT_VERSION,
            "status": plan["status"], "context_resolution": resolution,
            "active_condition": context.active_condition,
            "context_used": resolution == "followup_resolved",
            "query_plan_ready": plan.get("query_plan_ready") is True,
            "research_only": True, "clinical_use_permitted": False,
            "approved_for_patient_use": False, "emergency_clearance": False,
            "clinical_triage_performed": False, "retrieval_performed": False,
            "model_invoked": False, "raw_query_saved": False,
            "query_plan": plan, "limitation": LIMITATION,
        }, context)

    def process_turn(self, query, context, *, conversation_id,
                     confirmed_simulated_input=False):
        """Return (public result, new server-side context), without mutation.

        Authorization of conversation_id and ownership of the context must
        be established by the caller. Do not accept context from form/JSON.
        All raw text first passes the unmodified Phase 19.3.1 safety parser.
        """
        self._check_id(conversation_id)
        clear = self.new_context(conversation_id)
        base = self.query_service.analyze(query,
                     confirmed_simulated_input=confirmed_simulated_input)
        status = base["status"]

        # Safety or missing consent always precedes context resolution.
        if status in SAFETY_HOLD_STATUSES:
            return self._out(base, clear, "cleared_safety_or_invalid")
        if confirmed_simulated_input is not True:
            return self._out(blocked_plan(base, "simulated_confirmation_required",
                         "Explicit simulated educational confirmation is required."),
                         clear, "cleared_safety_or_invalid")

        now = self._now()
        state = self._validate_context(context, conversation_id, now)
        if (self.query_service.describe().get("identity") != self.identity
                or tuple(self.query_service.labels) != self.labels):
            return self._out(blocked_plan(base, "context_service_stale",
                         "The query service identity changed. Restart this context service."),
                         clear, "cleared_stale")
        if state == "invalid":
            return self._out(blocked_plan(base, "context_invalid",
                         "Conversation context is invalid or belongs to a different conversation. Start again."),
                         clear, "cleared_invalid_context")

        if status == "educational_query_ready":
            accepted = self._accepted(base)
            if accepted is None:
                return self._out(blocked_plan(base, "invalid_query_plan",
                            "The upstream educational request was inconsistent."),
                            clear, "cleared_invalid_plan")
            resolution = ("topic_switched" if state == "active" and
                          context.active_condition != accepted[0] else
                          "explicit_topic")
            return self._out(base, self._active(conversation_id, accepted, now, 0), resolution)

        if status in {"greeting", "thanks", "help"}:
            # Conversational courtesy does not renew medical-topic expiry.
            return self._out(base, context if state == "active" else clear,
                             "context_preserved" if state == "active" else "no_active_context")

        if status not in {"context_required", "unknown_topic"}:
            # Ambiguous, broader and unsupported explicitly named topics
            # cannot silently fall back to the old topic.
            if base.get("query_plan_ready") or base.get("requests"):
                base = blocked_plan(base, "invalid_query_plan", "Unexpected upstream request.")
            return self._out(base, clear, "cleared_unresolved_topic")

        text = normalize_followup(query)
        if text in RESET_FORMS:
            return self._out(blocked_plan(base, "context_reset",
                         "Previous educational topic cleared. Ask about a new condition."),
                         clear, "context_reset")

        intents = followup_intents(text)
        if not intents:
            if status == "context_required":
                base = blocked_plan(base, "context_required",
                        "Please name the intended condition. This follow-up form is not supported.")
            return self._out(base, clear, "cleared_unresolved_topic")
        if state != "active":
            return self._out(blocked_plan(base, "context_required",
                         "There is no active educational topic. Please name the condition."),
                         clear, "context_expired" if state == "expired" else "no_active_context")
        if context.consecutive_followups >= self.max_followups:
            return self._out(blocked_plan(base, "context_required",
                         "Follow-up limit reached. Please name the condition again."),
                         clear, "followup_limit_reached")

        # Construct only a known canonical question and re-run the complete
        # parser. Never splice arbitrary raw input into a new query.
        label = context.active_condition
        if len(intents) == 1:
            rewritten = SINGLE_TEMPLATE[intents[0]].format(label=label)
        else:
            names = ["treatment" if intent == "care" else intent for intent in intents]
            rewritten = " and ".join(names) + " of " + label
        next_plan = self.query_service.analyze(rewritten, confirmed_simulated_input=True)
        accepted = self._accepted(next_plan)
        if accepted != (label, intents):
            if next_plan["status"] in SAFETY_HOLD_STATUSES:
                return self._out(next_plan, clear, "cleared_safety_or_invalid")
            return self._out(blocked_plan(next_plan, "context_required",
                        "The follow-up could not be independently verified. Please state the condition again."),
                        clear, "cleared_invalid_plan")
        new_state = self._active(conversation_id, accepted, now,
                                 context.consecutive_followups + 1)
        return self._out(next_plan, new_state, "followup_resolved")


def create_chatbot_context_service(project_root=None, *, query_service=None, **options):
    query_service = (create_chatbot_query_service(project_root) if query_service is None
                     else query_service)
    return ChatbotContextService(query_service, **options)


def init_chatbot_context_service(app, *, project_root=None):
    """Optional future Flask integration; no routes, DB or Flask session."""
    if EXTENSION_KEY in app.extensions:
        raise ContextConfigurationError("Chatbot context service already initialized")
    query_service = app.extensions.get("arogya_chatbot_query")
    if query_service is None:
        raise ContextConfigurationError("Initialize the Phase 19.3.1 query service first")
    context = create_chatbot_context_service(project_root, query_service=query_service)
    app.extensions[EXTENSION_KEY] = context
    return context
