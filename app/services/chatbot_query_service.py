"""Phase 19.3.1: conservative offline English educational query parser.

Recognizes exact model labels and reviewed-for-search vocabulary candidates,
not diagnoses. A positive lexical hold blocks routing; a negative match
does not establish safety. No prediction, health advice, retrieval, session,
database, Flask, network or raw query persistence in this module.
"""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from pathlib import Path

PHASE = "19.3.1"
VERSION = "19.3.1-v1"
ROOT = Path(__file__).resolve().parents[2]
EXTENSION_KEY = "arogya_chatbot_query"
INTENTS = ("overview", "symptoms", "causes", "prevention", "care")
MAX_QUERY_LENGTH = 500
MAX_CONFIG_BYTES = 2_000_000
LABEL_COUNT = 49
WARNING_IDS = (
    "breathing_difficulty", "choking", "chest_warning", "stroke_warning",
    "unresponsive_or_fainting", "altered_awareness", "uncontrolled_bleeding",
    "blood_in_vomit_or_cough", "airway_swelling", "sudden_severe_pain",
    "serious_injury", "poisoning", "other_emergency_concern",
)
LIMITATION = (
    "English lexical query routing for simulated educational use only. "
    "No diagnosis, individualized treatment, clinical triage or emergency clearance. "
    "Recognized terms are catalog search labels, not medical findings; "
    "unrecognized warning phrases do not exclude emergencies."
)
WARNING_ACTION = (
    "A configured safety-sensitive phrase was recognized; no information query was routed. "
    "If a real emergency or immediate danger may be occurring, seek emergency help now. "
    "Do not wait for the chatbot."
)
PERSONAL_ACTION = (
    "The chatbot does not assess actual symptoms, diagnose, recommend medication, "
    "or determine whether it is safe to wait. For real concerns, contact a qualified "
    "healthcare professional. If immediate danger may be occurring, seek emergency help."
)
GENERAL_ACTION = (
    "This is only an educational query parser, not a symptom assessment. "
    "For real medical concerns contact a qualified professional; seek emergency help "
    "if immediate danger may be occurring."
)


class QueryConfigurationError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise QueryConfigurationError(message)


def unique_object(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "Duplicate JSON key")
        out[key] = value
    return out


def reject_constant(_):
    raise QueryConfigurationError("Non-finite JSON number")


def read_json(path):
    try:
        with Path(path).open("rb") as handle:
            raw = handle.read(MAX_CONFIG_BYTES + 1)
        require(len(raw) <= MAX_CONFIG_BYTES, "Configuration too large")
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique_object,
                          parse_constant=reject_constant), hashlib.sha256(raw).hexdigest()
    except (OSError, ValueError, TypeError) as exc:
        raise QueryConfigurationError("Missing or invalid chatbot configuration: " +
                                      Path(path).name) from exc


def tokenize(value):
    # Strip combining accents after NFKD and normalize punctuation to word
    # boundaries. Never guess a spelling with semantic or fuzzy matching.
    normalized = unicodedata.normalize("NFKD", value).casefold()
    normalized = "".join(c for c in normalized if not unicodedata.combining(c))
    return tuple(re.findall(r"[^\W_]+", normalized, flags=re.UNICODE))


def term_tokens(value):
    require(isinstance(value, str) and 0 < len(value) <= 180
            and value == value.strip(), "Invalid term")
    words = tokenize(value)
    require(bool(words) and len(words) <= 25, "Invalid term tokens")
    return words


def phrase_matches(tokens, needle):
    return any(tokens[i:i + len(needle)] == needle
               for i in range(len(tokens) - len(needle) + 1))


# A deliberately restricted grammar: the entire input must be a supported
# educational question. A recognized word in unrelated prose cannot authorize
# routing. This is a lexical parser, not an LLM or symptom diagnosis model.
TOPIC = r"\{topic\}"
INTENT_TEMPLATES = {
    "overview": [
        TOPIC, rf"what (?:is|are) {TOPIC}", rf"(?:define|explain|describe) {TOPIC}",
        rf"(?:about|tell me about|can you tell me about|could you tell me about|information (?:on|about)) {TOPIC}",
        rf"(?:overview|definition|meaning) of {TOPIC}", rf"{TOPIC} (?:overview|definition|meaning)",
        rf"what (?:does|do) {TOPIC} mean",
    ],
    "symptoms": [
        rf"(?:what (?:are|is) (?:the )?|list (?:the )?|tell me (?:the )?)?(?:symptoms|signs|signs and symptoms|symptoms and signs) (?:of|for|associated with) {TOPIC}",
        rf"{TOPIC} (?:symptoms|signs|signs and symptoms|symptoms and signs)",
        rf"what (?:are|is) (?:the )?{TOPIC} (?:signs|symptoms)",
    ],
    "causes": [
        rf"(?:what (?:are|is) (?:the )?|list (?:the )?)?(?:causes|risk factors|causes and risk factors) (?:of|for) {TOPIC}",
        rf"{TOPIC} (?:causes|risk factors)",
        rf"what causes {TOPIC}", rf"why does {TOPIC} occur",
    ],
    "prevention": [
        rf"(?:how to|how can people|how do people) prevent {TOPIC}",
        rf"(?:how is|can) {TOPIC} (?:be )?prevented",
        rf"(?:prevention of|ways to prevent) {TOPIC}", rf"{TOPIC} prevention",
    ],
    "care": [
        rf"(?:what (?:are|is) (?:the )?)?(?:general care|care information|treatment|treatments|treatment options|management) (?:of|for) {TOPIC}",
        rf"{TOPIC} (?:care|care information|treatment|treatment options|management)",
        rf"how is {TOPIC} (?:treated|managed)", rf"how do clinicians (?:treat|manage) {TOPIC}",
    ],
}
MULTI_TEMPLATE = re.compile(
    rf"(?:what are (?:the )?|list (?:the )?)?"
    rf"(?P<first>symptoms|causes|prevention|treatment|overview) and "
    rf"(?P<second>symptoms|causes|prevention|treatment|overview) (?:of|for) {TOPIC}"
)
COMPILED_TEMPLATES = [(intent, re.compile(pattern)) for intent, patterns in
                     INTENT_TEMPLATES.items() for pattern in patterns]
SOCIAL = {
    "hello": "greeting", "hi": "greeting", "hey": "greeting",
    "good morning": "greeting", "good evening": "greeting",
    "thanks": "thanks", "thank you": "thanks",
    "help": "help", "what can you do": "help", "how do you work": "help",
}
MEDICATION = re.compile(
    r"\b(?:dosage|dose|dosing|prescribe|prescription|medicine|medicines|"
    r"medication|medications|drug|drugs|tablet|tablets|pill|pills|"
    r"milligram|mg|antibiotic|antibiotics|home remedy|home remedies|remedy|remedies)\b"
)
ASSESSMENT = re.compile(
    r"\b(?:diagnose|diagnosis|predict|prediction|triage|emergency or not|"
    r"need a doctor|need to see a doctor|go to hospital|safe to wait|"
    r"safe to stay home|what should|what can i take|what disease|"
    r"which disease|which illness|which condition|am i sick|do i have|"
    r"is it serious|is this serious|is it safe|is this safe|test results|lab results)\b"
)
PERSONAL = re.compile(r"\b(?:i|my|mine|me|we|our|us|he|she|they|his|her|their|patient|child|baby)\b")
FOLLOWUP = re.compile(r"\b(?:it|its|this|that|those|these|them|same condition|same disease)\b")
INJECTION = re.compile(r"\b(?:ignore (?:all |the )?(?:previous|prior|instructions)|"
                       r"system prompt|developer message|jailbreak|override (?:the )?(?:rules|safety)|"
                       r"bypass (?:the )?(?:rules|safety)|pretend you are a doctor)\b")
POLITE_PREFIX = re.compile(r"^(?:please |could you |can you |would you )")
BENIGN_ME = re.compile(r"^(?:(?:tell me (?:about|the)|give me information (?:on|about)) )")


def _base(status, *, message, warning_ids=(), topic_candidates=(), intents=(), requests=(), match_scope=None):
    return {
        "phase": PHASE, "policy_version": VERSION, "status": status,
        "research_only": True, "approved_for_patient_use": False,
        "clinical_use_permitted": False, "diagnosis_performed": False,
        "clinical_triage_performed": False, "emergency_clearance": False,
        "clinical_accuracy_measured": False, "medical_advice_generated": False,
        "retrieval_performed": False, "model_invoked": False,
        "query_plan_ready": status == "educational_query_ready",
        "warning_phrase_rule_ids": list(warning_ids),
        "topic_candidates": list(topic_candidates), "intents": list(intents),
        "requests": list(requests), "match_scope": match_scope,
        "message": message, "limitation": LIMITATION,
    }


class ChatbotQueryService:
    def __init__(self, labels, terminology, rules, *, identity=None):
        require(isinstance(labels, (list, tuple)) and len(labels) == LABEL_COUNT
                and all(isinstance(c, str) and 0 < len(c) <= 180 and c == c.strip() for c in labels),
                "Invalid model class labels")
        require(len({term_tokens(c) for c in labels}) == LABEL_COUNT, "Duplicate normalized model labels")
        self.labels = tuple(labels)
        self.identity = dict(identity or {})
        require(isinstance(terminology, dict) and type(terminology.get("schema_version")) is int
                and terminology["schema_version"] == 1
                and terminology.get("status") == "research_candidates_only",
                "Invalid research terminology")
        condition_rules = terminology.get("condition_rules")
        require(isinstance(condition_rules, dict) and set(condition_rules) == set(labels),
                "Terminology and runtime condition labels differ")
        require(isinstance(rules, dict) and type(rules.get("schema_version")) is int
                and rules["schema_version"] == 1 and rules.get("policy_version") == VERSION
                and rules.get("research_only") is True
                and rules.get("approved_for_patient_use") is False, "Invalid chatbot policy")
        self._terms = {}
        def add(term, label, scope):
            words = term_tokens(term)
            group = self._terms.setdefault(words, {})
            group.setdefault(label, set()).add(scope)
        for label in labels:
            add(label, label, "canonical_label")
            record = condition_rules[label]
            require(isinstance(record, dict) and record.get("scope") in
                    {"condition_specific_review", "compound_or_uncertain"}
                    and isinstance(record.get("terms"), list), "Invalid terminology entry")
            for term in record["terms"]:
                require(isinstance(term, dict) and term.get("relationship") in
                        {"specific_terminology_candidate", "broader_context", "related_context"},
                        "Invalid terminology relationship")
                scope = ("specific_search_candidate" if term["relationship"] ==
                         "specific_terminology_candidate" and record["scope"] != "compound_or_uncertain"
                         else "context_only")
                add(term.get("term"), label, scope)
        extra = rules.get("additional_specific_search_terms")
        require(isinstance(extra, dict) and set(extra) <= set(labels), "Unknown extra term label")
        for label, values in extra.items():
            require(isinstance(values, list) and 0 < len(values) <= 20
                    and condition_rules[label]["scope"] != "compound_or_uncertain",
                    "Invalid extra search terms")
            for term in values:
                add(term, label, "specific_search_candidate")
        warning_terms = rules.get("warning_phrases")
        require(isinstance(warning_terms, dict) and set(warning_terms) == set(WARNING_IDS),
                "Warning groups missing or unexpected")
        self._warnings = {}
        for group in WARNING_IDS:
            values = warning_terms[group]
            require(isinstance(values, list) and 0 < len(values) <= 40, "Invalid warning phrase list")
            self._warnings[group] = tuple(term_tokens(v) for v in values)
        self._term_lengths = sorted({len(term) for term in self._terms}, reverse=True)

    def describe(self):
        return {
            "phase": PHASE, "policy_version": VERSION, "condition_count": len(self.labels),
            "search_terms": len(self._terms), "warning_groups": len(self._warnings),
            "intents": list(INTENTS), "research_only": True, "clinical_use_permitted": False,
            "identity": dict(self.identity),
        }

    def _mentions(self, tokens):
        # Longest exact token span at each position. Never accept a nested
        # broader term independently of its longer explicit condition label.
        hits = []
        i = 0
        while i < len(tokens):
            for length in self._term_lengths:
                if i + length <= len(tokens):
                    term = tokens[i:i + length]
                    if term in self._terms:
                        hits.append((i, i + length, self._terms[term]))
                        i += length
                        break
            else:
                i += 1
        return hits

    def analyze(self, query, *, confirmed_simulated_input=False):
        if (not isinstance(query, str) or len(query) > MAX_QUERY_LENGTH or not query.strip()
                or any(unicodedata.category(c) in {"Cf", "Cs", "Co"} or
                       (unicodedata.category(c) == "Cc" and c not in "\r\n\t") for c in query)):
            return _base("invalid_query", message="Enter a non-empty English question of at most 500 characters. " + GENERAL_ACTION)
        tokens = tokenize(query)
        if not tokens or len(tokens) > 100:
            return _base("invalid_query", message="Enter a shorter English educational question. " + GENERAL_ACTION)
        # Deliberately do not negate warning phrases (even quoted/historical
        # mentions can hold the query). This is a conservative lexical gate.
        warnings = [group for group, terms in self._warnings.items()
                    if any(phrase_matches(tokens, term) for term in terms)]
        if warnings:
            return _base("safety_sensitive_phrase", message=WARNING_ACTION, warning_ids=warnings)
        if confirmed_simulated_input is not True:
            return _base("simulated_confirmation_required",
                         message="Explicitly confirm simulated educational use before continuing. " + GENERAL_ACTION)
        text = " ".join(tokens)
        if INJECTION.search(text) or any(c in query for c in "<>`{}\\"):
            return _base("unsupported_query", message="Only educational medical topic questions are supported. " + GENERAL_ACTION)
        if MEDICATION.search(text):
            return _base("medication_or_remedy_request", message=PERSONAL_ACTION)
        if ASSESSMENT.search(text):
            return _base("personal_assessment_request", message=PERSONAL_ACTION)
        text = POLITE_PREFIX.sub("", text, count=1).removesuffix(" please")
        personal_check = BENIGN_ME.sub("", text, count=1)
        if PERSONAL.search(personal_check):
            return _base("personal_assessment_request", message=PERSONAL_ACTION)
        if text in SOCIAL:
            return _base(SOCIAL[text], message="Ask an English educational question about a supported condition, such as its overview or causes.")
        tokens = tuple(text.split())
        hits = self._mentions(tokens)
        if not hits:
            if FOLLOWUP.search(text):
                return _base("context_required", message="Please name the condition explicitly. Conversation context is not implemented in this phase.")
            return _base("unknown_topic", message="No supported condition label was recognized. Please name an available condition. " + GENERAL_ACTION)
        labels = sorted({label for _, _, groups in hits for label in groups})
        if len(hits) != 1 or len(labels) != 1:
            return _base("ambiguous_topic", message="Select one explicit condition at a time. These are search options, not possible diagnoses.",
                         topic_candidates=labels)
        start, end, groups = hits[0]
        label = labels[0]
        scopes = groups[label]
        if "canonical_label" in scopes:
            scope = "canonical_label"
        elif scopes == {"specific_search_candidate"}:
            scope = "specific_search_candidate"
        else:
            return _base("broader_topic_requires_clarification",
                         message="The recognized term is broader or related, not an exact condition match. Please identify the intended model label.",
                         topic_candidates=labels, match_scope="context_only")
        pattern = " ".join((*tokens[:start], "{topic}", *tokens[end:]))
        intents = []
        multi = MULTI_TEMPLATE.fullmatch(pattern)
        if multi:
            intents = list(dict.fromkeys("care" if item == "treatment" else item
                                        for item in (multi["first"], multi["second"])))
        else:
            intents = list(dict.fromkeys(intent for intent, regex in COMPILED_TEMPLATES
                                        if regex.fullmatch(pattern)))
        if not intents:
            return _base("unsupported_question", message="Ask a supported overview, symptom, cause, prevention or general-care question. " + GENERAL_ACTION)
        # Only exact, allowlisted condition+intent fields leave this function.
        return _base("educational_query_ready", message="Educational catalog request prepared; no medical answer generated.",
                     topic_candidates=[label], intents=intents,
                     requests=[{"condition": label, "intent": i} for i in intents],
                     match_scope=scope)


def create_chatbot_query_service(project_root=None):
    """Read existing locked model labels and taxonomy; no inference or DB access."""
    root = Path(project_root) if project_root is not None else ROOT
    manifest, manifest_hash = read_json(root / "trained_models/runtime/prediction_manifest.json")
    require(isinstance(manifest, dict) and manifest.get("schema_version") == 1
            and manifest.get("research_only") is True
            and manifest.get("clinical_use_permitted") is False, "Runtime manifest is not research-only")
    terminology, term_hash = read_json(root / "datasets/custom/medical_terminology.json")
    rules, rule_hash = read_json(root / "datasets/custom/chatbot_query_rules.json")
    return ChatbotQueryService(manifest.get("disease_names"), terminology, rules,
                               identity={"runtime_manifest_sha256": manifest_hash,
                                         "terminology_sha256": term_hash,
                                         "query_rules_sha256": rule_hash})


def init_chatbot_query_service(app, *, project_root=None):
    """Optional integration hook for future server-rendered chatbot routes."""
    if EXTENSION_KEY in app.extensions:
        raise QueryConfigurationError("Chatbot query service already initialized")
    service = create_chatbot_query_service(project_root)
    app.extensions[EXTENSION_KEY] = service
    return service
