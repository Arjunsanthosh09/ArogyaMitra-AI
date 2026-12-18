"""Phase 19.3.5 owner-scoped MySQL research chat storage.

No separate raw-question field, client context, model score or medical
record is persisted. Legacy educational projections and explicitly consented
cloud-generated text are supported. Generated text may reflect the question.
The caller must authenticate the owner.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import re
import secrets
from urllib.parse import urlsplit

from rag.offline_catalog import INTENTS, SCOPES, medline_url

MAX_TURNS = 30
PAGE_SIZE = 20
MAX_RESPONSE_BYTES = 300_000
ID_PATTERN = re.compile(r"[0-9a-f]{32}")
DIGEST = re.compile(r"[0-9a-f]{64}")
FALSE_FLAGS = (
    "approved_for_patient_use", "clinical_use_permitted",
    "clinical_accuracy_measured", "clinical_care_content_approved",
    "clinical_triage_performed", "diagnosis_performed", "emergency_clearance",
    "medical_advice_generated", "model_invoked", "raw_query_saved",
)
ANSWER_STATUSES = {"educational_answer_ready", "partial_educational_answer",
                   "research_references_ready", "insufficient_information"}
BLOCK_STATUSES = {
    "safety_sensitive_phrase", "medication_or_remedy_request",
    "personal_assessment_request", "simulated_confirmation_required", "invalid_query",
    "unsupported_query", "unknown_topic", "ambiguous_topic", "unsupported_question",
    "broader_topic_requires_clarification", "context_required", "context_reset",
    "context_invalid", "context_service_stale", "invalid_query_plan",
    "greeting", "thanks", "help", "knowledge_unavailable",
}
OUTPUT_KEYS = {"phase", "answer_version", "status", "message", "context_resolution",
    "context_used", "condition", "sections", "catalog_build_id", "education_library_sha256",
    "retrieval_performed", "answer_available", "research_only", "treatment_recommendations",
    "limitation", *FALSE_FLAGS}
SECTION_KEYS = {"intent", "title", "status", "message", "paragraphs", "education_scope",
                "education_sources", "source_checked_on", "catalog_status", "reference_groups"}
CATALOG_STATES = {"reviewed_specific_research_sources_found", "pending_specific_sources_for_review",
                  "broader_context_sources_only", "insufficient_research_sources"}
# Preserve the exact scope labels. Historical links are never upgraded to approved care.
SCOPE_LABELS = {
    "reviewed-specific": "Specific mapping accepted for research only",
    "reviewed-context": "Broader context accepted for research only",
    "specific-candidates": "Specific mapping candidate — pending review",
    "context-candidates": "Broader context candidate — pending review",
}
SAFE_HOSTS = {"medlineplus.gov", "www.cdc.gov", "www.who.int"}


class ChatStorageError(RuntimeError):
    pass


class ChatConflict(ChatStorageError):
    pass


class ChatNotFound(ChatStorageError):
    pass


def require(ok):
    if not ok:
        raise ChatStorageError("Invalid research chat data.")


def owner_id(value):
    require(type(value) in (str, int) and re.fullmatch(r"[0-9]{1,20}", str(value)) is not None)
    n = int(value)
    require(0 < n <= 2**64 - 1)
    return n


def conversation_id(value):
    require(isinstance(value, str) and ID_PATTERN.fullmatch(value) is not None)
    return value


def version_number(value):
    require(type(value) is int and 0 <= value <= MAX_TURNS)
    return value


def text(value, limit=2000):
    return isinstance(value, str) and 0 < len(value) <= limit and not any(
        ord(c) < 32 and c not in "\n\t" for c in value)


def safe_education_url(value):
    if not text(value, 500) or any(c.isspace() for c in value):
        return False
    try:
        url = urlsplit(value)
        return (url.scheme == "https" and url.netloc in SAFE_HOSTS and url.path.startswith("/")
                and not url.query and not url.fragment and not url.username and not url.password)
    except ValueError:
        return False


def validate_response(value):
    """Strict storage/display boundary for trusted server-generated output.

    Reject invalid schema, unsupported links and unexpected clinical flags.
    This is structural validation, not clinical review or a guarantee that
    arbitrary text is safe. Only the answer service may supply this object.
    """
    # Phase 19.3.6 is a separate, explicitly model-generated record schema.
    # Legacy Phase 19.3.3 history remains compatible.
    if isinstance(value, dict) and value.get("phase") == "19.3.6":
        from ..services.groq_service import validate_cloud_response
        try:
            return validate_cloud_response(value)
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ChatStorageError("Invalid cloud chat response.") from exc
    require(isinstance(value, dict) and set(value) == OUTPUT_KEYS)
    require(value["phase"] == "19.3.3" and value["answer_version"] == "19.3.3-v1"
            and value["research_only"] is True and all(value[k] is False for k in FALSE_FLAGS)
            and value["treatment_recommendations"] == []
            and value["status"] in ANSWER_STATUSES | BLOCK_STATUSES
            and text(value["message"]) and text(value["limitation"])
            and (value["context_resolution"] is None or text(value["context_resolution"], 80))
            and type(value["context_used"]) is bool and type(value["retrieval_performed"]) is bool
            and type(value["answer_available"]) is bool and isinstance(value["sections"], list))
    if value["status"] in BLOCK_STATUSES:
        require(value["condition"] is None and value["sections"] == []
                and value["catalog_build_id"] is None and value["education_library_sha256"] is None
                and value["retrieval_performed"] is False and value["answer_available"] is False
                and value["context_used"] is False)
        return value
    require(text(value["condition"], 180) and text(value["catalog_build_id"], 120)
            and isinstance(value["education_library_sha256"], str)
            and DIGEST.fullmatch(value["education_library_sha256"]) is not None
            and value["retrieval_performed"] is True and 1 <= len(value["sections"]) <= 2)
    seen, statuses = set(), set()
    for s in value["sections"]:
        require(isinstance(s, dict) and set(s) == SECTION_KEYS
                and isinstance(s["intent"], str) and s["intent"] in INTENTS and s["intent"] not in seen
                and text(s["title"], 100) and text(s["message"]) and s["catalog_status"] in CATALOG_STATES
                and s["status"] in {"curated_education", "reference_only", "insufficient_information"}
                and isinstance(s["paragraphs"], list) and len(s["paragraphs"]) <= 8
                and all(text(p, 2000) for p in s["paragraphs"])
                and isinstance(s["education_sources"], list) and len(s["education_sources"]) <= 5
                and isinstance(s["reference_groups"], list) and len(s["reference_groups"]) <= 4)
        seen.add(s["intent"])
        statuses.add(s["status"])
        if s["status"] == "curated_education":
            require(s["intent"] in {"overview", "care", "prevention"}
                    and bool(s["paragraphs"]) and bool(s["education_sources"])
                    and s["education_scope"] in {"specific", "broader_background"}
                    and text(s["source_checked_on"], 100))
        else:
            require(s["paragraphs"] == [] and s["education_sources"] == []
                    and s["education_scope"] is None and s["source_checked_on"] is None)
        for src in s["education_sources"]:
            require(isinstance(src, dict) and set(src) == {"title", "url", "publisher"}
                    and text(src["title"]) and text(src["publisher"]) and safe_education_url(src["url"]))
        scopes = set()
        for group in s["reference_groups"]:
            require(isinstance(group, dict) and set(group) == {"scope", "label", "sources"}
                    and isinstance(group["scope"], str) and group["scope"] in SCOPES
                    and group["scope"] not in scopes and group["label"] == SCOPE_LABELS[group["scope"]]
                    and isinstance(group["sources"], list) and 1 <= len(group["sources"]) <= 10)
            scopes.add(group["scope"])
            for src in group["sources"]:
                require(isinstance(src, dict) and set(src) == {"title", "url", "attribution",
                            "snapshot_date", "headings", "section_status"}
                        and text(src["title"], 1024) and medline_url(src["url"])
                        and src["attribution"] == "Source: MedlinePlus, National Library of Medicine"
                        and text(src["snapshot_date"], 100)
                        and isinstance(src["headings"], list) and len(src["headings"]) <= 100
                        and all(text(h, 1024) for h in src["headings"])
                        and src["section_status"] in {"explicit_heading_navigation_match",
                                                     "no_matching_explicit_heading_in_retrieved_passages"})
        catalog_status = ("reviewed_specific_research_sources_found" if "reviewed-specific" in scopes else
                          "pending_specific_sources_for_review" if "specific-candidates" in scopes else
                          "broader_context_sources_only" if scopes else "insufficient_research_sources")
        require(s["catalog_status"] == catalog_status)
        if s["status"] != "curated_education":
            require(s["status"] == ("reference_only" if scopes else "insufficient_information"))
    status = ("educational_answer_ready" if statuses == {"curated_education"} else
              "partial_educational_answer" if "curated_education" in statuses else
              "research_references_ready" if "reference_only" in statuses else "insufficient_information")
    require(value["status"] == status and value["answer_available"] is ("curated_education" in statuses))
    return value


def encode_response(value):
    try:
        validated = validate_response(value)
        raw = json.dumps(validated, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        require(len(raw.encode("utf-8")) <= MAX_RESPONSE_BYTES)
        return raw
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ChatStorageError("Invalid research chat response.") from exc


def decode_response(raw):
    try:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        require(isinstance(raw, str) and len(raw.encode("utf-8")) <= MAX_RESPONSE_BYTES)
        return validate_response(json.loads(raw))
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError) as exc:
        raise ChatStorageError("Invalid stored research chat response.") from exc


class ResearchChatStore:
    def __init__(self, connection_factory=None):
        self.connection_factory = connection_factory or self._connect

    @staticmethod
    def _connect():
        # Reuse the existing Phase 17 database configuration; lazy import.
        from flask import current_app
        from .research_assessment import connection_settings
        import mysql.connector
        settings = connection_settings(current_app.config)
        settings["autocommit"] = False
        return mysql.connector.connect(**settings)

    @contextmanager
    def _cursor(self, *, write=False):
        conn = cur = None
        try:
            conn = self.connection_factory()
            cur = conn.cursor(dictionary=True)
            yield cur
            if write:
                conn.commit()
        except ChatStorageError:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise
        except Exception as exc:
            if conn is not None:
                try:
                    conn.rollback()
                except Exception:
                    pass
            raise ChatStorageError("Research chat storage is unavailable.") from exc
        finally:
            if cur is not None:
                try:
                    cur.close()
                except Exception:
                    pass
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def create(self, owner):
        owner = owner_id(owner)
        cid = secrets.token_hex(16)
        with self._cursor(write=True) as cur:
            cur.execute("INSERT INTO research_chat_conversations (owner_user_id,conversation_id,version) "
                        "VALUES (%s,%s,0)", (owner, cid))
        return cid

    def list(self, owner, page=1):
        owner = owner_id(owner)
        require(type(page) is int and 1 <= page <= 10000)
        with self._cursor() as cur:
            cur.execute("SELECT conversation_id,version,created_at,updated_at FROM research_chat_conversations "
                        "WHERE owner_user_id=%s ORDER BY updated_at DESC,conversation_id DESC "
                        "LIMIT %s OFFSET %s", (owner, PAGE_SIZE+1, (page-1)*PAGE_SIZE))
            rows = cur.fetchall()
        return rows[:PAGE_SIZE], len(rows) > PAGE_SIZE

    def get(self, owner, cid):
        owner, cid = owner_id(owner), conversation_id(cid)
        with self._cursor() as cur:
            cur.execute("SELECT conversation_id,version,created_at,updated_at FROM research_chat_conversations "
                        "WHERE owner_user_id=%s AND conversation_id=%s", (owner, cid))
            row = cur.fetchone()
            if row is None:
                return None
            version_number(row["version"])
            cur.execute("SELECT turn_number,response_json,created_at FROM research_chat_turns "
                        "WHERE owner_user_id=%s AND conversation_id=%s ORDER BY turn_number LIMIT %s",
                        (owner, cid, MAX_TURNS+1))
            turns = cur.fetchall()
        if [r["turn_number"] for r in turns] != list(range(1, row["version"]+1)):
            raise ChatConflict("Conversation was changed. Reload it.")
        row["turns"] = [dict(turn_number=t["turn_number"], created_at=t["created_at"],
                              response=decode_response(t["response_json"])) for t in turns]
        return row

    def append(self, owner, cid, version, response):
        owner, cid, version = owner_id(owner), conversation_id(cid), version_number(version)
        if version >= MAX_TURNS:
            raise ChatConflict("Conversation turn limit reached.")
        raw = encode_response(response)
        with self._cursor(write=True) as cur:
            # Compare-and-swap before insert. Both operations commit or roll back together.
            cur.execute("UPDATE research_chat_conversations SET version=version+1,updated_at=CURRENT_TIMESTAMP "
                        "WHERE owner_user_id=%s AND conversation_id=%s AND version=%s",
                        (owner, cid, version))
            if cur.rowcount != 1:
                raise ChatConflict("Conversation was changed or removed.")
            cur.execute("INSERT INTO research_chat_turns (owner_user_id,conversation_id,turn_number,response_json) "
                        "VALUES (%s,%s,%s,%s)", (owner, cid, version+1, raw))
        return version+1

    def delete(self, owner, cid, version):
        owner, cid, version = owner_id(owner), conversation_id(cid), version_number(version)
        with self._cursor(write=True) as cur:
            cur.execute("DELETE FROM research_chat_conversations WHERE owner_user_id=%s "
                        "AND conversation_id=%s AND version=%s", (owner, cid, version))
            if cur.rowcount != 1:
                raise ChatConflict("Conversation was changed or removed.")
            # The composite FK cascade removes only this owner's turn rows.
