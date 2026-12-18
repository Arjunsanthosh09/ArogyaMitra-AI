"""Phase 19.3.5 orchestration: private history and short-lived topic context.

MySQL stores offline responses and explicitly consented cloud-generated
educational responses. No separate raw-question field is stored; generated
text may reflect the question. Context stays in bounded process memory and
is keyed by owner, chat and committed version. Restart resets context.
"""
from __future__ import annotations

from collections import OrderedDict
from threading import RLock
import time

from ..models.research_chatbot import (ChatConflict, ChatNotFound, ChatStorageError,
    MAX_TURNS, owner_id, conversation_id, version_number, validate_response)
from .groq_service import CLOUD_ELIGIBLE, QUERY_ALLOWED, cloud_allowed
from .chatbot_context_service import normalize_followup, followup_intents


class ChatContextCache:
    def __init__(self, *, maximum=256, ttl=900, clock=time.monotonic):
        if type(maximum) is not int or not 1 <= maximum <= 4096 or type(ttl) is not int or not 1 <= ttl <= 3600:
            raise ValueError("Invalid context cache limits")
        self.maximum, self.ttl, self.clock = maximum, ttl, clock
        self._items = OrderedDict()
        self._lock = RLock()

    def _prune(self, now):
        for k, (_, deadline, _) in list(self._items.items()):
            if deadline <= now:
                del self._items[k]

    def get(self, key, version):
        with self._lock:
            now = self.clock()
            self._prune(now)
            item = self._items.get(key)
            if item is None or item[0] != version:
                return None
            self._items.move_to_end(key)
            return item[2]

    def put(self, key, version, state):
        with self._lock:
            now = self.clock()
            self._prune(now)
            old = self._items.get(key)
            if old is not None and old[0] > version:
                return
            if state is None or getattr(state, "active_condition", True) is None:
                self._items.pop(key, None)
                return
            self._items[key] = (version, now+self.ttl, state)
            self._items.move_to_end(key)
            while len(self._items) > self.maximum:
                self._items.popitem(last=False)

    def clear(self, key, *, through_version=None):
        with self._lock:
            old = self._items.get(key)
            if old is not None and (through_version is None or old[0] <= through_version):
                self._items.pop(key, None)


class ChatbotSessionService:
    def __init__(self, store, answer_service, *, cache=None, cloud=None):
        meta = answer_service.describe()
        if (meta.get("phase") != "19.3.3" or meta.get("answer_version") != "19.3.3-v1"
                or meta.get("research_only") is not True
                or meta.get("clinical_use_permitted") is not False
                or meta.get("approved_for_patient_use") is not False):
            raise ChatStorageError("Incompatible research chatbot answer service.")
        self.store, self.answer = store, answer_service
        self.cache = cache if cache is not None else ChatContextCache()
        self.cloud = cloud
        # The last explicit cloud question stays in process memory for
        # follow-ups; never written as a raw-question field in MySQL.
        self.cloud_cache = ChatContextCache()

    def list(self, owner, page=1):
        return self.store.list(owner_id(owner), page)

    def create(self, owner, *, confirmed_simulated_input=False):
        if confirmed_simulated_input is not True:
            raise ChatStorageError("Explicit simulated educational confirmation required.")
        return self.store.create(owner_id(owner))

    def read(self, owner, cid):
        owner, cid = owner_id(owner), conversation_id(cid)
        row = self.store.get(owner, cid)
        if row is None:
            raise ChatNotFound("Conversation not found.")
        return row

    def _checked(self, owner, cid, expected_version):
        checked = self.read(owner, cid)
        if checked["version"] != version_number(expected_version):
            raise ChatConflict("Conversation was changed. Reload it.")
        return checked

    def send(self, owner, cid, version, question, *, confirmed_simulated_input=False, cloud_consent=False):
        """Process after owner/version check. Return (saved, safe response).

        Missing consent still passes the lexical hold gate, but is never
        saved. A rejected consent clears current cached topic. A conflicting
        POST cannot commit or overwrite another tab's context.
        """
        owner, cid, version = owner_id(owner), conversation_id(cid), version_number(version)
        self._checked(owner, cid, version)
        key = (owner, cid)
        context = self.cache.get(key, version)
        if context is None:
            context = self.answer.new_context(cid)
        if version >= MAX_TURNS and confirmed_simulated_input is True:
            raise ChatConflict("Conversation turn limit reached. Start a new conversation.")
        # Oversized input is rejected by the existing parser without persistence of input.
        # Do not log or forward question to MySQL, cookies, or analytics.
        result, updated = self.answer.process_turn(question, context,
            conversation_id=cid, confirmed_simulated_input=confirmed_simulated_input is True)
        validate_response(result)
        if updated.conversation_id != cid:
            raise ChatStorageError("Inconsistent research chat context.")
        if confirmed_simulated_input is not True:
            self.cache.clear(key, through_version=version)
            self.cloud_cache.clear(key, through_version=version)
            if result["retrieval_performed"] or result["sections"]:
                raise ChatStorageError("Unexpected unconfirmed research response.")
            return False, result
        if result["retrieval_performed"]:
            if result["condition"] not in self.answer.labels or updated.active_condition != result["condition"]:
                raise ChatStorageError("Inconsistent research chat answer.")
        # Preserve the original block statuses. Unknown topic is NOT itself
        # a safety rejection. Analyze again independently before any upload,
        # and never treat consent or a negative lexical match as clearance.
        if (self.cloud is not None and cloud_consent is True
                and result["status"] in CLOUD_ELIGIBLE and cloud_allowed(question)):
            plan = self.answer.context_service.query_service.analyze(
                question, confirmed_simulated_input=True)
            if plan["status"] in QUERY_ALLOWED and not plan["warning_phrase_rule_ids"]:
                previous = self.cloud_cache.get(key, version)
                followup = (plan["status"] == "context_required" or
                            bool(followup_intents(normalize_followup(question))))
                topic = previous if followup else None
                if followup and topic is None and context.active_condition:
                    topic = context.active_condition
                # Without a preceding topic, let the original service ask
                # for clarification. No guessed topic or stale context.
                if not followup or topic is not None:
                    generated = self.cloud.generate(question, topic=topic, consent=True)
                    if generated is not None:
                        validate_response(generated)
                        committed = self.store.append(owner, cid, version, generated)
                        self.cache.clear(key, through_version=version)
                        self.cloud_cache.put(key, committed, topic if followup else question)
                        return True, generated
        committed = self.store.append(owner, cid, version, result)
        self.cache.put(key, committed, updated)
        self.cloud_cache.clear(key, through_version=committed)
        return True, result

    def delete(self, owner, cid, version):
        owner, cid, version = owner_id(owner), conversation_id(cid), version_number(version)
        self._checked(owner, cid, version)
        self.store.delete(owner, cid, version)
        self.cache.clear((owner, cid))
        self.cloud_cache.clear((owner, cid))
