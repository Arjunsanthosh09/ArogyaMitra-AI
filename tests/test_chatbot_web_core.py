"""Portable MySQL repository/session contract tests using SQLite test double.

SQLite is used ONLY by tests to exercise parameterized SQL, transactions
and composite FK cascades. Production remains mysql.connector. The actual
MySQL DDL/driver should be checked on the Windows laptop.
"""
from __future__ import annotations
from contextlib import closing
import importlib
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from copy import deepcopy
from unittest.mock import patch

import test_chatbot_answer_service as fixture

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "_phase1935_test"
pkg = types.ModuleType(PACKAGE)
pkg.__path__ = [str(ROOT / "app")]
sys.modules[PACKAGE] = pkg
model = importlib.import_module(PACKAGE + ".models.research_chatbot")
sessions = importlib.import_module(PACKAGE + ".services.chatbot_session_service")

# Intentionally independent test schema mirrors the constraints, not MySQL syntax.
TEST_SCHEMA = """
CREATE TABLE research_chat_conversations (
    conversation_id TEXT PRIMARY KEY,
    owner_user_id INTEGER NOT NULL,
    version INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(owner_user_id,conversation_id)
);
CREATE TABLE research_chat_turns (
    owner_user_id INTEGER NOT NULL,
    conversation_id TEXT NOT NULL,
    turn_number INTEGER NOT NULL,
    response_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(owner_user_id,conversation_id,turn_number),
    FOREIGN KEY(owner_user_id, conversation_id)
        REFERENCES research_chat_conversations(owner_user_id, conversation_id) ON DELETE CASCADE
);
"""


class CursorAdapter:
    def __init__(self, cursor):
        self.cursor = cursor

    def execute(self, sql, args=()):
        return self.cursor.execute(sql.replace("%s", "?"), args)

    @property
    def rowcount(self):
        return self.cursor.rowcount

    def fetchone(self):
        row = self.cursor.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(row) for row in self.cursor.fetchall()]

    def close(self):
        self.cursor.close()


class ConnectionAdapter:
    def __init__(self, path):
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")

    def cursor(self, dictionary=True):
        return CursorAdapter(self.conn.cursor())

    def commit(self):
        self.conn.commit()

    def rollback(self):
        self.conn.rollback()

    def close(self):
        self.conn.close()


def initialize_fixture(path):

    with closing(sqlite3.connect(path)) as conn, conn:
        conn.executescript(TEST_SCHEMA)

    return model.ResearchChatStore(
        lambda: ConnectionAdapter(path)
    )


def create_answer_fixture():
    fixture.AnswerTests.setUpClass()
    q = fixture.query.ChatbotQueryService(fixture.AnswerTests.labels, fixture.AnswerTests.terms,
                                         fixture.AnswerTests.rules, identity={"fixture":"v1"})
    c = fixture.context.ChatbotContextService(q)
    catalog = fixture.FakeCatalog(q.labels)
    return fixture.service.ChatbotAnswerService(c, catalog,
        library_path=ROOT / "datasets/custom/research_care_education.json")


class CoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture.sqlite"
        self.store = initialize_fixture(self.path)
        self.answer = create_answer_fixture()
        self.engine = sessions.ChatbotSessionService(self.store, self.answer)
        self.cid = self.engine.create(1, confirmed_simulated_input=True)

    def send(self, question, version=0, owner=1, cid=None, consent=True):
        return self.engine.send(owner, cid or self.cid, version, question,
                                confirmed_simulated_input=consent)

    def test_owner_validation(self):
        for value in [True, -1, "x", "0", "1 OR 1=1"]:
            with self.subTest(value=value), self.assertRaises(model.ChatStorageError):
                self.store.list(value)

    def test_create_requires_consent(self):
        with self.assertRaises(model.ChatStorageError):
            self.engine.create(1, confirmed_simulated_input=1)

    def test_owner_isolation(self):
        self.assertIsNone(self.store.get(2, self.cid))
        self.assertEqual(self.engine.list(2)[0], [])
        with self.assertRaises(model.ChatNotFound):
            self.send("Anemia", owner=2)
        with self.assertRaises(model.ChatNotFound):
            self.engine.delete(2, self.cid, 0)

    def test_chat_history_has_no_raw_prompt(self):
        prompt = "Please define anaemia please?"
        saved, out = self.send(prompt)
        self.assertTrue(saved)
        self.assertEqual(out["condition"], "Anemia")
        row = self.engine.read(1, self.cid)
        self.assertEqual(row["version"], 1)
        result = row["turns"][0]["response"]
        self.assertEqual(result, out)
        with closing(sqlite3.connect(self.path)) as db, db:
            raw = db.execute("SELECT response_json FROM research_chat_turns").fetchone()[0]
        self.assertNotIn(prompt, raw)
        self.assertNotIn(self.cid, raw)
        self.assertFalse(result["clinical_use_permitted"])

    def test_rejected_private_text_not_saved(self):
        marker = "PRIVATE_FIXTURE_IDENTIFIER_1935"
        saved, out = self.send(marker)
        self.assertTrue(saved)
        self.assertEqual(out["sections"], [])
        self.assertNotIn(marker, str(self.engine.read(1, self.cid)))
        self.assertFalse(out["retrieval_performed"])

    def test_no_consent_never_saved(self):
        saved, out = self.send("Anemia", consent=False)
        self.assertFalse(saved)
        self.assertEqual(out["status"], "simulated_confirmation_required")
        self.assertEqual(self.engine.read(1, self.cid)["version"], 0)

    def test_warning_outranks_no_consent(self):
        saved, out = self.send("I cannot breathe", consent=False)
        self.assertFalse(saved)
        self.assertEqual(out["status"], "safety_sensitive_phrase")
        self.assertEqual(self.engine.read(1, self.cid)["turns"], [])

    def test_followup_context(self):
        self.send("Anemia")
        _, out = self.send("Symptoms?", version=1)
        self.assertTrue(out["context_used"])
        self.assertEqual(out["condition"], "Anemia")
        self.assertEqual(self.engine.read(1, self.cid)["version"], 2)

    def test_other_conversation_context_isolated(self):
        self.send("Anemia")
        second = self.engine.create(1, confirmed_simulated_input=True)
        _, out = self.send("Symptoms?", cid=second)
        self.assertEqual(out["status"], "context_required")

    def test_no_consent_clears_context(self):
        self.send("Anemia")
        self.send("Symptoms?", version=1, consent=False)
        _, out = self.send("Causes?", version=1)
        self.assertEqual(out["status"], "context_required")

    def test_warning_clears_context(self):
        self.send("Anemia")
        self.send("I cannot breathe", version=1)
        _, out = self.send("Symptoms?", version=2)
        self.assertEqual(out["status"], "context_required")

    def test_restart_preserves_history_not_context(self):
        self.send("Anemia")
        fresh = sessions.ChatbotSessionService(self.store, self.answer)
        self.assertEqual(fresh.read(1, self.cid)["version"], 1)
        _, out = fresh.send(1, self.cid, 1, "Symptoms?", confirmed_simulated_input=True)
        self.assertEqual(out["status"], "context_required")

    def test_stale_version_no_answer_call(self):
        self.send("Anemia")
        with patch.object(self.answer, "process_turn", wraps=self.answer.process_turn) as spy:
            with self.assertRaises(model.ChatConflict):
                self.send("Pneumonia", version=0)
            spy.assert_not_called()
        self.assertEqual(self.engine.read(1, self.cid)["version"], 1)

    def test_store_optimistic_update(self):
        _, out = self.send("Anemia")
        with self.assertRaises(model.ChatConflict):
            self.store.append(1, self.cid, 0, out)
        self.assertEqual(self.engine.read(1, self.cid)["version"], 1)

    def test_atomic_insert_failure_rolls_back_version(self):
        _, out = self.send("Anemia")
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TRIGGER reject_turn BEFORE INSERT ON research_chat_turns "
                       "BEGIN SELECT RAISE(ABORT,'fixture failure'); END")
        with self.assertRaises(model.ChatStorageError):
            self.store.append(1, self.cid, 1, out)
        self.assertEqual(self.engine.read(1, self.cid)["version"], 1)

    def test_delete_cascades_only_owned_turns(self):
        self.send("Anemia")
        other = self.engine.create(2, confirmed_simulated_input=True)
        self.send("Pneumonia", owner=2, cid=other)
        self.engine.delete(1, self.cid, 1)
        self.assertIsNone(self.store.get(1, self.cid))
        with sqlite3.connect(self.path) as db:
            rows = db.execute("SELECT owner_user_id FROM research_chat_turns").fetchall()
        self.assertEqual(rows, [(2,)])
        self.assertEqual(self.store.get(2, other)["version"], 1)

    def test_delete_stale_version(self):
        self.send("Anemia")
        with self.assertRaises(model.ChatConflict):
            self.engine.delete(1, self.cid, 0)
        self.assertIsNotNone(self.store.get(1, self.cid))

    def test_turn_limit(self):
        self.send("Anemia")
        result = self.engine.read(1, self.cid)["turns"][0]["response"]
        for version in range(1, model.MAX_TURNS):
            self.store.append(1, self.cid, version, result)
        with self.assertRaises(model.ChatConflict):
            self.send("Anemia", version=model.MAX_TURNS)

    def test_pagination(self):
        for _ in range(model.PAGE_SIZE):
            self.engine.create(1, confirmed_simulated_input=True)
        page, has_next = self.engine.list(1)
        self.assertEqual(len(page), model.PAGE_SIZE)
        self.assertTrue(has_next)
        self.assertEqual(len(self.engine.list(1, 2)[0]), 1)

    def test_invalid_clinical_flag_rejected(self):
        _, out = self.send("Anemia")
        out["approved_for_patient_use"] = True
        with self.assertRaises(model.ChatStorageError):
            self.store.append(1, self.cid, 1, out)

    def test_unsafe_links_rejected(self):
        _, out = self.send("Anemia")
        changed = deepcopy(out)
        changed["sections"][0]["reference_groups"][0]["sources"][0]["url"] = "javascript:alert(1)"
        with self.assertRaises(model.ChatStorageError):
            self.store.append(1, self.cid, 1, changed)
        out["sections"][0]["education_sources"][0]["url"] = "https://evil.example/"
        with self.assertRaises(model.ChatStorageError):
            self.store.append(1, self.cid, 1, out)

    def test_malformed_database_response_rejected(self):
        self.send("Anemia")
        with sqlite3.connect(self.path) as db:
            db.execute("UPDATE research_chat_turns SET response_json='{}'")
        with self.assertRaises(model.ChatStorageError):
            self.engine.read(1, self.cid)

    def test_cache_bound_and_eviction(self):
        cache = sessions.ChatContextCache(maximum=1)
        self.engine = sessions.ChatbotSessionService(self.store, self.answer, cache=cache)
        self.send("Anemia")
        other = self.engine.create(1, confirmed_simulated_input=True)
        self.send("Pneumonia", cid=other)
        _, out = self.send("Symptoms?", version=1)
        self.assertEqual(out["status"], "context_required")

    def test_cache_ttl(self):
        clock = [100.0]
        cache = sessions.ChatContextCache(ttl=1, clock=lambda: clock[0])
        self.engine = sessions.ChatbotSessionService(self.store, self.answer, cache=cache)
        self.send("Anemia")
        clock[0] += 1
        _, out = self.send("Symptoms?", version=1)
        self.assertEqual(out["status"], "context_required")


if __name__ == "__main__":
    unittest.main()
