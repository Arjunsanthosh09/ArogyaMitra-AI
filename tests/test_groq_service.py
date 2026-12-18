"""Synthetic fixtures; no actual API key, network, patient input, or production DB."""
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PKG = "_phase1936_test_services"
pkg = types.ModuleType(PKG)
pkg.__path__ = [str(ROOT / "app/services")]
sys.modules[PKG] = pkg
groq = importlib.import_module(PKG + ".groq_service")
corpus = importlib.import_module(PKG + ".chatbot_corpus_search")


def document(title, body, url="https://medlineplus.gov/kneeinjuriesanddisorders.html"):
    return dict(title=title, text=body, url=url, source="medlineplus",
                language="English", eligible_for_research_index=True,
                approved_for_patient_use=False, aliases=[])


def fixture_corpus():
    return corpus.CorpusSearch([
        document("Knee Injuries and Disorders", "Fixture excerpt about ACL injury and knee function."),
        document("Anemia", "Fixture excerpt about anemia.", "https://medlineplus.gov/anemia.html"),
        *[document("Fixture Topic "+str(i), "Fixture unrelated content.",
                   "https://medlineplus.gov/fixture"+str(i)+".html") for i in range(15)],
    ])


class FakeClient:
    def __init__(self):
        self.calls = []
        self.raw = json.dumps(dict(status="answered", answer="Synthetic educational answer.", source_ids=[1]))
        self.finish = "stop"
        self.fail = False
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("Synthetic API failure with private request details.")
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason=self.finish,
                               message=SimpleNamespace(content=self.raw))])


class GroqTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient()
        self.engine = groq.GroqEducationService(self.client, "fixture-model", fixture_corpus())

    def ask(self, query="What is an ACL injury?", **kwargs):
        return self.engine.generate(query, consent=True, **kwargs)

    def test_open_topic_retrieval(self):
        result = self.ask()
        self.assertEqual(result["phase"], "19.3.6")
        self.assertEqual(result["sources"][0]["title"], "Knee Injuries and Disorders")
        self.assertFalse(result["clinical_use_permitted"])
        self.assertTrue(result["model_invoked"])
        request = json.loads(self.client.calls[0]["messages"][1]["content"])
        self.assertEqual(request["question"], "What is an ACL injury?")
        self.assertNotIn("owner_user_id", request)
        self.assertNotIn("conversation_id", request)

    def test_no_consent(self):
        self.assertIsNone(self.engine.generate("What is an ACL injury?"))
        self.assertEqual(self.client.calls, [])

    def test_private_and_warning_not_sent(self):
        for question in ("Email user@example.com", "What about patient id?",
                         "I cannot breathe", "What is overdose?", "phone 123456789"):
            with self.subTest(question=question):
                self.assertIsNone(self.ask(question))
        self.assertFalse(self.client.calls)

    def test_previous_topic_is_forwarded_only_when_supplied(self):
        self.ask("What are its causes?", topic="ACL injury")
        payload = json.loads(self.client.calls[0]["messages"][1]["content"])
        self.assertEqual(payload["previous_educational_topic"], "ACL injury")

    def test_decline(self):
        self.client.raw = '{"status":"declined","answer":"","source_ids":[]}'
        self.assertIsNone(self.ask())

    def test_no_references_label(self):
        self.client.raw = '{"status":"answered","answer":"Synthetic explanation.","source_ids":[]}'
        result = self.ask("Unknown educational topic")
        self.assertEqual(result["source_mode"], "model_only")
        self.assertEqual(result["sources"], [])

    def test_fake_source_rejected(self):
        self.client.raw = '{"status":"answered","answer":"Fixture.","source_ids":[99]}'
        self.assertIsNone(self.ask())

    def test_dose_or_url_rejected(self):
        for answer in ("Take 5 mg daily.", "Visit https://fake.example", "<script>test</script>"):
            self.client.raw = json.dumps(dict(status="answered",answer=answer,source_ids=[]))
            self.assertIsNone(self.ask())

    def test_bad_json(self):
        for raw in ("not JSON", '{"status":"answered","answer":"First","answer":"Second","source_ids":[]}',
                    '{"status":"answered","answer":"Fixture","source_ids":[true]}'):
            self.client.raw = raw
            self.assertIsNone(self.ask())

    def test_api_error_and_truncation(self):
        self.client.fail = True
        self.assertIsNone(self.ask())
        self.client.fail = False
        self.client.finish = "length"
        self.assertIsNone(self.ask())

    def test_process_request_budget(self):
        for i in range(12):
            self.assertIsNotNone(self.ask())
        self.assertIsNone(self.ask())
        self.assertEqual(len(self.client.calls), 12)

    def test_corpus_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)/"datasets/processed/medical_knowledge"
            bid = "20261217T000000Z_abcdef1234"
            run = base/"runs"/bid
            run.mkdir(parents=True)
            raw = (json.dumps(document("Fixture", "ACL fixture text."))+"\n").encode()
            path = run/"medlineplus_documents.jsonl"
            path.write_bytes(raw)
            manifest = dict(build_id=bid, phase="18.2", status="corpus_prepared_for_research_review",
                approved_for_patient_use=False, records={"medlineplus":1},
                files={path.name:dict(path=f"runs/{bid}/{path.name}",size_bytes=len(raw),
                                        sha256=hashlib.sha256(raw).hexdigest())})
            for p in (base/"corpus_manifest.json",run/"corpus_manifest.json"):
                p.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(len(corpus.CorpusSearch.load(tmp).documents),1)
            path.write_bytes(raw+b" ")
            with self.assertRaises(ValueError):
                corpus.CorpusSearch.load(tmp)

    def test_non_medlineplus_rejected(self):
        with self.assertRaises(ValueError):
            corpus.CorpusSearch([document("Fixture", "test", "https://example.com/")])

    def test_enabled_without_key_falls_back(self):
        from unittest.mock import patch
        app = SimpleNamespace(config={"RESEARCH_GROQ_ENABLED":True},
                              logger=SimpleNamespace(warning=lambda *a: None))
        with patch.dict("os.environ", {"GROQ_API_KEY":""}):
            self.assertIsNone(groq.init_groq_education(app))


if __name__ == "__main__":
    unittest.main()
