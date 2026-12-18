"""Synthetic validation of the longer educational response configuration."""
import json
import unittest
from test_groq_service import groq, FakeClient, fixture_corpus


class DetailedAnswerTests(unittest.TestCase):
    def setUp(self):
        self.client = FakeClient()

    def test_long_answer_passes_and_retains_source(self):
        engine = groq.GroqEducationService(self.client, "openai/gpt-oss-20b", fixture_corpus())
        answer = "Overview:\n" + ("Synthetic educational context. " * 85)
        self.assertGreater(len(answer), 1800)
        self.client.raw = json.dumps(dict(status="answered", answer=answer, source_ids=[1]))
        out = engine.generate("What is an ACL injury?", consent=True)
        self.assertIsNotNone(out)
        self.assertEqual(out["answer"], answer.strip())
        self.assertEqual(out["source_mode"], "retrieved_background")
        self.assertFalse(out["clinical_use_permitted"])
        request = self.client.calls[0]
        self.assertEqual(request["reasoning_effort"], "low")
        self.assertEqual(request["max_completion_tokens"], 2200)
        self.assertIn("General care and treatment options", request["messages"][0]["content"])

    def test_non_gpt_oss_does_not_get_reasoning_option(self):
        engine = groq.GroqEducationService(self.client, "fixture-model", fixture_corpus())
        self.assertIsNotNone(engine.generate("What is an ACL injury?", consent=True))
        self.assertNotIn("reasoning_effort", self.client.calls[0])

    def test_limit_and_unsafe_output(self):
        engine = groq.GroqEducationService(self.client, "openai/gpt-oss-20b", fixture_corpus())
        for answer in ("x" * (groq.MAX_ANSWER_CHARS + 1), "You should take 5 mg daily.",
                       "It is safe to wait.", "Visit https://fake.example"):
            self.client.raw = json.dumps(dict(status="answered", answer=answer, source_ids=[]))
            self.assertIsNone(engine.generate("What is an ACL injury?", consent=True))

    def test_prompt_for_insufficient_evidence(self):
        self.assertIn("no specific care recommendations", groq.SYSTEM)
        self.assertIn("Do not force irrelevant sections", groq.SYSTEM)
        self.assertIn("Never determine the user's urgency", groq.SYSTEM)


if __name__ == "__main__":
    unittest.main()
