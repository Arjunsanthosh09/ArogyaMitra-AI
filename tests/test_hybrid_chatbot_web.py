"""Real Flask test-client checks; fake API and SQLite test fixture only."""
from contextlib import closing
from importlib import import_module
import sqlite3
import unittest
from unittest.mock import patch

import test_chatbot_web_routes as web
import test_chatbot_web_core as core
import test_groq_service as fixtures


@unittest.skipUnless(web.FLASK_AVAILABLE, "Run with Flask dependencies installed in env1")
class CloudRouteTests(unittest.TestCase):
    BASE = web.RouteTests.BASE
    login = web.RouteTests.login
    token = web.RouteTests.token
    new = web.RouteTests.new
    send = web.RouteTests.send

    def setUp(self):
        def initialize(path):
            with closing(sqlite3.connect(path)) as conn:
                conn.executescript(core.TEST_SCHEMA)
        # Reuse the existing route fixture while ensuring SQLite closes on Windows.
        with patch.object(core, "initialize_fixture", side_effect=initialize):
            web.RouteTests.setUp(self)
        self.fake = fixtures.FakeClient()
        groq = import_module(core.PACKAGE + ".services.groq_service")
        self.wrapper.cloud = groq.GroqEducationService(self.fake, "fixture-model", fixtures.fixture_corpus())

    def test_cloud_with_explicit_checkbox(self):
        self.login()
        url = self.new()
        self.assertIn('name="cloud_consent"', self.client.get(url).get_data(as_text=True))
        response = self.send(url, "What is an ACL injury?", cloud_consent="yes")
        self.assertEqual(response.status_code,303)
        page = self.client.get(url).get_data(as_text=True)
        self.assertIn("Groq AI",page)
        self.assertIn("Synthetic educational answer.",page)
        self.assertIn("https://medlineplus.gov/kneeinjuriesanddisorders.html",page)

    def test_unchecked_and_blocked(self):
        self.login()
        url = self.new()
        self.assertEqual(self.send(url,"What is an ACL injury?").status_code,303)
        self.assertEqual(self.send(url,"I cannot breathe",version=1,cloud_consent="yes").status_code,303)
        self.assertEqual(self.fake.calls,[])

    def test_cloud_requires_csrf_and_owner(self):
        self.login()
        url = self.new()
        data = dict(version="0",question="What is an ACL injury?",
                    simulated_consent="yes",cloud_consent="yes")
        self.assertEqual(self.client.post(url+"/send",data=data).status_code,400)
        self.login("2")
        data["csrf_token"]=self.token()
        self.assertEqual(self.client.post(url+"/send",data=data).status_code,404)
        self.assertEqual(self.fake.calls,[])


if __name__ == "__main__":
    unittest.main()
