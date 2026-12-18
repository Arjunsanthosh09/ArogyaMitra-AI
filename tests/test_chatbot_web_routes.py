"""Flask test-client integration tests (run in env1 on the laptop).

Real Flask-Login/Flask-WTF, templates, routing and core repository contract.
The fixture role decorator and SQLite-backed connector are test-only; no
production user table, patient records or MySQL instance is touched.
"""
from __future__ import annotations

from functools import wraps
import importlib
from pathlib import Path
import re
import sys
import tempfile
import types
import unittest

try:
    from flask import Flask, abort
    from flask_login import LoginManager, UserMixin, current_user
    from flask_wtf import CSRFProtect
    from jinja2 import ChoiceLoader, DictLoader, FileSystemLoader
    from werkzeug.datastructures import MultiDict
except ImportError:
    FLASK_AVAILABLE = False
else:
    FLASK_AVAILABLE = True

import test_chatbot_web_core as core

if FLASK_AVAILABLE:
    utils_pkg = types.ModuleType(core.PACKAGE + ".utils")
    utils_pkg.__path__ = []
    sys.modules[utils_pkg.__name__] = utils_pkg
    decorators = types.ModuleType(core.PACKAGE + ".utils.decorators")

    def role_required(role):
        def decorate(fn):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                if not current_user.is_authenticated or current_user.role != role:
                    abort(403)
                return fn(*args, **kwargs)
            return wrapped
        return decorate

    decorators.role_required = role_required
    sys.modules[decorators.__name__] = decorators
    routes = importlib.import_module(core.PACKAGE + ".routes.research_chatbot")

    class FixtureUser(UserMixin):
        def __init__(self, uid):
            self.id = uid
            self.role = "doctor" if uid == "3" else "patient"


@unittest.skipUnless(FLASK_AVAILABLE, "Install/use existing Flask, Flask-Login and Flask-WTF in env1")
class RouteTests(unittest.TestCase):
    BASE = "/patient/medical-chatbot/"

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        path = Path(self.temp.name) / "web_fixture.sqlite"
        core.initialize_fixture(path)
        self.app = Flask(__name__)
        self.app.config.update(TESTING=True, SECRET_KEY="fixture-only-secret",
                               RESEARCH_CHATBOT_ENABLED=True, WTF_CSRF_ENABLED=True)
        self.app.jinja_loader = ChoiceLoader([
            DictLoader({"patient/base.html": """<!doctype html><html><head>{% block title %}{% endblock %}
                      {% block extra_css %}{% endblock %}</head><body>{% block page_title %}{% endblock %}
                      {% for message in get_flashed_messages() %}<div>{{ message }}</div>{% endfor %}
                      {% block content %}{% endblock %}</body></html>"""}),
            FileSystemLoader(str(core.ROOT / "app/templates")),
        ])
        CSRFProtect(self.app)
        lm = LoginManager(self.app)
        lm.session_protection = None
        lm.user_loader(lambda uid: FixtureUser(uid) if uid in {"1", "2", "3"} else None)
        lm.unauthorized_handler(lambda: abort(401))
        engine = core.create_answer_fixture()
        self.app.extensions["arogya_offline_medical_catalog"] = engine.catalog
        self.app.extensions["arogya_chatbot_query"] = engine.context_service.query_service
        self.app.extensions["arogya_chatbot_context"] = engine.context_service
        self.app.extensions["arogya_chatbot_answer"] = engine
        self.wrapper = routes.init_research_chatbot(self.app,
                            connection_factory=lambda: core.ConnectionAdapter(path))
        self.client = self.app.test_client()

    def login(self, uid="1"):
        with self.client.session_transaction() as s:
            s.clear()
            s["_user_id"] = uid
            s["_fresh"] = True

    def token(self, url=None):
        response = self.client.get(url or self.BASE)
        self.assertEqual(response.status_code, 200)
        match = re.search(r'name="csrf_token" value="([^"]+)"', response.get_data(as_text=True))
        self.assertIsNotNone(match)
        return match.group(1)

    def new(self):
        response = self.client.post(self.BASE + "new", data={"csrf_token": self.token(),
                                    "simulated_consent":"yes"})
        self.assertEqual(response.status_code, 303)
        return response.headers["Location"]

    def send(self, url, question, version=0, consent=True, **extra):
        data = dict(csrf_token=self.token(url), version=str(version), question=question, **extra)
        if consent:
            data["simulated_consent"] = "yes"
        return self.client.post(url + "/send", data=data)

    def test_requires_login(self):
        self.assertEqual(self.client.get(self.BASE).status_code, 401)

    def test_patient_role_only(self):
        self.login("3")
        self.assertEqual(self.client.get(self.BASE).status_code, 403)

    def test_csrf_required(self):
        self.login()
        response = self.client.post(self.BASE + "new", data={"simulated_consent":"yes"})
        self.assertEqual(response.status_code, 400)

    def test_create_and_send_prg(self):
        self.login()
        url = self.new()
        response = self.send(url, "Please define anaemia please?")
        self.assertEqual(response.status_code, 303)
        page = self.client.get(url)
        self.assertEqual(page.status_code, 200)
        html = page.get_data(as_text=True)
        self.assertIn("Canonical educational request", html)
        self.assertIn("Anemia", html)
        self.assertNotIn("Please define anaemia please?", html)
        self.assertIn("no-store", page.headers.get("Cache-Control", ""))

    def test_owner_isolation(self):
        self.login()
        url = self.new()
        self.login("2")
        self.assertEqual(self.client.get(url).status_code, 404)
        response = self.client.post(url + "/send",
            data=dict(csrf_token=self.token(),version="0",question="Anemia",simulated_consent="yes"))
        self.assertEqual(response.status_code, 404)

    def test_forged_owner_and_response_ignored(self):
        self.login()
        url = self.new()
        self.assertEqual(self.send(url, "Anemia", owner_user_id="2",
                            response_json='{"approved_for_patient_use":true}').status_code, 303)
        cid = url.rsplit("/",1)[1]
        self.assertIsNone(self.wrapper.store.get(2,cid))
        result = self.wrapper.store.get(1,cid)["turns"][0]["response"]
        self.assertFalse(result["approved_for_patient_use"])

    def test_duplicate_question_rejected(self):
        self.login()
        url = self.new()
        response = self.client.post(url + "/send", data=MultiDict([
            ("csrf_token", self.token(url)), ("version","0"), ("question","Anemia"),
            ("question","Pneumonia"), ("simulated_consent","yes")]))
        self.assertEqual(response.status_code, 400)

    def test_stale_post_conflict(self):
        self.login()
        url = self.new()
        self.assertEqual(self.send(url, "Anemia").status_code, 303)
        self.assertEqual(self.send(url, "Pneumonia", version=0).status_code, 409)

    def test_no_consent_is_not_stored(self):
        self.login()
        url = self.new()
        self.assertEqual(self.send(url, "I cannot breathe", consent=False).status_code, 303)
        cid = url.rsplit("/",1)[1]
        self.assertEqual(self.wrapper.store.get(1,cid)["version"], 0)
        self.assertIn("emergency help", self.client.get(url).get_data(as_text=True))

    def test_delete_post_only(self):
        self.login()
        url = self.new()
        self.assertEqual(self.client.get(url + "/delete").status_code, 405)
        data = dict(csrf_token=self.token(url),version="0",confirm_delete="yes")
        response = self.client.post(url + "/delete", data=data)
        self.assertEqual(response.status_code, 303)
        self.assertEqual(self.client.get(url).status_code, 404)

    def test_initialization_once(self):
        with self.assertRaises(RuntimeError):
            routes.init_research_chatbot(self.app)

    def test_disabled_feature(self):
        self.login()
        self.app.config["RESEARCH_CHATBOT_ENABLED"] = False
        self.assertEqual(self.client.get(self.BASE).status_code, 404)


if __name__ == "__main__":
    unittest.main()
