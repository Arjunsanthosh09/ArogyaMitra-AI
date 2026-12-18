"""Isolated academic tests; temporary SQLite fixture, never the real patient database."""

from contextlib import closing
from functools import wraps
import importlib
import importlib.util
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
PKG = "_arogya_family_profile_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
svc = importlib.import_module(PKG + ".services.family_profile_service")
repo = importlib.import_module(PKG + ".models.family_profile")

FORM = dict(display_name="Demo Parent 01", relationship="parent",
            age_years="52", gender="not_specified", blood_group="")


class Cursor:
    def __init__(self, cursor):
        self.cursor = cursor

    @property
    def rowcount(self):
        return self.cursor.rowcount

    def execute(self, sql, args=()):
        self.cursor.execute(sql.replace("%s", "?").replace(" FOR UPDATE", ""), args)

    def fetchone(self):
        row = self.cursor.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(row) for row in self.cursor.fetchall()]

    def close(self):
        self.cursor.close()


class Connection:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON").close()

    def cursor(self, dictionary=True):
        return Cursor(self.db.cursor())

    def commit(self):
        self.db.commit()

    def rollback(self):
        self.db.rollback()

    def close(self):
        self.db.close()


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "family_fixture.sqlite"
        with closing(sqlite3.connect(self.path)) as db:
            with db:
                db.executescript("""
                    CREATE TABLE users (id INTEGER PRIMARY KEY);
                    INSERT INTO users VALUES (1), (2), (3);
                    CREATE TABLE family_health_profiles (
                        profile_id TEXT PRIMARY KEY,
                        owner_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                        display_name TEXT NOT NULL, relationship TEXT NOT NULL,
                        age_years INTEGER CHECK(age_years BETWEEN 0 AND 120),
                        gender TEXT NOT NULL, blood_group TEXT,
                        version INTEGER DEFAULT 1 NOT NULL,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                """).close()
        self.store = repo.FamilyProfileStore(lambda: Connection(self.path))

    def sql(self, query, args=()):
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("PRAGMA foreign_keys=ON").close()
            with db, closing(db.execute(query, args)) as cur:
                return cur.fetchall()

    def profile(self, **changes):
        data, errors = svc.parse_profile(dict(FORM, **changes))
        self.assertEqual(errors, {})
        return data


class ValidationTests(unittest.TestCase):
    def test_unicode_and_optional_values(self):
        profile, errors = svc.parse_profile(dict(FORM, display_name="മാതൃക 01", age_years=""))
        self.assertEqual(errors, {})
        self.assertIsNone(profile.age_years)
        self.assertIsNone(profile.blood_group)

    def test_invalid_fields(self):
        for key, value in [("display_name", "<script>"), ("display_name", "123"),
                           ("display_name", "A" * 81), ("age_years", "-1"),
                           ("age_years", "121"), ("age_years", "NaN"),
                           ("relationship", "stranger"), ("gender", "invalid"),
                           ("blood_group", "ZZ")]:
            with self.subTest(key=key, value=value):
                profile, errors = svc.parse_profile(dict(FORM, **{key: value}))
                self.assertIsNone(profile)
                self.assertIn(key, errors)

    def test_exact_fields(self):
        self.assertIsNone(svc.parse_profile(dict(FORM, owner_user_id="2"))[0])
        self.assertIsNone(svc.parse_profile({})[0])

    def test_zero_age(self):
        p, e = svc.parse_profile(dict(FORM, age_years="0"))
        self.assertFalse(e)
        self.assertEqual(p.age_years, 0)

    def test_ids_and_versions(self):
        self.assertEqual(svc.owner_id("12"), 12)
        self.assertEqual(svc.parse_version("1"), 1)
        for value in (True, 0, -1, "1.0", "2 OR 1=1"):
            with self.assertRaises(ValueError):
                svc.owner_id(value)
        for value in ("0", "-1", "4294967296", "1.2", 2):
            with self.assertRaises(ValueError):
                svc.parse_version(value)
        self.assertFalse(svc.valid_profile_id("bad"))


class StoreTests(Fixture):
    def test_crud(self):
        key = self.store.create(1, self.profile())
        record = self.store.get(1, key)
        self.assertTrue(svc.valid_profile_id(key))
        self.assertEqual(record["display_name"], FORM["display_name"])
        self.assertEqual(record["version"], 1)
        self.store.update(1, key, 1, self.profile(age_years="53"))
        self.assertEqual(self.store.get(1, key)["age_years"], 53)
        self.assertEqual(self.store.get(1, key)["version"], 2)
        self.store.delete(1, key, 2)
        self.assertEqual(self.store.list(1), [])

    def test_other_owner_cannot_read_or_write(self):
        key = self.store.create(1, self.profile())
        self.assertEqual(self.store.list(2), [])
        with self.assertRaises(repo.FamilyNotFound):
            self.store.get(2, key)
        with self.assertRaises(repo.FamilyConflict):
            self.store.update(2, key, 1, self.profile(age_years="0"))
        with self.assertRaises(repo.FamilyConflict):
            self.store.delete(2, key, 1)
        self.assertEqual(self.store.get(1, key)["age_years"], 52)

    def test_stale_version(self):
        key = self.store.create(1, self.profile())
        self.store.update(1, key, 1, self.profile(age_years="53"))
        with self.assertRaises(repo.FamilyConflict):
            self.store.update(1, key, 1, self.profile(age_years="54"))
        with self.assertRaises(repo.FamilyConflict):
            self.store.delete(1, key, 1)
        self.assertEqual(self.store.get(1, key)["age_years"], 53)

    def test_profile_limit_is_per_owner(self):
        for _ in range(svc.MAX_PROFILES):
            self.store.create(1, self.profile())
        with self.assertRaises(repo.FamilyLimit):
            self.store.create(1, self.profile())
        self.store.create(2, self.profile())
        self.assertEqual(len(self.store.list(1)), svc.MAX_PROFILES)
        self.assertEqual(len(self.store.list(2)), 1)

    def test_invalid_repository_input(self):
        with self.assertRaises(ValueError):
            self.store.create(1, svc.ProfileInput("Demo", "parent", 200, "not_specified", None))
        with self.assertRaises(repo.FamilyNotFound):
            self.store.create(999, self.profile())
        self.assertEqual(self.store.list(1), [])

    def test_parameterized_alias_and_account_cascade(self):
        key = self.store.create(1, self.profile(display_name="Demo O'Neil"))
        other = self.store.create(2, self.profile())
        self.assertEqual(self.store.get(1, key)["display_name"], "Demo O'Neil")
        self.sql("DELETE FROM users WHERE id=1")
        self.assertEqual(self.store.list(1), [])
        self.assertEqual(self.store.get(2, other)["version"], 1)

    def test_sql_failure_leaves_data_unchanged(self):
        key = self.store.create(1, self.profile())
        self.sql("""CREATE TRIGGER reject_updates BEFORE UPDATE ON family_health_profiles
                     BEGIN SELECT RAISE(ABORT, 'fixture failure'); END""")
        with self.assertRaises(repo.FamilyStorageError):
            self.store.update(1, key, 1, self.profile(age_years="54"))
        self.assertEqual(self.store.get(1, key)["version"], 1)
        self.assertEqual(self.store.get(1, key)["age_years"], 52)


HAS_JINJA = importlib.util.find_spec("jinja2") is not None


@unittest.skipUnless(HAS_JINJA, "Jinja2 required for page render tests")
class TemplateTests(unittest.TestCase):
    def test_all_page_variants_render(self):
        from jinja2 import Environment, ChoiceLoader, DictLoader, FileSystemLoader, select_autoescape
        base = "{% block title %}{% endblock %}{% block page_title %}{% endblock %}{% block extra_css %}{% endblock %}{% block content %}{% endblock %}"
        env = Environment(loader=ChoiceLoader([
            DictLoader({"patient/base.html": base}),
            FileSystemLoader(str(ROOT / "app/templates")),
        ]), autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint, **args: "/" + endpoint,
                           csrf_token=lambda: "fixture-csrf")
        template = env.get_template("family/profiles.html")
        context = dict(relationships=svc.RELATIONSHIPS, genders=svc.GENDERS,
                       blood_groups=svc.BLOOD_GROUPS, max_profiles=svc.MAX_PROFILES)
        record = dict(FORM, age_years=0, profile_id="a"*32, version=1, updated_at="demo")
        for page, data, expected in [
            ("index", {"profiles": []}, "No family profiles yet"),
            ("index", {"profiles": [record]}, "Demo Parent 01"),
            ("form", {"editing": False, "form_data": FORM, "errors": {}}, "Create profile"),
            ("form", {"editing": True, "form_data": FORM, "errors": {}, "profile_id": record["profile_id"], "version": 1}, "Save changes"),
            ("detail", {"profile": record}, "Confirm permanent deletion"),
            ("error", {"error": "Fixture error"}, "Fixture error"),
        ]:
            with self.subTest(page=page, expected=expected):
                result = template.render(page=page, **context, **data)
                self.assertIn(expected, result)
                if page in {"detail", "form"}:
                    self.assertIn('name="csrf_token"', result)
        unsafe = dict(record, display_name="<script>")
        text = template.render(page="index", profiles=[unsafe], **context)
        self.assertIn("&lt;script&gt;", text)
        self.assertNotIn("<script>", text)


HAS_FLASK = all(importlib.util.find_spec(name) is not None for name in ("flask", "flask_login", "flask_wtf"))


@unittest.skipUnless(HAS_FLASK, "Flask, Flask-Login and Flask-WTF required")
class RouteTests(Fixture):
    def setUp(self):
        super().setUp()
        from flask import Flask, abort
        from flask_login import LoginManager, UserMixin, current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader, DictLoader
        # Stub only the project's existing role decorator; use real Flask login and CSRF.
        def role_required(role):
            def decorator(fn):
                @wraps(fn)
                def wrapped(*args, **kwargs):
                    if not current_user.is_authenticated or current_user.role != role:
                        abort(403)
                    return fn(*args, **kwargs)
                return wrapped
            return decorator
        utils = types.ModuleType(PKG + ".utils")
        utils.__path__ = []
        sys.modules[utils.__name__] = utils
        decorators = types.ModuleType(PKG + ".utils.decorators")
        decorators.role_required = role_required
        sys.modules[decorators.__name__] = decorators
        module = importlib.import_module(PKG + ".routes.family_profiles")
        app = Flask(__name__, template_folder=str(ROOT / "app/templates"))
        app.config.update(TESTING=True, SECRET_KEY="fixture-only-secret", SESSION_PROTECTION=None)
        csrf = CSRFProtect(app)
        lm = LoginManager(app)
        lm.session_protection = None

        class User(UserMixin):
            def __init__(self, uid):
                self.id = str(uid)
                self.role = "doctor" if self.id == "3" else "patient"

        @lm.user_loader
        def user_loader(uid):
            return User(uid) if uid in {"1", "2", "3"} else None

        app.jinja_loader = ChoiceLoader([DictLoader({
            "patient/base.html": "{% block content %}{% endblock %}"
        }), app.jinja_loader])
        module.init_family_health(app, connection_factory=lambda: Connection(self.path))
        self.app = app
        self.client = app.test_client()
        self.url = "/patient/family-health/"
        self.module = module

    def login(self, uid):
        with self.client.session_transaction() as s:
            s.clear()
            s["_user_id"] = str(uid)
            s["_fresh"] = True

    def token(self, url=None):
        import re
        response = self.client.get(url or self.url + "new")
        self.assertEqual(response.status_code, 200)
        return re.search(r'name="csrf_token" value="([^"]+)"', response.get_data(as_text=True)).group(1)

    def create(self):
        token = self.token()
        response = self.client.post(self.url+"new", data=dict(FORM, csrf_token=token, simulated_consent="yes"))
        self.assertEqual(response.status_code, 303)
        return response.headers["Location"]

    def test_login_role_and_csrf(self):
        self.assertEqual(self.client.get(self.url).status_code, 401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code, 403)
        self.login(1)
        self.assertEqual(self.client.post(self.url+"new", data=FORM).status_code, 400)
        self.assertEqual(self.store.list(1), [])

    def test_consent_and_extra_fields(self):
        self.login(1)
        token = self.token()
        self.assertEqual(self.client.post(self.url+"new", data=dict(FORM, csrf_token=token)).status_code, 400)
        self.assertEqual(self.client.post(self.url+"new", data=dict(FORM, csrf_token=token, simulated_consent="yes", owner_user_id="2")).status_code, 400)
        self.assertEqual(self.store.list(1), [])

    def test_duplicate_fields(self):
        from werkzeug.datastructures import MultiDict
        self.login(1)
        token = self.token()
        payload = MultiDict(list(dict(FORM, csrf_token=token, simulated_consent="yes").items()) + [("display_name","Another")])
        self.assertEqual(self.client.post(self.url+"new", data=payload).status_code, 400)

    def test_workflow_and_private_cache(self):
        self.login(1)
        detail = self.create()
        response = self.client.get(detail)
        self.assertIn("no-store", response.headers["Cache-Control"])
        self.assertIn(b"Demo Parent 01", response.data)
        token = self.token(detail+"/edit")
        self.assertEqual(self.client.post(detail+"/edit", data=dict(FORM, age_years="53", csrf_token=token, simulated_consent="yes", version="1")).status_code, 303)
        self.assertEqual(self.client.post(detail+"/edit", data=dict(FORM, csrf_token=token, simulated_consent="yes", version="1")).status_code, 409)
        self.assertEqual(self.client.get(detail+"/delete").status_code, 405)
        self.assertEqual(self.client.post(detail+"/delete", data=dict(csrf_token=token, version="2")).status_code, 303)
        self.assertEqual(len(self.store.list(1)), 1)
        self.assertEqual(self.client.post(detail+"/delete", data=dict(csrf_token=token, version="2", confirm_delete="yes")).status_code, 303)
        self.assertEqual(self.store.list(1), [])

    def test_cross_account_access(self):
        self.login(1)
        detail = self.create()
        self.login(2)
        token = self.token()
        self.assertEqual(self.client.get(detail).status_code, 404)
        self.assertEqual(self.client.get(detail+"/edit").status_code, 404)
        self.assertEqual(self.client.post(detail+"/delete", data=dict(csrf_token=token, version="1", confirm_delete="yes")).status_code, 404)
        self.assertEqual(self.client.post(detail+"/edit", data=dict(FORM, csrf_token=token, version="1", simulated_consent="yes")).status_code, 404)
        self.assertEqual(len(self.store.list(1)), 1)

    def test_duplicate_initialization(self):
        with self.assertRaises(RuntimeError):
            self.module.init_family_health(self.app)


if __name__ == "__main__":
    unittest.main()
