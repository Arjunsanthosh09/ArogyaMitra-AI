"""Academic tests: temporary SQLite adapter; real Flask/CSRF tests when installed.

No production database, actual medical records or ML model is accessed.
"""
from contextlib import closing
from datetime import date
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
PKG = "_family_history_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
svc = importlib.import_module(PKG + ".services.family_medical_history_service")
profile_svc = importlib.import_module(PKG + ".services.family_profile_service")
repo = importlib.import_module(PKG + ".models.family_medical_history_model")
parent_repo = importlib.import_module(PKG + ".models.family_profile")

FORM = dict(title="Demo allergy record", category="allergy", status="unknown",
            event_date="2024-01-02", notes="Fictional example.")


class Cursor:
    def __init__(self, cur):
        self.cur = cur

    @property
    def rowcount(self):
        return self.cur.rowcount

    def execute(self, sql, args=()):
        self.cur.execute(sql.replace("%s", "?").replace(" FOR UPDATE", ""),
                         tuple(x.isoformat() if isinstance(x, date) else x for x in args))

    def fetchone(self):
        row = self.cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(row) for row in self.cur.fetchall()]

    def close(self):
        self.cur.close()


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
        self.db = Path(self.temp.name) / "family_history.sqlite"
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con:
                con.executescript("""
                    CREATE TABLE users(id INTEGER PRIMARY KEY);
                    INSERT INTO users VALUES (1),(2),(3);
                    CREATE TABLE family_health_profiles(
                        profile_id TEXT PRIMARY KEY,
                        owner_user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                        display_name TEXT NOT NULL, relationship TEXT NOT NULL,
                        age_years INTEGER, gender TEXT, blood_group TEXT,
                        version INTEGER DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE family_medical_history(
                        record_id TEXT PRIMARY KEY,
                        profile_id TEXT NOT NULL REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                        title TEXT NOT NULL, category TEXT NOT NULL, status TEXT NOT NULL,
                        event_date TEXT, notes TEXT, version INTEGER DEFAULT 1,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE medical_history(id INTEGER PRIMARY KEY, description TEXT);
                    INSERT INTO medical_history VALUES (1, 'Personal fixture remains unchanged');
                """).close()
        self.parent = parent_repo.FamilyProfileStore(lambda: Connection(self.db))
        self.history = repo.FamilyHistoryStore(lambda: Connection(self.db))
        self.a = self.parent.create(1, profile_svc.ProfileInput("Demo Parent", "parent", 52, "not_specified", None))
        self.b = self.parent.create(1, profile_svc.ProfileInput("Demo Sibling", "sibling", 20, "not_specified", None))
        self.c = self.parent.create(2, profile_svc.ProfileInput("Other account demo", "parent", 45, "not_specified", None))

    def sql(self, query, params=()):
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con, closing(con.execute(query, params)) as cur:
                return cur.fetchall()

    def record(self, **changes):
        data, errors = svc.parse_history(dict(FORM, **changes))
        self.assertEqual(errors, {})
        return data


class ValidationTests(unittest.TestCase):
    def test_valid_and_optional(self):
        result, errors = svc.parse_history(dict(FORM, notes="", event_date=""))
        self.assertEqual(errors, {})
        self.assertIsNone(result.event_date)
        self.assertIsNone(result.notes)

    def test_unicode_and_multiline(self):
        result, errors = svc.parse_history(dict(FORM, title="മാതൃക", notes="Demo\r\nnote"))
        self.assertEqual(errors, {})
        self.assertEqual(result.notes, "Demo\nnote")

    def test_invalid_input(self):
        for field, val in [("category","invalid"), ("status","cured"), ("title",""),
                           ("title","a"*121), ("notes","x"*2001), ("title","A\nB"),
                           ("notes","abc\x00"), ("title","abc\u202e"),
                           ("event_date","2024-02-30"), ("event_date","1899-01-01"),
                           ("event_date","20240102"), ("event_date","2024-1-2")]:
            with self.subTest(field=field, value=val[:30]):
                record, errors = svc.parse_history(dict(FORM, **{field: val}), today=date(2025, 1, 1))
                self.assertIsNone(record)
                self.assertIn(field, errors)

    def test_future_and_leap_date(self):
        self.assertIsNone(svc.parse_history(dict(FORM, event_date="2025-01-02"), today=date(2025,1,1))[0])
        self.assertIsNotNone(svc.parse_history(dict(FORM, event_date="2024-02-29"), today=date(2025,1,1))[0])

    def test_no_extra_fields_or_invalid_types(self):
        self.assertIsNone(svc.parse_history(dict(FORM, profile_id="bad"))[0])
        self.assertIsNone(svc.parse_history(dict(FORM, title=23))[0])
        self.assertIsNone(svc.parse_history({})[0])

    def test_filters(self):
        records = [{"title":"Demo A", "category":"allergy", "status":"unknown"},
                   {"title":"Demo B", "category":"surgery", "status":"resolved"}]
        self.assertEqual(svc.filter_records(records, category="surgery"), records[1:])
        self.assertEqual(svc.filter_records(records, status="unknown"), records[:1])
        self.assertEqual(svc.filter_records(records, category="surgery",status="unknown"), [])
        with self.assertRaises(ValueError):
            svc.filter_records(records, status="invalid")


class StoreTests(Fixture):
    def test_crud_and_personal_history_unchanged(self):
        key = self.history.create_record(1, self.a, self.record())
        profile, record = self.history.get_record(1,self.a,key)
        self.assertEqual(profile["profile_id"],self.a)
        self.assertEqual(record["version"],1)
        self.history.update_record(1,self.a,key,1,self.record(status="resolved",notes="Demo update"))
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["version"],2)
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["status"],"resolved")
        self.history.delete_record(1,self.a,key,2)
        self.assertEqual(self.history.list_records(1,self.a)[1],[])
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Personal fixture remains unchanged",)])

    def test_cross_owner_access(self):
        key = self.history.create_record(1,self.a,self.record())
        for call in [
            lambda: self.history.list_records(2,self.a),
            lambda: self.history.get_record(2,self.a,key),
            lambda: self.history.create_record(2,self.a,self.record()),
            lambda: self.history.update_record(2,self.a,key,1,self.record()),
            lambda: self.history.delete_record(2,self.a,key,1),
        ]:
            with self.assertRaises(parent_repo.FamilyNotFound):
                call()
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["version"],1)

    def test_same_owner_cross_profile_record_inaccessible(self):
        key = self.history.create_record(1,self.a,self.record())
        self.assertEqual(self.history.list_records(1,self.b)[1],[])
        with self.assertRaises(parent_repo.FamilyNotFound):
            self.history.get_record(1,self.b,key)
        with self.assertRaises(parent_repo.FamilyConflict):
            self.history.update_record(1,self.b,key,1,self.record())
        with self.assertRaises(parent_repo.FamilyConflict):
            self.history.delete_record(1,self.b,key,1)
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["version"],1)

    def test_stale_updates_and_deletes(self):
        key = self.history.create_record(1,self.a,self.record())
        self.history.update_record(1,self.a,key,1,self.record(status="ongoing"))
        with self.assertRaises(parent_repo.FamilyConflict):
            self.history.update_record(1,self.a,key,1,self.record())
        with self.assertRaises(parent_repo.FamilyConflict):
            self.history.delete_record(1,self.a,key,1)
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["status"],"ongoing")

    def test_date_order_and_unknown_dates(self):
        self.history.create_record(1,self.a,self.record(title="Undated",event_date=""))
        self.history.create_record(1,self.a,self.record(title="Older",event_date="2020-01-01"))
        self.history.create_record(1,self.a,self.record(title="Newer",event_date="2024-01-01"))
        self.assertEqual([r["title"] for r in self.history.list_records(1,self.a)[1]],["Newer","Older","Undated"])

    def test_limit_per_profile(self):
        from unittest.mock import patch
        with patch.object(repo,"MAX_RECORDS",2):
            for _ in range(2):
                self.history.create_record(1,self.a,self.record())
            with self.assertRaises(parent_repo.FamilyLimit):
                self.history.create_record(1,self.a,self.record())
            self.history.create_record(1,self.b,self.record())
            self.assertEqual(len(self.history.list_records(1,self.b)[1]),1)

    def test_profile_delete_cascades_only_own_records(self):
        key_a = self.history.create_record(1,self.a,self.record())
        key_b = self.history.create_record(1,self.b,self.record())
        key_c = self.history.create_record(2,self.c,self.record())
        self.parent.delete(1,self.a,1)
        self.assertEqual(self.sql("SELECT record_id FROM family_medical_history WHERE record_id=?",(key_a,)),[])
        self.assertEqual(self.history.get_record(1,self.b,key_b)[1]["record_id"],key_b)
        self.assertEqual(self.history.get_record(2,self.c,key_c)[1]["record_id"],key_c)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM medical_history"),[(1,)])

    def test_sql_failure_rolls_back(self):
        key = self.history.create_record(1,self.a,self.record())
        self.sql("""CREATE TRIGGER fail_update BEFORE UPDATE ON family_medical_history
                    BEGIN SELECT RAISE(ABORT,'fixture error'); END""")
        with self.assertRaises(parent_repo.FamilyStorageError):
            self.history.update_record(1,self.a,key,1,self.record(title="Changed"))
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["title"],FORM["title"])

    def test_model_revalidates_and_parameterizes(self):
        with self.assertRaises(ValueError):
            self.history.create_record(1,self.a,svc.HistoryInput("Demo","fake","unknown",None,None))
        key = self.history.create_record(1,self.a,self.record(title="Demo O'Neil", notes="' OR 1=1 --"))
        self.assertEqual(self.history.get_record(1,self.a,key)[1]["notes"],"' OR 1=1 --")


HAS_JINJA = importlib.util.find_spec("jinja2") is not None

@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_render_all_variants_and_escape(self):
        from jinja2 import Environment, ChoiceLoader, DictLoader, FileSystemLoader, select_autoescape
        env = Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),
                    FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**args:"/"+endpoint,csrf_token=lambda:"test-csrf")
        template=env.get_template("family/family_medical_history.html")
        profile={"profile_id":"a"*32,"display_name":"Demo Parent","relationship":"parent"}
        record=dict(FORM,record_id="b"*32,version=1,created_at="demo",updated_at="demo",notes="<script>")
        ctx=dict(profile=profile,categories=svc.CATEGORIES,statuses=svc.STATUSES,relationships=profile_svc.RELATIONSHIPS,
                 max_records=svc.MAX_RECORDS,max_notes=svc.MAX_NOTES,today="2025-01-01")
        for page, extras, expected in [
            ("index",dict(records=[],total=0,counts={"active":0,"resolved":0},category_filter="",status_filter=""),"No medical history yet"),
            ("index",dict(records=[record],total=1,counts={"active":0,"resolved":0},category_filter="",status_filter=""),FORM["title"]),
            ("form",dict(editing=False,form_data=FORM,errors={}),"Save record"),
            ("form",dict(editing=True,form_data=FORM,errors={},record_id=record["record_id"],version=1),"Save changes"),
            ("detail",dict(record=record),"&lt;script&gt;"),
            ("error",dict(error="Fixture issue"),"Fixture issue"),
        ]:
            with self.subTest(page=page, expected=expected):
                rendered=template.render(page=page,**ctx,**extras)
                self.assertIn(expected,rendered)
                self.assertNotIn("<script>",rendered)
                if page in {"form","detail"}:
                    self.assertIn('name="csrf_token"',rendered)


HAS_FLASK = all(importlib.util.find_spec(m) is not None for m in ("flask","flask_login","flask_wtf"))

@unittest.skipUnless(HAS_FLASK,"Flask, Flask-Login and Flask-WTF required")
class RouteTests(Fixture):
    def setUp(self):
        super().setUp()
        from flask import Flask, abort
        from flask_login import LoginManager, UserMixin, current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader, DictLoader

        def role_required(role):
            def decorator(fn):
                @wraps(fn)
                def wrapped(*args,**kwargs):
                    if not current_user.is_authenticated or current_user.role != role:
                        abort(403)
                    return fn(*args,**kwargs)
                return wrapped
            return decorator

        utils=types.ModuleType(PKG+".utils")
        utils.__path__=[]
        sys.modules[utils.__name__]=utils
        dec=types.ModuleType(PKG+".utils.decorators")
        dec.role_required=role_required
        sys.modules[dec.__name__]=dec
        family=importlib.import_module(PKG+".routes.family_profiles")
        self.module=importlib.import_module(PKG+".routes.family_medical_history_routes")
        app=Flask(__name__,template_folder=str(ROOT/"app/templates"))
        app.config.update(TESTING=True,SECRET_KEY="fixture-only-key")
        CSRFProtect(app)
        lm=LoginManager(app)
        lm.session_protection=None

        class User(UserMixin):
            def __init__(self,uid):
                self.id=str(uid)
                self.role="doctor" if self.id=="3" else "patient"

        @lm.user_loader
        def load(uid):
            return User(uid) if uid in {"1","2","3"} else None

        app.jinja_loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),app.jinja_loader])
        family.init_family_health(app,connection_factory=lambda:Connection(self.db))
        self.module.init_family_history(app)
        self.app=app
        self.client=app.test_client()
        self.url="/patient/family-health/"+self.a+"/history/"

    def login(self,uid):
        with self.client.session_transaction() as session:
            session.clear()
            session["_user_id"]=str(uid)
            session["_fresh"]=True

    def token(self,url=None):
        import re
        response=self.client.get(url or self.url+"new")
        self.assertEqual(response.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',response.get_data(as_text=True)).group(1)

    def create(self):
        token=self.token()
        response=self.client.post(self.url+"new",data=dict(FORM,csrf_token=token,simulated_consent="yes"))
        self.assertEqual(response.status_code,303)
        return self.history.list_records(1,self.a)[1][0]["record_id"]

    def test_login_role_csrf(self):
        self.assertEqual(self.client.get(self.url).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code,403)
        self.login(1)
        self.assertEqual(self.client.post(self.url+"new",data=FORM).status_code,400)
        self.assertEqual(self.history.list_records(1,self.a)[1],[])

    def test_consent_extra_and_duplicate_fields(self):
        from werkzeug.datastructures import MultiDict
        self.login(1)
        token=self.token()
        self.assertEqual(self.client.post(self.url+"new",data=dict(FORM,csrf_token=token)).status_code,400)
        payload=dict(FORM,csrf_token=token,simulated_consent="yes")
        self.assertEqual(self.client.post(self.url+"new",data=dict(payload,profile_id=self.c)).status_code,400)
        self.assertEqual(self.client.post(self.url+"new",data=MultiDict(list(payload.items())+[("title","Duplicate")])).status_code,400)
        self.assertEqual(self.history.list_records(1,self.a)[1],[])

    def test_workflow_filters_and_no_cache(self):
        self.login(1)
        key=self.create()
        detail=self.url+key
        response=self.client.get(detail)
        self.assertIn("no-store",response.headers["Cache-Control"])
        self.assertIn(FORM["title"].encode(),response.data)
        self.assertEqual(self.client.get(self.url+"?category=bad").status_code,400)
        self.assertIn(b"No matching records",self.client.get(self.url+"?category=surgery").data)
        token=self.token(detail+"/edit")
        payload=dict(FORM,csrf_token=token,simulated_consent="yes",version="1",status="resolved")
        self.assertEqual(self.client.post(detail+"/edit",data=payload).status_code,303)
        self.assertEqual(self.client.post(detail+"/edit",data=payload).status_code,409)
        self.assertEqual(self.client.get(detail+"/delete").status_code,405)
        self.assertEqual(self.client.post(detail+"/delete",data=dict(csrf_token=token,version="2")).status_code,303)
        self.assertEqual(len(self.history.list_records(1,self.a)[1]),1)
        self.assertEqual(self.client.post(detail+"/delete",data=dict(csrf_token=token,version="2",confirm_delete="yes")).status_code,303)
        self.assertEqual(self.history.list_records(1,self.a)[1],[])

    def test_cross_owner_and_sibling_routes(self):
        self.login(1)
        key=self.create()
        own_token=self.token()
        sibling="/patient/family-health/"+self.b+"/history/"+key
        self.assertEqual(self.client.get(sibling).status_code,404)
        self.assertEqual(self.client.post(sibling+"/delete",data=dict(csrf_token=own_token,version="1",confirm_delete="yes")).status_code,404)
        self.login(2)
        foreign_new="/patient/family-health/"+self.c+"/history/new"
        token=self.token(foreign_new)
        for url in (self.url,self.url+"new",self.url+key,self.url+key+"/edit"):
            self.assertEqual(self.client.get(url).status_code,404)
        self.assertEqual(self.client.post(self.url+"new",data=dict(FORM,csrf_token=token,simulated_consent="yes")).status_code,404)
        self.assertEqual(self.client.post(self.url+key+"/delete",data=dict(csrf_token=token,version="1",confirm_delete="yes")).status_code,404)
        self.assertEqual(self.client.post(self.url+key+"/edit",data=dict(FORM,csrf_token=token,simulated_consent="yes",version="1")).status_code,404)
        self.assertEqual(len(self.history.list_records(1,self.a)[1]),1)

    def test_profile_navigation_and_duplicate_init(self):
        self.login(1)
        profile="/patient/family-health/"+self.a
        response=self.client.get(profile)
        self.assertIn(b"Medical history",response.data)
        self.assertIn(self.url.encode(),response.data)
        with self.assertRaises(RuntimeError):
            self.module.init_family_history(self.app)


if __name__ == "__main__":
    unittest.main()
