"""Phase 22 tests. Uses isolated SQLite fixtures, never production MySQL or emergency services."""
from contextlib import closing
from datetime import datetime, timezone
from functools import wraps
import importlib
import importlib.util
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PKG = "_emergency_sos_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
service = importlib.import_module(PKG + ".services.emergency_sos_service")
profile_service = importlib.import_module(PKG + ".services.family_profile_service")
card_service = importlib.import_module(PKG + ".services.family_medical_card_service")
profiles = importlib.import_module(PKG + ".models.family_profile")
cards = importlib.import_module(PKG + ".models.family_medical_card")
repo = importlib.import_module(PKG + ".models.emergency_sos_activity")
NOW = datetime(2026, 1, 31, 21, 0, tzinfo=timezone.utc)


class Cursor:
    def __init__(self, cur):
        self.cur = cur

    @property
    def rowcount(self):
        return self.cur.rowcount

    def execute(self, sql, args=()):
        self.cur.execute(sql.replace("%s", "?").replace(" FOR UPDATE", ""),
                         tuple(x.isoformat(sep=" ") if isinstance(x, datetime) else x for x in args))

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
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = Path(temp.name) / "sos.sqlite"
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con:
                con.executescript("""
                CREATE TABLE users(id INTEGER PRIMARY KEY);
                INSERT INTO users VALUES (1),(2),(3);
                CREATE TABLE family_health_profiles(
                    profile_id TEXT PRIMARY KEY, owner_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    display_name TEXT NOT NULL, relationship TEXT NOT NULL, age_years INTEGER, gender TEXT, blood_group TEXT,
                    version INTEGER DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE family_medical_cards(
                    profile_id TEXT PRIMARY KEY REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                    primary_name TEXT,primary_relationship TEXT,primary_phone TEXT,
                    alternate_name TEXT,alternate_relationship TEXT,alternate_phone TEXT,
                    version INTEGER DEFAULT 1,updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE emergency_sos_activity(
                    event_id TEXT PRIMARY KEY, owner_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    profile_id TEXT REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                    action_code TEXT NOT NULL CHECK(action_code IN ('call_practice','contact_practice','location_practice',
                    'message_practice','card_practice','hospital_practice')), created_at_utc TEXT NOT NULL
                );
                CREATE TABLE medical_history(id INTEGER PRIMARY KEY, description TEXT);
                INSERT INTO medical_history VALUES(1,'Unchanged personal fixture');
                """).close()
        self.factory = lambda: Connection(self.db)
        self.parent = profiles.FamilyProfileStore(self.factory)
        self.card_store = cards.FamilyMedicalCardStore(self.factory)
        self.store = repo.EmergencySOSStore(self.factory)
        value = lambda name: profile_service.ProfileInput(name, "parent", 50, "not_specified", None)
        self.a = self.parent.create(1, value("Sample Parent"))
        self.b = self.parent.create(1, value("Sample Other"))
        self.c = self.parent.create(2, value("Other Owner"))

    def sql(self, sql, args=()):
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con, closing(con.execute(sql, args)) as cur:
                return cur.fetchall()


class ServiceTests(unittest.TestCase):
    def test_scope_and_action_validation(self):
        self.assertIsNone(service.parse_scope("self"))
        self.assertEqual(service.parse_scope("a"*32), "a"*32)
        for bad in ("", "SELF", "../", "a"*33, None, 1, "F"*32):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                service.parse_scope(bad)
        for bad in ("sent", "delivered", "emergency_confirmed", "", None, {}, 1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                service.parse_action(bad)

    def test_time_and_projection(self):
        raw = {"event_id":"a"*32,"action_code":"call_practice",
               "created_at_utc":NOW.replace(tzinfo=None),"message":"SHOULD NOT APPEAR"}
        result = service.display_event(raw)
        self.assertEqual(result["time"],"01 Feb 2026, 02:30 AM IST")
        self.assertEqual(set(result),{"event_id","action","time"})
        with self.assertRaises(ValueError):
            service.utc_for_db(NOW.replace(tzinfo=None))

    def test_pages(self):
        self.assertEqual(service.parse_page("10"),10)
        for value in ("0","11","-1","1e0","１", "", "1"*4, 1):
            with self.assertRaises(ValueError):
                service.parse_page(value)

    def test_masks_contacts_and_rejects_wrong_profile(self):
        row = dict(profile_id="a"*32,primary_name="Demo Contact",primary_relationship="Parent",
                   primary_phone="+91 00000 12345",alternate_name=None,alternate_relationship=None,alternate_phone=None)
        out = service.sample_contacts("a"*32,row)
        self.assertEqual(out[0]["masked_phone"],"•••• 2345")
        self.assertNotIn("+91",str(out))
        self.assertNotIn("phone",out[0])
        with self.assertRaises(ValueError):
            service.sample_contacts("b"*32,row)
        with self.assertRaises(ValueError):
            service.sample_contacts("a"*32,dict(row,primary_phone="invalid"))


class StoreTests(Fixture):
    def test_personal_and_family_isolation(self):
        self_key = self.store.record(1,None,"call_practice",now=NOW)
        a_key = self.store.record(1,self.a,"message_practice",now=NOW)
        self.store.record(1,self.b,"card_practice",now=NOW)
        self.store.record(2,self.c,"hospital_practice",now=NOW)
        self.assertEqual(self.store.history(1,None)[1][0]["event_id"],self_key)
        self.assertEqual(self.store.history(1,self.a)[1][0]["event_id"],a_key)
        self.assertEqual(self.store.history(2,None),(0,[]))
        for other in (self.c,):
            with self.assertRaises(profiles.FamilyNotFound):
                self.store.history(1,other)
            with self.assertRaises(profiles.FamilyNotFound):
                self.store.record(1,other,"call_practice",now=NOW)
        for owner,scope in [(1,self.b),(1,None),(2,self.c),(2,self.a)]:
            with self.assertRaises(profiles.FamilyNotFound):
                self.store.delete(owner,scope,a_key)
        self.store.delete(1,self.a,a_key)
        self.assertEqual(self.store.history(1,self.a),(0,[]))
        self.assertEqual(self.store.history(1,None)[0],1)

    def test_cap_and_paging(self):
        for _ in range(21):
            self.store.record(1,self.a,"location_practice",now=NOW)
        total,rows = self.store.history(1,self.a,1)
        _,rows2 = self.store.history(1,self.a,2)
        self.assertEqual((total,len(rows),len(rows2)),(21,20,1))
        self.assertFalse({r["event_id"] for r in rows} & {r["event_id"] for r in rows2})
        with patch.object(repo,"MAX_EVENTS",21):
            with self.assertRaises(profiles.FamilyLimit):
                self.store.record(1,None,"card_practice",now=NOW)
            self.store.record(2,None,"card_practice",now=NOW)

    def test_cascade_and_minimal_schema(self):
        self.store.record(1,self.a,"call_practice",now=NOW)
        self.store.record(1,self.b,"card_practice",now=NOW)
        self.store.record(1,None,"hospital_practice",now=NOW)
        self.parent.delete(1,self.a,1)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM emergency_sos_activity"),[(2,)])
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Unchanged personal fixture",)])
        self.sql("DELETE FROM users WHERE id=1")
        self.assertEqual(self.sql("SELECT COUNT(*) FROM emergency_sos_activity"),[(0,)])
        columns = [r[1] for r in self.sql("PRAGMA table_info(emergency_sos_activity)")]
        self.assertEqual(set(columns),{"event_id","owner_user_id","profile_id","action_code","created_at_utc"})

    def test_invalid_and_failed_write(self):
        for value in ("sent","delivered","call_practice; DROP TABLE users"):
            with self.assertRaises(ValueError):
                self.store.record(1,None,value,now=NOW)
        self.sql("CREATE TRIGGER reject_sos BEFORE INSERT ON emergency_sos_activity BEGIN SELECT RAISE(ABORT,'fixture'); END")
        with self.assertRaises(profiles.FamilyStorageError):
            self.store.record(1,None,"call_practice",now=NOW)
        self.assertEqual(self.store.history(1,None),(0,[]))


HAS_JINJA = importlib.util.find_spec("jinja2") is not None
@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_render_escaping_and_no_automatic_dispatch(self):
        from jinja2 import Environment, ChoiceLoader, DictLoader, FileSystemLoader, select_autoescape
        env = Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block extra_css %}{% endblock %}{% block content %}{% endblock %}{% block extra_js %}{% endblock %}"}),
                   FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        t=env.get_template("emergency/emergency_sos.html")
        kwargs=dict(error=None,profile=None,profiles=[],scope="self",contacts=[],contact_error=False,
                    links={"contacts":"/contacts","card":"/card","nearby":"/nearby","directory":"/directory"},
                    entries=[{"event_id":"a"*32,"action":"<script>unsafe</script>","time":"Example"}],
                    total=1,page=1,pages=1,history_error=False,actions=service.ACTIONS,max_events=200)
        html=t.render(**kwargs)
        self.assertIn('href="tel:112"',html)
        self.assertIn("&lt;script&gt;unsafe&lt;/script&gt;",html)
        self.assertNotIn("<script>unsafe",html)
        self.assertIn('name="csrf_token"',html)
        self.assertIn("Practice only",html)
        self.assertNotIn("wa.me",html)
        self.assertNotIn("sms:",html)
        family=dict(kwargs,profile={"display_name":"<demo>","profile_id":"a"*32},scope="a"*32,
                    contacts=[dict(name="<name>",slot="Primary",relationship="<parent>",masked_phone="•••• 1234")])
        html=t.render(**family)
        self.assertIn("&lt;name&gt;",html)
        self.assertIn("•••• 1234",html)
        self.assertIn('href="tel:112"',t.render(error="Unavailable"))
        self.assertIn("Practice history is unavailable",t.render(**dict(kwargs,history_error=True)))
        self.assertIn("SOS assistance", (ROOT/"app/templates/family/profiles.html").read_text(encoding="utf-8"))


HAS_FLASK = all(importlib.util.find_spec(m) is not None for m in ("flask","flask_login","flask_wtf"))
@unittest.skipUnless(HAS_FLASK,"Flask, Flask-Login and Flask-WTF required")
class Routes(Fixture):
    def setUp(self):
        super().setUp()
        from flask import Flask, abort
        from flask_login import LoginManager, UserMixin, current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader, DictLoader
        def role_required(role):
            def decorator(fn):
                @wraps(fn)
                def wrapper(*args,**kwargs):
                    if not current_user.is_authenticated or current_user.role!=role:
                        abort(403)
                    return fn(*args,**kwargs)
                return wrapper
            return decorator
        utils=types.ModuleType(PKG+".utils")
        utils.__path__=[]
        sys.modules[utils.__name__]=utils
        dec=types.ModuleType(PKG+".utils.decorators")
        dec.role_required=role_required
        sys.modules[dec.__name__]=dec
        route=importlib.import_module(PKG+".routes.emergency_sos_routes")
        family=importlib.import_module(PKG+".routes.family_profiles")
        app=Flask(__name__,template_folder=str(ROOT/"app/templates"))
        app.config.update(TESTING=True,SECRET_KEY="fixture-key")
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
        family.init_family_health(app,connection_factory=self.factory)
        app.extensions["arogya_family_medical_card"]=self.card_store
        # Known optional endpoints; no actual hospital/contact providers are invoked.
        app.add_url_rule("/contacts","emergency_contacts.index",lambda:"fixture")
        app.add_url_rule("/card","medical_card.index",lambda:"fixture")
        app.add_url_rule("/family-card/<profile_id>","family_card.index",lambda profile_id:"fixture")
        app.add_url_rule("/family-contacts/<profile_id>","family_card.contacts",lambda profile_id:"fixture")
        app.add_url_rule("/facilities","hospital_directory.index",lambda:"fixture")
        app.add_url_rule("/facilities/nearby","hospital_directory.nearby",lambda:"fixture")
        route.init_emergency_sos(app)
        self.app,self.route,self.client=app,route,app.test_client()
        self.url="/patient/emergency-sos/"

    def login(self,uid=1):
        with self.client.session_transaction() as session:
            session.clear()
            session["_user_id"]=str(uid)
            session["_fresh"]=True

    def token(self):
        response=self.client.get(self.url)
        self.assertEqual(response.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',response.get_data(as_text=True)).group(1)

    def record(self,scope="self",**changes):
        data=dict(scope=scope,action="call_practice",confirm_practice="yes",csrf_token=self.token())
        data.update(changes)
        return self.client.post(self.url+"practice",data=data)

    def test_registration_auth_role_csrf(self):
        self.assertIn("arogya_emergency_sos",self.app.extensions)
        with self.assertRaises(RuntimeError):
            self.route.init_emergency_sos(self.app)
        self.assertEqual(self.client.get(self.url).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code,403)
        self.login()
        self.assertEqual(self.client.post(self.url+"practice",data={"scope":"self"}).status_code,400)
        self.assertEqual(self.record(confirm_practice="no").status_code,400)
        self.assertEqual(self.record(action="delivered").status_code,400)
        self.assertEqual(self.record(latitude="9.6").status_code,400)
        self.assertEqual(self.record(owner_user_id="2").status_code,400)
        self.assertEqual(self.store.history(1,None),(0,[]))
        self.assertEqual(self.client.get(self.url+"practice").status_code,405)

    def test_get_and_private_links(self):
        self.login()
        r=self.client.get(self.url)
        self.assertEqual(r.status_code,200)
        self.assertIn("no-store",r.headers["Cache-Control"])
        self.assertEqual(r.headers["Referrer-Policy"],"no-referrer")
        for value in (b'href="tel:112"',b'href="/contacts"',b'href="/card"',b'href="/facilities/nearby"'):
            self.assertIn(value,r.data)
        self.assertNotIn(b"Other Owner",r.data)
        self.assertEqual(self.client.get(self.url+"?profile="+self.c).status_code,404)
        self.assertEqual(self.client.get(self.url+"?page=1&page=2").status_code,400)
        self.assertEqual(self.client.get(self.url+"?latitude=9").status_code,400)
        self.assertEqual(self.store.history(1,None),(0,[]))

    def test_family_contacts_and_cross_owner_rejection(self):
        value,errors=card_service.parse_contacts(dict(card_service.blank_contacts(),
            primary_name="Sample Contact",primary_relationship="Parent",primary_phone="0000012345"))
        self.assertFalse(errors)
        self.card_store.save_contacts(1,self.a,0,value)
        self.login()
        r=self.client.get(self.url+"?profile="+self.a)
        self.assertIn(b"Sample Contact",r.data)
        self.assertNotIn(b"0000012345",r.data)
        self.assertIn(("/family-card/"+self.a).encode(),r.data)
        self.assertEqual(self.record(self.c).status_code,404)
        self.assertEqual(self.record(self.a).status_code,303)
        key=self.store.history(1,self.a)[1][0]["event_id"]
        token=self.token()
        for scope in ("self",self.b,self.c):
            self.assertEqual(self.client.post(self.url+"practice/"+key+"/delete",
                data=dict(scope=scope,confirm_delete="yes",csrf_token=token)).status_code,404)
        self.login(2)
        self.assertEqual(self.client.post(self.url+"practice/"+key+"/delete",
            data=dict(scope=self.a,confirm_delete="yes",csrf_token=self.token())).status_code,404)
        self.login()
        self.assertEqual(self.client.post(self.url+"practice/"+key+"/delete",
            data=dict(scope=self.a,confirm_delete="yes",csrf_token=self.token())).status_code,303)
        self.assertEqual(self.store.history(1,self.a),(0,[]))

    def test_storage_failure_does_not_disable_call_link(self):
        self.login()
        with patch.object(self.app.extensions["arogya_emergency_sos"],"history",side_effect=profiles.FamilyStorageError()):
            response=self.client.get(self.url)
            self.assertEqual(response.status_code,200)
            self.assertIn(b"Practice history is unavailable",response.data)
            self.assertIn(b'href="tel:112"',response.data)
        with patch.object(self.app.extensions["arogya_family_health"],"list",side_effect=profiles.FamilyStorageError()):
            response=self.client.get(self.url)
            self.assertEqual(response.status_code,503)
            self.assertIn(b'href="tel:112"',response.data)
