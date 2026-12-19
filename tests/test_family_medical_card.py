"""Family medical card tests: SQLite adapter and Flask routes when installed.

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
PKG = "_family_card_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
svc = importlib.import_module(PKG + ".services.family_medical_history_service")
profile_svc = importlib.import_module(PKG + ".services.family_profile_service")
repo = importlib.import_module(PKG + ".models.family_medical_history_model")
parent_repo = importlib.import_module(PKG + ".models.family_profile")

cards = importlib.import_module(PKG + ".models.family_medical_card")
projection = importlib.import_module(PKG + ".services.family_medical_card_service")
pdf = importlib.import_module(PKG + ".services.family_medical_card_pdf")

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
                    CREATE TABLE family_medical_cards(
                        profile_id TEXT PRIMARY KEY REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                        primary_name TEXT, primary_relationship TEXT, primary_phone TEXT,
                        alternate_name TEXT, alternate_relationship TEXT, alternate_phone TEXT,
                        version INTEGER DEFAULT 1, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE medical_history(id INTEGER PRIMARY KEY, description TEXT);
                    INSERT INTO medical_history VALUES (1, 'Personal fixture remains unchanged');
                """).close()
        self.parent = parent_repo.FamilyProfileStore(lambda: Connection(self.db))
        self.history = repo.FamilyHistoryStore(lambda: Connection(self.db))
        self.cards = cards.FamilyMedicalCardStore(lambda: Connection(self.db))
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


CONTACT = dict(projection.blank_contacts(), primary_name="Demo Contact", primary_relationship="Sibling",
               primary_phone="0000000000", alternate_name="Demo Alternate",
               alternate_relationship="Parent", alternate_phone="+00 0000 0000")


class ValidationTests(unittest.TestCase):
    def test_two_contacts_and_clear(self):
        value, errors = projection.parse_contacts(CONTACT)
        self.assertFalse(errors)
        self.assertEqual(value.primary_phone, "0000000000")
        self.assertEqual(projection.canonical_contacts(value), value)
        empty, errors = projection.parse_contacts(projection.blank_contacts())
        self.assertFalse(errors)
        self.assertIsNone(empty.primary_name)
        self.assertIsNone(empty.alternate_phone)

    def test_partial_or_invalid_contact_rejected(self):
        for k, v in [("primary_name",""), ("primary_relationship",""), ("primary_phone","123"),
                     ("primary_phone","tel:1234567890"), ("primary_name","A"*81),
                     ("primary_relationship","Demo\ntext"), ("alternate_name","\u202eDanger"),
                     ("primary_phone","0"*16), ("primary_phone",123), ("owner_id",2)]:
            with self.subTest(k=k,v=v):
                self.assertIsNone(projection.parse_contacts(dict(CONTACT, **{k:v}))[0])

    def test_version_zero_and_overflow(self):
        self.assertEqual(projection.parse_card_version("0"),0)
        self.assertEqual(projection.parse_card_version("1"),1)
        for v in ("", "-1", "1.0", "9999999999", "x", True):
            with self.assertRaises(ValueError):
                projection.parse_card_version(v)


class StoreTests(Fixture):
    def input(self, raw=CONTACT):
        value, errors = projection.parse_contacts(raw)
        self.assertFalse(errors)
        return value

    def test_live_projection_and_no_private_notes(self):
        record_id = self.history.create_record(1,self.a,self.record(notes="PRIVATE-NOTES",title="Demo allergy record"))
        self.history.create_record(1,self.b,self.record(title="SIBLING-ONLY"))
        self.cards.save_contacts(1,self.a,0,self.input())
        card = projection.build_card(*self.cards.get_snapshot(1,self.a))
        self.assertEqual(card["name"],"Demo Parent")
        self.assertEqual(card["record_count"],1)
        self.assertEqual(card["groups"][0]["records"][0]["title"],"Demo allergy record")
        self.assertEqual(card["groups"][0]["records"][0]["status"],"Unknown")
        self.assertEqual(card["blood_group"],"Not recorded")
        self.assertEqual(len(card["contacts"]),2)
        self.assertNotIn("PRIVATE-NOTES",str(card))
        self.assertNotIn("SIBLING-ONLY",str(card))
        self.history.update_record(1,self.a,record_id,1,self.record(title="Updated record",status="resolved"))
        updated = projection.build_card(*self.cards.get_snapshot(1,self.a))
        self.assertEqual(updated["groups"][0]["records"][0]["title"],"Updated record")
        self.assertEqual(updated["groups"][0]["records"][0]["status"],"Resolved")
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Personal fixture remains unchanged",)])

    def test_owner_scope(self):
        self.cards.save_contacts(1,self.a,0,self.input())
        for call in (lambda:self.cards.get_contacts(2,self.a),
                     lambda:self.cards.get_snapshot(2,self.a),
                     lambda:self.cards.save_contacts(2,self.a,1,self.input())):
            with self.assertRaises(parent_repo.FamilyNotFound):
                call()
        self.assertIsNone(self.cards.get_contacts(1,self.b)[1])
        self.assertIsNone(self.cards.get_contacts(2,self.c)[1])

    def test_version_create_update_clear(self):
        self.assertIsNone(self.cards.get_contacts(1,self.a)[1])
        self.cards.save_contacts(1,self.a,0,self.input())
        for v in (0,2):
            with self.assertRaises(parent_repo.FamilyConflict):
                self.cards.save_contacts(1,self.a,v,self.input())
        self.cards.save_contacts(1,self.a,1,self.input(projection.blank_contacts()))
        row=self.cards.get_contacts(1,self.a)[1]
        self.assertEqual(row["version"],2)
        self.assertIsNone(row["primary_name"])
        self.assertEqual(projection.build_card(*self.cards.get_snapshot(1,self.a))["contacts"],[])

    def test_profile_delete_cascade(self):
        for owner, profile in ((1,self.a),(1,self.b),(2,self.c)):
            self.cards.save_contacts(owner,profile,0,self.input())
        self.parent.delete(1,self.a,1)
        self.assertEqual(self.sql("SELECT profile_id FROM family_medical_cards WHERE profile_id=?",(self.a,)),[])
        self.assertIsNotNone(self.cards.get_contacts(1,self.b)[1])
        self.assertIsNotNone(self.cards.get_contacts(2,self.c)[1])

    def test_failure_rolls_back(self):
        self.cards.save_contacts(1,self.a,0,self.input())
        self.sql("""CREATE TRIGGER fail_contact BEFORE UPDATE ON family_medical_cards
                     BEGIN SELECT RAISE(ABORT,'fixture error'); END""")
        with self.assertRaises(parent_repo.FamilyStorageError):
            self.cards.save_contacts(1,self.a,1,self.input(projection.blank_contacts()))
        self.assertEqual(self.cards.get_contacts(1,self.a)[1]["version"],1)

    def test_projection_rejects_cross_profile_data(self):
        profile, records, row = self.cards.get_snapshot(1,self.a)
        with self.assertRaises(ValueError):
            projection.build_card(profile,[{"profile_id":self.b}],None)
        with self.assertRaises(ValueError):
            projection.build_card(profile,[],{"profile_id":self.b})

    def test_age_zero_and_no_entries(self):
        zero=self.parent.create(1,profile_svc.ProfileInput("Sample Child","child",0,"not_specified",None))
        card=projection.build_card(*self.cards.get_snapshot(1,zero))
        self.assertEqual(card["age"],"0 years")
        self.assertEqual(card["record_count"],0)
        self.assertTrue(all(not group["records"] for group in card["groups"]))


HAS_JINJA = importlib.util.find_spec("jinja2") is not None

@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(Fixture):
    def test_variants_and_escaping(self):
        from jinja2 import Environment, ChoiceLoader, DictLoader, FileSystemLoader, select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),
                    FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kwargs:"/"+endpoint,csrf_token=lambda:"fixture")
        template=env.get_template("family/family_medical_card.html")
        self.history.create_record(1,self.a,self.record(title="Demo <script> & test",notes="PRIVATE-NOTES"))
        card=projection.build_card(*self.cards.get_snapshot(1,self.a))
        html=template.render(page="card",card=card,slots=projection.CONTACT_SLOTS)
        self.assertIn("&lt;script&gt;",html)
        self.assertNotIn("PRIVATE-NOTES",html)
        self.assertIn("Download PDF",html)
        self.assertIn('name="csrf_token"',html)
        printed=template.render(page="print",card=card,slots=projection.CONTACT_SLOTS)
        self.assertIn("Ctrl+P",printed)
        self.assertNotIn("Download PDF",printed)
        self.assertNotIn("PRIVATE-NOTES",printed)
        profile,row=self.cards.get_contacts(1,self.a)
        html=template.render(page="contacts",profile=profile,form_data=CONTACT,errors={"primary_name":"Sample error"},
                             slots=projection.CONTACT_SLOTS,version=0)
        self.assertIn("Sample error",html)
        self.assertIn("Save contacts",html)
        self.assertIn("Medical card unavailable",template.render(page="error",error="Fixture"))

    def test_profile_links_preserve_existing_features(self):
        from jinja2 import Environment, ChoiceLoader, DictLoader, FileSystemLoader
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),
                    FileSystemLoader(str(ROOT/"app/templates"))]))
        env.globals.update(url_for=lambda endpoint,**kwargs:"/"+endpoint,csrf_token=lambda:"fixture")
        p=self.parent.get(1,self.a)
        html=env.get_template("family/profiles.html").render(page="detail",profile=p,relationships=profile_svc.RELATIONSHIPS,
             genders=profile_svc.GENDERS,family_card_enabled=True,family_history_enabled=True,family_assessment_enabled=True)
        for url in ("family_card.index","family_history.index","family_assessment.index"):
            self.assertIn(url,html)


HAS_REPORTLAB = importlib.util.find_spec("reportlab") is not None

@unittest.skipUnless(HAS_REPORTLAB,"ReportLab required")
class PDFTests(Fixture):
    def test_valid_pdf_and_many_records(self):
        for i in range(100):
            self.history.create_record(1,self.a,self.record(title=f"Demo history {i}: "+"Long title "*8,notes="PRIVATE-NOTES"))
        card=projection.build_card(*self.cards.get_snapshot(1,self.a))
        result=pdf.create_card_pdf(card).read()
        self.assertTrue(result.startswith(b"%PDF-"))
        self.assertTrue(result.rstrip().endswith(b"%%EOF"))
        self.assertGreater(len(result),4000)
        self.assertEqual(card["record_count"],100)

    def test_unsupported_script_fails_explicitly(self):
        self.history.create_record(1,self.a,self.record(title="മാതൃക"))
        with self.assertRaises(pdf.CardPDFTextError):
            pdf.create_card_pdf(projection.build_card(*self.cards.get_snapshot(1,self.a)))

    def test_markup_escaped(self):
        self.assertEqual(pdf._pdf_text("Sample <b> & text"),"Sample &lt;b&gt; &amp; text")
        self.history.create_record(1,self.a,self.record(title="Sample <b> & text"))
        self.assertTrue(pdf.create_card_pdf(projection.build_card(*self.cards.get_snapshot(1,self.a))).read().startswith(b"%PDF-"))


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
                    if not current_user.is_authenticated or current_user.role!=role:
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
        history=importlib.import_module(PKG+".routes.family_medical_history_routes")
        self.module=importlib.import_module(PKG+".routes.family_medical_card_routes")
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
        history.init_family_history(app)
        self.module.init_family_medical_card(app)
        self.app=app
        self.client=app.test_client()
        self.url="/patient/family-health/"+self.a+"/medical-card/"

    def login(self,uid):
        with self.client.session_transaction() as session:
            session.clear()
            session["_user_id"]=str(uid)
            session["_fresh"]=True

    def token(self,url=None):
        import re
        response=self.client.get(url or self.url)
        self.assertEqual(response.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',response.get_data(as_text=True)).group(1)

    def test_auth_role_and_csrf(self):
        self.assertEqual(self.client.get(self.url).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code,403)
        self.login(1)
        self.assertEqual(self.client.post(self.url+"contacts",data=CONTACT).status_code,400)
        self.assertEqual(self.client.post(self.url+"download",data={"confirm_export":"yes"}).status_code,400)
        self.assertIsNone(self.cards.get_contacts(1,self.a)[1])

    def test_contacts_validation_and_stale(self):
        self.login(1)
        token=self.token(self.url+"contacts")
        form=dict(CONTACT,csrf_token=token,version="0")
        self.assertEqual(self.client.post(self.url+"contacts",data=form).status_code,400)
        self.assertEqual(self.client.post(self.url+"contacts",data=dict(form,simulated_consent="yes",profile_id=self.c)).status_code,400)
        self.assertEqual(self.client.post(self.url+"contacts",data=dict(form,simulated_consent="yes")).status_code,303)
        self.assertEqual(self.client.post(self.url+"contacts",data=dict(form,simulated_consent="yes")).status_code,409)
        self.assertIn(b"Demo Contact",self.client.get(self.url).data)

    def test_private_card_and_print(self):
        self.login(1)
        self.history.create_record(1,self.a,self.record(notes="PRIVATE-NOTES"))
        for path in (self.url,self.url+"print"):
            response=self.client.get(path)
            self.assertEqual(response.status_code,200)
            self.assertIn("no-store",response.headers["Cache-Control"])
            self.assertIn(FORM["title"].encode(),response.data)
            self.assertNotIn(b"PRIVATE-NOTES",response.data)
        self.assertEqual(self.client.get(self.url+"download").status_code,405)
        self.assertEqual(self.client.post(self.url+"download",data={"csrf_token":self.token()}).status_code,303)

    @unittest.skipUnless(HAS_REPORTLAB,"ReportLab required")
    def test_download(self):
        self.login(1)
        response=self.client.post(self.url+"download",data={"csrf_token":self.token(),"confirm_export":"yes"})
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.mimetype,"application/pdf")
        self.assertIn("attachment",response.headers["Content-Disposition"])
        self.assertIn("no-store",response.headers["Cache-Control"])
        self.assertTrue(response.data.startswith(b"%PDF-"))

    def test_cross_owner_endpoints(self):
        self.login(2)
        own="/patient/family-health/"+self.c+"/medical-card/"
        token=self.token(own)
        for path in (self.url,self.url+"contacts",self.url+"print"):
            self.assertEqual(self.client.get(path).status_code,404)
        self.assertEqual(self.client.post(self.url+"contacts",data=dict(CONTACT,csrf_token=token,version="0",simulated_consent="yes")).status_code,404)
        self.assertEqual(self.client.post(self.url+"download",data={"csrf_token":token,"confirm_export":"yes"}).status_code,404)

    def test_profile_link_and_duplicate_initialization(self):
        self.login(1)
        response=self.client.get("/patient/family-health/"+self.a)
        self.assertIn(self.url.encode(),response.data)
        with self.assertRaises(RuntimeError):
            self.module.init_family_medical_card(self.app)


if __name__=="__main__":
    unittest.main()
