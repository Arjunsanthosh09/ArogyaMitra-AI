"""Family assessment tests: temporary SQLite adapter; real Flask/CSRF tests when installed.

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
PKG = "_family_assessment_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
svc = importlib.import_module(PKG + ".services.family_medical_history_service")
profile_svc = importlib.import_module(PKG + ".services.family_profile_service")
repo = importlib.import_module(PKG + ".models.family_medical_history_model")
parent_repo = importlib.import_module(PKG + ".models.family_profile")

assessment=importlib.import_module(PKG+".models.family_assessment")
flow=importlib.import_module(PKG+".services.research_assessment_flow")
urgency=importlib.import_module(PKG+".services.research_urgency")
presentation=importlib.import_module(PKG+".services.family_assessment_presentation")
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
                    CREATE TABLE family_assessments(
                        case_id TEXT PRIMARY KEY,
                        profile_id TEXT NOT NULL REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                        stage TEXT NOT NULL, state_json TEXT NOT NULL, show_history INTEGER DEFAULT 0,
                        version INTEGER DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE research_assessments(case_id TEXT PRIMARY KEY, stage TEXT);
                    INSERT INTO research_assessments VALUES ('personal','screening');
                    CREATE TABLE medical_history(id INTEGER PRIMARY KEY, description TEXT);
                    INSERT INTO medical_history VALUES (1, 'Personal fixture remains unchanged');
                """).close()
        self.parent = parent_repo.FamilyProfileStore(lambda: Connection(self.db))
        self.history = repo.FamilyHistoryStore(lambda: Connection(self.db))
        self.cases = assessment.FamilyAssessmentStore(lambda: Connection(self.db))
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



class StoreTests(Fixture):
    def start(self,owner=1,profile=None,age=52,history=False):
        return self.cases.create_case(owner,profile or self.a,flow.start_state(age,"F","Example input"),show_history=history)

    def test_profile_bound_demographics_and_history_opt_in(self):
        key=self.start(history=True)
        row=self.cases.get_case(1,self.a,key)
        self.assertEqual(row["state"]["age"],52)
        self.assertTrue(row["show_history"])
        self.assertNotIn("profile_id",row["state"])
        with self.assertRaises(parent_repo.FamilyConflict):
            self.start(age=53)
        self.assertFalse(self.cases.get_case(1,self.a,self.start())["show_history"])

    def test_unsupported_age(self):
        self.parent.update(1,self.a,1,profile_svc.ProfileInput("Demo Parent","parent",12,"not_specified",None))
        self.assertFalse(assessment.supported_age(12))
        self.assertFalse(assessment.supported_age(None))
        self.assertFalse(assessment.supported_age(110))
        with self.assertRaises(parent_repo.FamilyConflict):
            self.start()

    def test_cross_owner_and_cross_profile(self):
        key=self.start()
        for owner,pid in ((2,self.a),(1,self.b),(2,self.c)):
            with self.assertRaises(parent_repo.FamilyNotFound):
                self.cases.get_case(owner,pid,key)
            with self.assertRaises((parent_repo.FamilyNotFound,parent_repo.FamilyConflict)):
                self.cases.save_case(owner,pid,key,1,flow.start_state(52,"F",""))
            with self.assertRaises((parent_repo.FamilyNotFound,parent_repo.FamilyConflict)):
                self.cases.delete_case(owner,pid,key,1)
        with self.assertRaises(parent_repo.FamilyNotFound):
            self.cases.list_cases(2,self.a)
        self.assertEqual(self.cases.list_cases(1,self.b)[1],[])

    def test_version_and_terminal_immutability(self):
        key=self.start()
        state=self.cases.get_case(1,self.a,key)["state"]
        self.cases.save_case(1,self.a,key,1,state)
        with self.assertRaises(parent_repo.FamilyConflict):
            self.cases.save_case(1,self.a,key,1,state)
        blocked=urgency.finalize_transition(state,flow.terminal(state,"blocked","emergency_warning_reported",
            screening={"triggered_rules":[{"label":"Sample warning"}]}),confirmed_simulated_input=True)
        self.cases.save_case(1,self.a,key,2,blocked)
        row=self.cases.get_case(1,self.a,key)
        self.assertEqual(row["stage"],"blocked")
        self.assertIsNone(row["state"]["result"]["prediction"])
        self.assertNotIn("text",row["state"])
        self.assertNotIn("evidence_answers",row["state"])
        self.assertEqual(urgency.terminal_urgency(row["state"],confirmed_simulated_input=True)["category"],"emergency")
        with self.assertRaises(parent_repo.FamilyConflict):
            self.cases.save_case(1,self.a,key,3,state)
        self.cases.delete_case(1,self.a,key,3)
        self.assertEqual(self.cases.list_cases(1,self.a)[1],[])

    def test_gate_and_redaction(self):
        state=flow.start_state(52,"F","test")
        for bad in (dict(state,stage="result"),dict(state,stage="blocked"),
                    dict(flow.terminal(state,"unavailable","model_unavailable"),text="draft")):
            with self.assertRaises(parent_repo.FamilyStorageError):
                assessment.encode_state(bad)
        self.assertIn("not clinically validated",presentation.urgency_view(
            urgency.classify({}, warning_status="no", accepted_result=False,confirmed_simulated_input=True))["limitation"])

    def test_result_gate_preserved(self):
        from hashlib import sha256
        import json
        state=flow.start_state(52,"F","test")
        prediction={"candidates":[{"condition":"Demo candidate","score":0.8}],"confidence":0.8,
                    "agreement_votes":4,"margin":0.2,"entropy":0.3,"source_model":"demo","effects":[]}
        done=flow.terminal(state,"result","research_assessment_ready",prediction)
        digest=sha256(json.dumps(done["result"],ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
        done["unified_gate"]=dict(phase="19.2",warning_status="no_configured_warning_reported",
            research_only=True,clinical_use_permitted=False,model_invoked=True,result_sha256=digest)
        self.assertIn("Demo candidate",assessment.encode_state(done))
        done["result"]["prediction"]["candidates"][0]["score"]=0.99
        with self.assertRaises(parent_repo.FamilyStorageError):
            assessment.encode_state(done)

    def test_limit_and_profile_cascade(self):
        from unittest.mock import patch
        with patch.object(assessment,"MAX_CASES",2):
            self.start()
            self.start()
            with self.assertRaises(parent_repo.FamilyLimit):
                self.start()
        sibling=self.start(profile=self.b,age=20)
        other=self.start(owner=2,profile=self.c,age=45)
        self.parent.delete(1,self.a,1)
        self.assertEqual(self.sql("SELECT COUNT(*) FROM family_assessments"),[(2,)])
        self.assertEqual(self.cases.get_case(1,self.b,sibling)["case_id"],sibling)
        self.assertEqual(self.cases.get_case(2,self.c,other)["case_id"],other)
        self.assertEqual(self.sql("SELECT stage FROM research_assessments"),[("screening",)])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM medical_history"),[(1,)])

    def test_size_limit_and_rollback(self):
        with self.assertRaises(parent_repo.FamilyStorageError):
            assessment.encode_state(flow.start_state(52,"F","x"*160001))
        key=self.start()
        self.sql("""CREATE TRIGGER reject_case BEFORE UPDATE ON family_assessments
                    BEGIN SELECT RAISE(ABORT,'fixture failure'); END""")
        with self.assertRaises(parent_repo.FamilyStorageError):
            self.cases.save_case(1,self.a,key,1,flow.start_state(52,"F","new"))
        self.assertEqual(self.cases.get_case(1,self.a,key)["version"],1)


HAS_JINJA=importlib.util.find_spec("jinja2") is not None
HAS_PDF=importlib.util.find_spec("reportlab") is not None

@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_home_and_blocked_pages(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),
                    FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda ep,**args:"/"+ep,csrf_token=lambda:"fixture")
        template=env.get_template("family/family_assessment.html")
        profile=dict(profile_id="a"*32,display_name="Demo Parent",age_years=52)
        ctx=dict(profile=profile,disclaimer=presentation.DISCLAIMER,stage_labels=presentation.STAGE_LABELS,context_labels=flow.CONTEXT_LABELS)
        text=template.render(page="home",available=True,eligible=True,max_cases=50,history=[],**ctx)
        self.assertIn("Demo Parent",text)
        self.assertIn('name="simulated_consent"',text)
        self.assertNotIn('name="age"',text)
        self.assertIn('name="show_history"',text)
        st=flow.start_state(52,"F","do not show draft")
        done=urgency.finalize_transition(st,flow.terminal(st,"blocked","emergency_warning_reported"),confirmed_simulated_input=True)
        result=template.render(page="case",state=done,record=dict(case_id="b"*32,version=2,show_history=True),
                               terminal=True,urgency=presentation.urgency_view(urgency.terminal_urgency(done,confirmed_simulated_input=True)),
                               hospitals_available=False,**ctx)
        self.assertIn("Emergency warning reported",result)
        self.assertNotIn("do not show draft",result)
        self.assertNotIn("Highest model score",result)
        self.assertNotIn("Family medical history</h2>",result)


@unittest.skipUnless(HAS_PDF,"ReportLab required")
class PDFTests(unittest.TestCase):
    def test_blocked_report(self):
        pdf=importlib.import_module(PKG+".services.family_assessment_report")
        state=flow.start_state(52,"F","private draft")
        done=urgency.finalize_transition(state,flow.terminal(state,"blocked","emergency_warning_reported"),
                                         confirmed_simulated_input=True)
        record=dict(case_id="b"*32,profile_id="a"*32,created_at="2026-12-19",stage="blocked",state=done)
        output=pdf.create_family_pdf(record).getvalue()
        self.assertTrue(output.startswith(b"%PDF"))
        with self.assertRaises(ValueError):
            pdf.create_family_pdf(dict(record,state=state))


HAS_FLASK=all(importlib.util.find_spec(m) is not None for m in ("flask","flask_login","flask_wtf"))
@unittest.skipUnless(HAS_FLASK and HAS_PDF,"Flask, Flask-Login, Flask-WTF and ReportLab required")
class RouteTests(Fixture):
    def setUp(self):
        super().setUp()
        from flask import Flask,abort
        from flask_login import LoginManager,UserMixin,current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader,DictLoader
        from unittest.mock import Mock

        def role_required(role):
            def deco(fn):
                @wraps(fn)
                def wrapped(*args,**kwargs):
                    if not current_user.is_authenticated or current_user.role!=role:abort(403)
                    return fn(*args,**kwargs)
                return wrapped
            return deco

        utils=types.ModuleType(PKG+".utils");utils.__path__=[]
        sys.modules[utils.__name__]=utils
        dec=types.ModuleType(PKG+".utils.decorators");dec.role_required=role_required
        sys.modules[dec.__name__]=dec
        self.module=importlib.import_module(PKG+".routes.family_assessment_routes")
        family=importlib.import_module(PKG+".routes.family_profiles")
        history=importlib.import_module(PKG+".routes.family_medical_history_routes")
        app=Flask(__name__,template_folder=str(ROOT/"app/templates"))
        app.config.update(TESTING=True,SECRET_KEY="fixture-secret",RESEARCH_MEDICAL_CATALOG_ENABLED=True)
        CSRFProtect(app)
        lm=LoginManager(app);lm.session_protection=None

        class User(UserMixin):
            def __init__(self,uid):
                self.id=uid;self.role="doctor" if uid=="3" else "patient"

        @lm.user_loader
        def load(uid):return User(uid) if uid in {"1","2","3"} else None

        app.jinja_loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),app.jinja_loader])
        family.init_family_health(app,connection_factory=lambda:Connection(self.db))
        history.init_family_history(app)
        self.module.init_family_assessment(app)
        self.triage=Mock(available=True)
        self.triage.questions.return_value=[dict(id="fixture",label="Sample warning",question="Sample warning?")]
        self.adapt=Mock(available=True,ranker=types.SimpleNamespace(catalog={}))
        self.unified=Mock()
        app.extensions["arogya_triage_service"]=self.triage
        app.extensions["arogya_adaptive_questioning"]=self.adapt
        app.extensions["arogya_unified_assessment"]=self.unified
        self.client=app.test_client()
        self.app=app
        self.url="/patient/family-health/"+self.a+"/assessment/"

    def login(self,uid):
        with self.client.session_transaction() as session:
            session.clear();session["_user_id"]=str(uid);session["_fresh"]=True

    def token(self,url=None):
        import re
        response=self.client.get(url or self.url)
        self.assertEqual(response.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',response.get_data(as_text=True)).group(1)

    def start(self,**kwargs):
        form=dict(csrf_token=self.token(),simulated_consent="yes",sex="F",symptoms="Sample")
        form.update(kwargs)
        response=self.client.post(self.url+"new",data=form)
        self.assertEqual(response.status_code,303)
        return response.headers["Location"]

    def test_auth_and_csrf(self):
        self.assertEqual(self.client.get(self.url).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code,403)
        self.login(1)
        self.assertEqual(self.client.post(self.url+"new",data={"sex":"F"}).status_code,400)
        self.assertEqual(self.cases.list_cases(1,self.a)[1],[])

    def test_consent_and_age_tampering(self):
        self.login(1)
        self.start(simulated_consent="")
        self.assertEqual(self.cases.list_cases(1,self.a)[1],[])
        response=self.client.post(self.url+"new",data=dict(csrf_token=self.token(),sex="F",simulated_consent="yes",age="99"))
        self.assertEqual(response.status_code,400)
        detail=self.start()
        self.assertIn(self.url,detail)
        self.assertEqual(self.cases.list_cases(1,self.a)[1][0]["stage"],"screening")
        self.assertIn("no-store",self.client.get(detail).headers["Cache-Control"])

    def test_positive_warning_and_pdf(self):
        self.login(1)
        detail=self.start(show_history="yes")
        token=self.token(detail)
        self.triage.screen.return_value={"status":"emergency_warning_reported","triggered_rules":[{"label":"Sample warning"}]}
        resp=self.client.post(detail+"/screen",data=dict(csrf_token=token,version="1",flag__fixture="yes"))
        self.assertEqual(resp.status_code,303)
        self.unified.advance.assert_not_called()
        self.assertEqual(self.cases.list_cases(1,self.a)[1][0]["stage"],"blocked")
        report=self.client.get(detail+"/report")
        self.assertEqual(report.status_code,200)
        self.assertTrue(report.data.startswith(b"%PDF"))
        report.close()

    def test_incomplete_screen_remains_blocked(self):
        self.login(1)
        detail=self.start()
        self.triage.screen.return_value={"status":"screening_incomplete","research_prediction_allowed":False}
        token=self.token(detail)
        self.assertEqual(self.client.post(detail+"/screen",data=dict(csrf_token=token,version="1")).status_code,303)
        self.unified.advance.assert_not_called()
        self.assertEqual(self.cases.list_cases(1,self.a)[1][0]["stage"],"screening")

    def test_profile_isolation_and_no_automatic_history_evidence(self):
        self.login(1)
        self.history.create_record(1,self.a,self.record())
        detail=self.start(show_history="yes")
        self.assertIn(FORM["title"].encode(),self.client.get(detail).data)
        self.assertNotIn(FORM["notes"].encode(),self.client.get(detail).data)
        self.triage.screen.return_value={"status":"no_configured_warning_reported","research_prediction_allowed":True}
        def next_step(state,**kw):
            self.assertNotIn("history_rows",state)
            self.assertEqual(state["evidence_answers"],{})
            self.assertNotIn(FORM["title"],str(state))
            return dict(state,stage="review")
        self.unified.advance.side_effect=next_step
        self.assertEqual(self.client.post(detail+"/screen",data=dict(csrf_token=self.token(detail),version="1",flag__fixture="no")).status_code,303)
        self.assertEqual(self.client.get(detail.replace(self.a,self.b)).status_code,404)
        self.login(2)
        self.assertEqual(self.client.get(detail).status_code,404)
        self.assertEqual(self.client.get(detail+"/report").status_code,404)


if __name__=="__main__":
    unittest.main()
