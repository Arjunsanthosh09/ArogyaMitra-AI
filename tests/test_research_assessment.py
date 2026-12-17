"""Phase 17 route integration tests. Real Flask forms + Phase 14–16 services;
fictional fixture, in-memory case store and mock predictor (no MySQL or test split).
Run separately: python -m unittest discover -s tests -p test_research_assessment.py
"""
from __future__ import annotations
import importlib
import re
import sys
import tempfile
import types
import unittest
import uuid
from copy import deepcopy
from functools import wraps
from pathlib import Path

from flask import Flask, abort
from flask_login import LoginManager, UserMixin, current_user
from flask_wtf import CSRFProtect
from jinja2 import ChoiceLoader, DictLoader
from werkzeug.datastructures import MultiDict
import test_adaptive_questioning as prior

ROOT=Path(__file__).resolve().parents[1]
# Load the route without executing the student's app factory or connecting to MySQL.
def load_route():
    names=("app","app.routes","app.models","app.services","app.utils","app.utils.decorators",
           "app.routes.research_assessment","app.models.research_assessment",
           "app.services.research_assessment_flow","app.services.research_assessment_report")
    saved={k:sys.modules.pop(k,None) for k in names}
    try:
        for name in names[:5]:
            p=types.ModuleType(name);p.__path__=[str(ROOT.joinpath(*name.split(".")))];sys.modules[name]=p
        d=types.ModuleType("app.utils.decorators")
        def role_required(role):
            def decorator(fn):
                @wraps(fn)
                def wrapped(*args,**kwargs):
                    if current_user.role!=role:abort(403)
                    return fn(*args,**kwargs)
                return wrapped
            return decorator
        d.role_required=role_required;sys.modules[d.__name__]=d
        r=importlib.import_module("app.routes.research_assessment")
        return r,sys.modules["app.services.research_assessment_flow"],sys.modules["app.models.research_assessment"]
    finally:
        for key in names:
            sys.modules.pop(key,None)
            if saved[key] is not None:sys.modules[key]=saved[key]

route,flow,model_store=load_route()
BASE="/patient/ai-assessment/"
class MemoryStore:
    def __init__(self):self.records={}
    def create(self,owner,state):
        cid=uuid.uuid4().hex
        self.records[(owner,cid)]=dict(case_id=cid,state=deepcopy(state),stage=state["stage"],version=1,
            created_at="2026-12-16 10:00:00",updated_at="2026-12-16 10:00:00")
        return cid
    def get(self,owner,cid):return deepcopy(self.records.get((owner,cid)))
    def list(self,owner):return [deepcopy(r) for (u,_),r in self.records.items() if u==owner]
    def save(self,owner,cid,version,state):
        r=self.records[(owner,cid)]
        if r["version"]!=version:raise route.CaseConflict("stale")
        r.update(state=deepcopy(state),stage=state["stage"],version=version+1)
    def delete(self,owner,cid,version):
        r=self.records[(owner,cid)]
        if r["version"]!=version:raise route.CaseConflict("stale")
        del self.records[(owner,cid)]

class Account(UserMixin):
    def __init__(self,uid):
        self.id=uid;self.role="doctor" if uid=="3" else "patient";self.full_name="Test account"

class MockPredictor(prior.FakeModel):
    def predict(self,**kwargs):
        r=super().predict(**kwargs)
        if self.status=="research_rule_satisfied":
            r.update(model_confidence=.95,agreement_votes=6,normalized_entropy=.12,probability_margin=.9,
                     source_model="toy_model",explanation={"status":"available_research_only",
                     "effects":[{"evidence_group":"Toy symptom","score_delta":.24,"direction":"score_decreased"}]})
        return r

def make_app(fixture):
    ex,md,mf,stats,_,_=fixture
    app=Flask(__name__,template_folder=str(ROOT/"app/templates"),static_folder=str(ROOT/"app/static"))
    app.config.update(TESTING=True,SECRET_KEY="fixture-secret-not-for-deployment",WTF_CSRF_ENABLED=True)
    # Test scaffold only; the real project uses its existing patient/base.html.
    stub='<!doctype html><html><head><meta name="viewport" content="width=device-width, initial-scale=1"><title>{% block title %}{% endblock %}</title>{% block extra_css %}{% endblock %}<style>body{font-family:Arial;margin:0;background:#f1f5f5;color:#182b2b}main{max-width:1160px;margin:auto;padding:24px}</style></head><body><main>{% for m in get_flashed_messages() %}<p>{{ m }}</p>{% endfor %}{% block content %}{% endblock %}</main></body></html>'
    app.jinja_loader=ChoiceLoader([DictLoader({"patient/base.html":stub}),app.jinja_loader])
    lm=LoginManager(app);lm.session_protection=None
    lm.user_loader(lambda uid:Account(uid) if uid in ("1","2","3") else None)
    CSRFProtect(app)
    predictor=MockPredictor("research_rule_satisfied");triage=prior.triage.TriageService()
    adapt=prior.adaptive.AdaptiveQuestioningService(ex,triage,predictor,stats_path=stats,manifest_path=mf,expected_rows=196)
    assert adapt.available
    store=MemoryStore()
    app.extensions.update(arogya_adaptive_questioning=adapt,arogya_triage_service=triage,arogya_research_case_store=store)
    route.init_research_assessment(app);app.register_blueprint(route.research_assessment_bp)
    return app,store,predictor,triage

def login(client,uid="1"):
    with client.session_transaction() as s:s["_user_id"]=uid;s["_fresh"]=True

def token(response):
    return re.search(r'name="csrf_token" value="([^"]+)"',response.get_data(as_text=True)).group(1)

class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.tmp.cleanup)
        cls.fixture=prior.fixture(cls.tmp.name)

    def setUp(self):
        self.app,self.store,self.predictor,self.triage=make_app(self.fixture)
        self.client=self.app.test_client();login(self.client)
        self.no={"flag__"+q["id"]:"no" for q in self.triage.questions()}

    def new(self,text="I have cough"):
        r=self.client.post(BASE+"new",data=dict(csrf_token=token(self.client.get(BASE)),age="35",sex="F",symptoms=text,simulated_consent="yes"))
        self.assertEqual(r.status_code,303)
        self.cid=r.location.rsplit("/",1)[-1];self.url=BASE+self.cid
        return self.cid

    def record(self):return self.store.get("1",self.cid)
    def state(self):return self.record()["state"]
    def post(self,action,data=None,version=None):
        r=self.client.get(self.url);self.assertEqual(r.status_code,200)
        form=MultiDict(data or {})
        form.add("csrf_token",token(r));form.add("version",str(self.record()["version"] if version is None else version))
        return self.client.post(self.url+"/"+action,data=form)

    def questions(self):
        self.new();self.assertEqual(self.post("screen",self.no).status_code,303)
        self.assertEqual(self.state()["stage"],"review")
        self.assertEqual(self.post("review",{"reviewed":"yes"}).status_code,303)
        self.assertEqual(self.state()["stage"],"question")

    def accepted(self):
        self.questions()
        for _ in range(25):
            st=self.state()
            if st["stage"]!="question":break
            q=st["next_question"]
            if q["type"]=="B":v="yes"
            else:v=next((o["value"] for o in q["options"] if not o["is_default"]),q["options"][0]["value"])
            self.assertEqual(self.post("answer",{"question_id":q["id"],"answer":v}).status_code,303)
        self.assertEqual(self.state()["stage"],"result")

    def test_login_and_roles(self):
        anon=self.app.test_client();self.assertEqual(anon.get(BASE).status_code,401)
        login(anon,"3");self.assertEqual(anon.get(BASE).status_code,403)

    def test_consent_and_csrf(self):
        self.assertEqual(self.client.post(BASE+"new",data={}).status_code,400)
        self.client.post(BASE+"new",data=dict(csrf_token=token(self.client.get(BASE)),age="35",sex="F"))
        self.assertEqual(self.store.list("1"),[])

    def test_creation_and_no_early_invocation(self):
        self.new();self.assertEqual(self.state()["stage"],"screening")
        self.assertEqual(self.predictor.calls,[])
        self.assertIn(b"no-store",self.client.get(self.url).headers["Cache-Control"].encode())

    def test_emergency_duplicate_positive_blocks(self):
        self.new("fictional text");d=MultiDict(self.no);d.add("flag__choking","yes")
        self.assertEqual(self.post("screen",d).status_code,303)
        self.assertEqual(self.state()["stage"],"blocked");self.assertIsNone(self.state()["result"]["prediction"])
        self.assertNotIn("text",self.state());self.assertEqual(self.predictor.calls,[])
        self.assertNotIn(b"Toy condition",self.client.get(self.url).data)

    def test_missing_unknown_blocks(self):
        self.new();self.post("screen",{"flag__breathing_difficulty":"unknown"})
        self.assertEqual(self.state()["stage"],"screening");self.assertEqual(self.predictor.calls,[])

    def test_review_and_question_no_auto_encoding(self):
        self.questions();self.assertEqual(self.state()["next_question"]["id"],"E_2")
        self.assertEqual(self.state()["evidence_answers"],{});self.assertEqual(self.predictor.calls,[])

    def test_wrong_question_and_stale_version(self):
        self.questions();v=self.record()["version"]
        self.assertEqual(self.post("answer",{"question_id":"E_999","answer":"yes"}).status_code,409)
        self.assertEqual(self.post("answer",{"question_id":"E_2","answer":"yes"},v-1).status_code,409)
        self.assertEqual(self.state()["evidence_answers"],{})

    def test_too_little_evidence_abstains(self):
        self.questions();self.post("finish")
        self.assertEqual(self.state()["stage"],"abstained");self.assertEqual(self.predictor.calls,[])
        self.assertIsNone(self.state()["result"]["prediction"])

    def test_clear_result_pdf_history(self):
        self.accepted();s=self.state()
        self.assertTrue(self.predictor.calls);self.assertNotIn("text",s);self.assertNotIn("evidence_answers",s)
        self.assertEqual(s["result"]["prediction"]["candidates"][0]["condition"],"Toy condition")
        html=self.client.get(self.url);self.assertEqual(html.status_code,200);self.assertIn(b"Toy condition",html.data)
        report=self.client.get(self.url+"/report")
        self.assertEqual(report.status_code,200);self.assertTrue(report.data.startswith(b"%PDF"))
        self.assertIn("no-store",report.headers["Cache-Control"])
        self.assertIn(self.cid[:10].upper().encode(),self.client.get(BASE).data)

    def test_owner_isolation_and_delete(self):
        self.new();other=self.app.test_client();login(other,"2")
        self.assertEqual(other.get(self.url).status_code,404);self.assertEqual(other.get(self.url+"/report").status_code,404)
        self.assertEqual(other.post(self.url+"/delete",data=dict(csrf_token=token(other.get(BASE)),version="1",confirm_delete="yes")).status_code,404)
        self.assertEqual(self.post("delete",{"confirm_delete":"yes"}).status_code,303)
        self.assertEqual(self.client.get(self.url).status_code,404)

    def test_recheck_blocks_positive(self):
        self.questions();self.post("recheck");self.assertEqual(self.state()["stage"],"screening")
        self.post("screen",{"flag__choking":"yes"});self.assertEqual(self.state()["stage"],"blocked")
        self.assertEqual(self.predictor.calls,[])

    def test_invalid_answer_and_unfinished_pdf(self):
        self.questions();self.assertEqual(self.client.get(self.url+"/report").status_code,409)
        self.post("answer",{"question_id":"E_2","answer":"invalid"})
        self.assertEqual(self.state()["evidence_answers"],{})

    def test_clean_result_rejects_invalid(self):
        p=dict(status="research_rule_satisfied",research_only=True,clinical_use_permitted=False,
               research_candidates=[dict(condition="test",model_score=float("nan"))])
        self.assertIsNone(flow.clean_prediction(p));p["research_candidates"][0]["model_score"]=.5
        self.assertIsNotNone(flow.clean_prediction(p));p["clinical_use_permitted"]=True
        self.assertIsNone(flow.clean_prediction(p))

    def test_store_settings_and_state(self):
        s=model_store.connection_settings(dict(RESEARCH_DB_CONFIG=dict(user="test",password="",database="test")))
        self.assertEqual(s["password"],"");self.assertEqual(s["port"],3306)
        self.assertEqual(model_store.owner_id("12"),12)
        self.assertRaises(model_store.CaseStoreError,model_store.encode_state,{"stage":"bad"})

if __name__=="__main__":unittest.main()
