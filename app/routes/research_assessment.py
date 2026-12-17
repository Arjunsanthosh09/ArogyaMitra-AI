"""Server-rendered Phase 17 assessment flow; no REST endpoints.

Requires existing Flask-Login, role_required('patient') and Flask-WTF CSRFProtect.
Browser only submits explicit choices + version; assessment state is in MySQL.
"""
from __future__ import annotations

from flask import (Blueprint,current_app,render_template,request,redirect,
                   url_for,flash,abort,send_file)
from flask_login import current_user,login_required
from werkzeug.datastructures import MultiDict

from app.utils.decorators import role_required
from app.models.research_assessment import ResearchCaseStore,CaseStoreError,CaseConflict
from app.services.research_assessment_flow import (
    TERMINAL,DISCLAIMER,STAGE_LABELS,CONTEXT_LABELS,ACTIONS,start_state,terminal,
    advance as legacy_advance,validate_answer,refine_location_review)
from app.services.research_assessment_report import create_research_pdf
from app.services.research_care_education import build_research_education
from app.services.research_urgency import (
    urgency_fields, parse_context, finalize_transition, terminal_urgency
)

research_assessment_bp=Blueprint("research_assessment",__name__,url_prefix="/patient/ai-assessment")


def init_research_assessment(app):
    """Call once after init_adaptive_questioning(app). No DB writes during startup."""
    if "arogya_research_case_store" not in app.extensions:
        app.extensions["arogya_research_case_store"]=ResearchCaseStore()
    service=app.extensions.get("arogya_adaptive_questioning")
    if service is not None:refine_location_review(service)


def store():
    return current_app.extensions["arogya_research_case_store"]


def service():
    return current_app.extensions.get("arogya_adaptive_questioning")


def advance(state, adapt, **kwargs):
    unified = current_app.extensions.get("arogya_unified_assessment")
    if current_app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED", False) is True:
        if unified is None:
            return terminal(state, "unavailable", "model_unavailable")
        return unified.advance(state, confirmed_simulated_input=True, **kwargs)
    # Existing research-only assessment remains available when the catalog is disabled.
    return legacy_advance(state, adapt, **kwargs)


def triage():
    return current_app.extensions.get("arogya_triage_service")


def education_for(record, unified_result=None):
    """Read only the authenticated, server-owned case and verified projection."""
    if record["state"]["stage"] != "result":
        return None
    if current_app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED", False) is not True:
        return None
    unified = current_app.extensions.get("arogya_unified_assessment")
    if unified is None:
        return None
    if unified_result is None:
        unified_result = unified.result_for(record, confirmed_simulated_input=True)
    return build_research_education(record, unified_result, labels=unified.labels,
                                    confirmed_simulated_input=True)


def owner():
    return current_user.get_id()


def get_record(case_id):
    record=store().get(owner(),case_id)
    if record is None:abort(404)
    return record


def singleton(name,default=None):
    values=request.form.getlist(name)
    if not values:return default
    if len(values)!=1:abort(400)
    return values[0]


def checked_record(case_id):
    record=get_record(case_id)
    version=singleton("version","")
    if not version.isdigit() or len(version)>10 or int(version)!=record["version"]:
        raise CaseConflict("This case was changed. Reload it and try again.")
    return record


def go(cid):
    return redirect(url_for("research_assessment.case",case_id=cid),code=303)


def save(record,state):
    # Store only the compact research urgency summary on terminal transitions.
    state = finalize_transition(record["state"], state, confirmed_simulated_input=True)
    store().save(owner(),record["case_id"],record["version"],state)
    return go(record["case_id"])


def view(page,**kwargs):
    return render_template("assessment/research_assessment.html",page=page,disclaimer=DISCLAIMER,
        stage_labels=STAGE_LABELS,context_labels=CONTEXT_LABELS,**kwargs)


@research_assessment_bp.after_request
def private_page(response):
    response.headers["Cache-Control"]="no-store, private, max-age=0"
    response.headers["Pragma"]="no-cache"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    return response


@research_assessment_bp.errorhandler(CaseConflict)
def conflict(exc):
    return view("error",error="This assessment changed in another tab. Return to history and reopen it."),409


@research_assessment_bp.errorhandler(CaseStoreError)
def storage_error(exc):
    return view("error",error="Research assessment storage unavailable. Verify the MySQL table and database configuration."),503


@research_assessment_bp.get("/")
@login_required
@role_required("patient")
def index():
    return view("home",history=store().list(owner()),available=bool(service() and service().available))


@research_assessment_bp.post("/new")
@login_required
@role_required("patient")
def new():
    if singleton("simulated_consent")!="yes":
        flash("Confirm that this is a fictional, simulated assessment.","error")
        return redirect(url_for("research_assessment.index"),code=303)
    age=singleton("age","");sex=singleton("sex","");text=singleton("symptoms","")
    if (not age.isascii() or not age.isdigit() or len(age)>3 or not 18<=int(age)<=109
            or sex not in ("M","F") or len(text)>2000):
        flash("Enter a supported simulated adult age, dataset sex category and up to 2,000 characters.","error")
        return redirect(url_for("research_assessment.index"),code=303)
    if not service() or not service().available:
        flash("The research service is unavailable. Check Phase 13–16 setup.","error")
        return redirect(url_for("research_assessment.index"),code=303)
    return go(store().create(owner(),start_state(int(age),sex,text.strip())))


@research_assessment_bp.get("/<case_id>")
@login_required
@role_required("patient")
def case(case_id):
    record=get_record(case_id);state=record["state"]
    engine=triage();adapt=service()
    catalog=getattr(getattr(adapt,"ranker",None),"catalog",{})
    questions=engine.questions() if engine and engine.available else []
    unified = current_app.extensions.get("arogya_unified_assessment")
    # The record was fetched by authenticated owner; never use submitted results.
    unified_result = (unified.result_for(record, confirmed_simulated_input=True)
                      if unified and current_app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED", False) is True
                      and state["stage"] == "result" else None)
    return view("case",record=record,state=state,warning_questions=questions,
                unified_result=unified_result,
                education=education_for(record, unified_result),
                urgency_fields=urgency_fields(),
                urgency=terminal_urgency(state, confirmed_simulated_input=True),
                catalog=catalog,terminal=state["stage"] in TERMINAL,
                available=bool(adapt and adapt.available))


@research_assessment_bp.post("/<case_id>/screen")
@login_required
@role_required("patient")
def screen(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"]!="screening":abort(409)
    engine=triage()
    if not engine or not engine.available:
        return save(record,terminal(state,"unavailable","questioning_unavailable"))
    # Preserve duplicate submitted values: known positive warnings override invalid input.
    provided=MultiDict()
    for key in request.form:
        if key.startswith("flag__"):
            for value in request.form.getlist(key):provided.add(key[6:],value)
    checked=engine.screen(provided)
    if checked["status"]=="emergency_warning_reported":
        return save(record,terminal(state,"blocked",checked["status"],screening=checked))
    # Parse only explicit fictional enum choices. Missing/duplicate means unknown.
    # Do this AFTER emergency override; no context is collected for a blocked case.
    state["urgency_context"] = parse_context(request.form)
    valid_ids={q["id"] for q in engine.questions()}
    state["emergency_answers"]={k:v[0] for k in provided if k in valid_ids
        and len(v:=provided.getlist(k))==1 and v[0] in ("yes","no","unknown")}
    state["screening"]=checked
    if checked["status"]!="no_configured_warning_reported" or checked.get("research_prediction_allowed") is not True:
        state["notice"]=ACTIONS["screening_incomplete"]
        return save(record,state)
    adapt=service()
    if not adapt or not adapt.available:
        return save(record,terminal(state,"unavailable","questioning_unavailable",screening=checked))
    return save(record,advance(state,adapt,initial_review=True))


@research_assessment_bp.post("/<case_id>/review")
@login_required
@role_required("patient")
def review(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"]!="review":abort(409)
    if singleton("reviewed")!="yes":
        flash("Acknowledge the suggestions before continuing. No symptom is automatically confirmed.","error")
        return go(case_id)
    adapt=service()
    if not adapt or not adapt.available:return save(record,terminal(state,"unavailable","questioning_unavailable"))
    state["text_reviewed"]=True
    return save(record,advance(state,adapt))


@research_assessment_bp.post("/<case_id>/answer")
@login_required
@role_required("patient")
def answer(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"]!="question":abort(409)
    q=state.get("next_question")
    if not q or singleton("question_id")!=q["id"] or q["id"] in state["evidence_answers"]:abort(409)
    try:value=validate_answer(q,request.form.getlist("answer"))
    except ValueError as exc:
        flash(str(exc),"error");return go(case_id)
    adapt=service()
    if not adapt or not adapt.available:return save(record,terminal(state,"unavailable","questioning_unavailable"))
    state["evidence_answers"][q["id"]]=value
    return save(record,advance(state,adapt))


@research_assessment_bp.post("/<case_id>/finish")
@login_required
@role_required("patient")
def finish(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"]!="question":abort(409)
    adapt=service()
    if not adapt or not adapt.available:return save(record,terminal(state,"unavailable","questioning_unavailable"))
    return save(record,advance(state,adapt,finish=True))


@research_assessment_bp.post("/<case_id>/recheck")
@login_required
@role_required("patient")
def recheck(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"] not in ("question","review"):abort(409)
    state.pop("urgency_context", None)
    state.pop("urgency_summary", None)
    state.update(stage="screening",emergency_answers={},screening=None,next_question=None,notice="Confirm the checklist again.")
    return save(record,state)


@research_assessment_bp.post("/<case_id>/delete")
@login_required
@role_required("patient")
def delete(case_id):
    record=checked_record(case_id)
    if singleton("confirm_delete")!="yes":abort(400)
    store().delete(owner(),case_id,record["version"])
    flash("Simulated assessment deleted.","success")
    return redirect(url_for("research_assessment.index"),code=303)


@research_assessment_bp.get("/<case_id>/report")
@login_required
@role_required("patient")
def report(case_id):
    record=get_record(case_id)
    if record["state"]["stage"] not in TERMINAL:abort(409)
    try:pdf=create_research_pdf(record, education=education_for(record))
    except Exception:
        flash("The PDF could not be generated. Verify ReportLab is installed.","error")
        return go(case_id)
    return send_file(pdf,mimetype="application/pdf",as_attachment=True,
                     download_name=f"ArogyaMitra-Research-{case_id[:12]}.pdf",max_age=0)
