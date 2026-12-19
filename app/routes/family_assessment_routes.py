"""Family profile assessment flow; no REST endpoints.

Requires existing Flask-Login, role_required('patient') and Flask-WTF CSRFProtect.
Browser only submits explicit choices + version; assessment state is in MySQL.
"""
from __future__ import annotations

from flask import (Blueprint,current_app,render_template,request,redirect,
                   url_for,flash,abort,send_file,g)
from flask_login import current_user,login_required
from werkzeug.datastructures import MultiDict

from ..utils.decorators import role_required
from ..models.family_assessment import FamilyAssessmentStore, supported_age, MAX_CASES
from ..models.family_profile import FamilyStorageError, FamilyConflict, FamilyNotFound, FamilyLimit
from ..services.family_profile_service import owner_id, parse_version
from ..services.family_assessment_presentation import DISCLAIMER, STAGE_LABELS, urgency_view
from ..services.family_medical_history_service import CATEGORIES, STATUSES
from ..services.research_assessment_flow import (
    TERMINAL,CONTEXT_LABELS,ACTIONS,start_state,terminal,validate_answer)
from ..services.family_assessment_report import create_family_pdf
from ..services.research_care_education import build_research_education
from ..services.research_urgency import (
    urgency_fields, parse_context, finalize_transition, terminal_urgency
)

family_assessment_bp=Blueprint("family_assessment",__name__,url_prefix="/patient/family-health/<profile_id>/assessment")


EXTENSION_KEY = "arogya_family_assessment"

def init_family_assessment(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Family assessment already initialized.")
    if not all(k in app.extensions for k in ("arogya_family_health","arogya_family_history","csrf")):
        raise RuntimeError("Initialize family profiles, family history and CSRF first.")
    if app.config.get("WTF_CSRF_ENABLED", True) is not True or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True:
        raise RuntimeError("Family assessments require active CSRF protection.")
    factory=connection_factory or app.extensions["arogya_family_health"].connection_factory
    app.extensions[EXTENSION_KEY]=FamilyAssessmentStore(factory)
    app.register_blueprint(family_assessment_bp)
    return app.extensions[EXTENSION_KEY]

@family_assessment_bp.app_context_processor
def family_assessment_available():
    return {"family_assessment_enabled":True}

@family_assessment_bp.url_value_preprocessor
def selected_profile(endpoint, values):
    # Only capture the path value here; all data access occurs after login/role checks.
    g.family_assessment_profile_id=values.pop("profile_id")

@family_assessment_bp.url_defaults
def family_url_defaults(endpoint, values):
    if endpoint.startswith("family_assessment.") and "profile_id" not in values:
        pid=getattr(g,"family_assessment_profile_id",None)
        if pid is not None:
            values["profile_id"]=pid

@family_assessment_bp.before_request
def protect_posts():
    if request.method=="POST":
        if request.content_length is not None and request.content_length>32000:abort(413)
        if request.mimetype!="application/x-www-form-urlencoded":abort(415)
        current_app.extensions["csrf"].protect()

def profile_id():
    return g.family_assessment_profile_id

def owned_profile():
    return current_app.extensions["arogya_family_health"].get(owner(),profile_id())

def store():
    return current_app.extensions[EXTENSION_KEY]

def available():
    return bool(service() and service().available and triage() and triage().available
                and current_app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED",False) is True
                and current_app.extensions.get("arogya_unified_assessment") is not None)

def service():
    return current_app.extensions.get("arogya_adaptive_questioning")


def advance(state, adapt, **kwargs):
    # No legacy fallback: require the existing locked unified service.
    unified=current_app.extensions.get("arogya_unified_assessment")
    if not available():
        return terminal(state,"unavailable","model_unavailable")
    try:
        return unified.advance(state,confirmed_simulated_input=True,**kwargs)
    except (RuntimeError,ValueError,TypeError,KeyError,AttributeError):
        current_app.logger.warning("Family assessment inference unavailable.")
        return terminal(state,"unavailable","model_unavailable")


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
    try:return owner_id(current_user.get_id())
    except ValueError:abort(403)


def get_record(case_id):
    record=store().get_case(owner(),profile_id(),case_id)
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
    try:submitted=parse_version(version)
    except ValueError:abort(400)
    if submitted!=record["version"]:
        raise FamilyConflict("This case was changed. Reload it and try again.")
    return record


def go(cid):
    return redirect(url_for("family_assessment.case",case_id=cid),code=303)


def save(record,state):
    # Store only the compact research urgency summary on terminal transitions.
    state = finalize_transition(record["state"], state, confirmed_simulated_input=True)
    store().save_case(owner(),profile_id(),record["case_id"],record["version"],state)
    return go(record["case_id"])


def view(page,**kwargs):
    return render_template("family/family_assessment.html",page=page,disclaimer=DISCLAIMER,
        stage_labels=STAGE_LABELS,context_labels=CONTEXT_LABELS,
        hospitals_available="hospital_directory.nearby" in current_app.view_functions,**kwargs)


@family_assessment_bp.after_request
def private_page(response):
    response.headers["Cache-Control"]="no-store, private, max-age=0"
    response.headers["Pragma"]="no-cache"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    return response


@family_assessment_bp.errorhandler(FamilyConflict)
def conflict(exc):
    return view("error",error="This assessment changed in another tab. Return to history and reopen it."),409


@family_assessment_bp.errorhandler(FamilyStorageError)
def storage_error(exc):
    return view("error",error="Assessment storage unavailable. Verify the database configuration."),503


@family_assessment_bp.errorhandler(FamilyNotFound)
def missing(exc):
    return view("error",error="Family profile or assessment not found."),404

@family_assessment_bp.errorhandler(FamilyLimit)
def limit(exc):
    return view("error",error=f"Maximum {MAX_CASES} assessments per profile. Remove an unused record first."),409

@family_assessment_bp.get("/")
@login_required
@role_required("patient")
def index():
    profile,history=store().list_cases(owner(),profile_id())
    return view("home",history=history,profile=profile,
                available=available(),eligible=supported_age(profile["age_years"]),
                max_cases=MAX_CASES)

@family_assessment_bp.post("/new")
@login_required
@role_required("patient")
def new():
    profile=owned_profile()
    allowed={"csrf_token","simulated_consent","sex","symptoms","show_history"}
    if set(request.form)-allowed or any(len(request.form.getlist(k))!=1 for k in request.form):
        abort(400)
    if singleton("simulated_consent")!="yes":
        flash("Confirm the sample-case and storage notice before continuing.","error")
        return redirect(url_for("family_assessment.index"),code=303)
    age=profile["age_years"]
    sex=singleton("sex","");text=singleton("symptoms","")
    show_history=singleton("show_history","")
    if (not supported_age(age) or sex not in ("M","F") or len(text)>2000 or show_history not in ("","yes")):
        flash("Select a supported profile (age 18–109), dataset sex category and up to 2,000 characters.","error")
        return redirect(url_for("family_assessment.index"),code=303)
    if not available():
        flash("The assessment service is unavailable. Check the prediction and catalog configuration.","error")
        return redirect(url_for("family_assessment.index"),code=303)
    cid=store().create_case(owner(),profile_id(),start_state(age,sex,text.strip()),
                           show_history=show_history=="yes")
    return go(cid)

@family_assessment_bp.get("/<case_id>")
@login_required
@role_required("patient")
def case(case_id):
    record=get_record(case_id);state=record["state"]
    profile=owned_profile()
    history_rows=[]
    if record["show_history"] and state["stage"] not in TERMINAL:
        _,rows=current_app.extensions["arogya_family_history"].list_records(owner(),profile_id())
        # Only title, category and status for review; never pass notes/history to ML.
        history_rows=[{k:r[k] for k in ("title","category","status")} for r in rows]
    engine=triage();adapt=service()
    catalog=getattr(getattr(adapt,"ranker",None),"catalog",{})
    questions=engine.questions() if engine and engine.available else []
    unified = current_app.extensions.get("arogya_unified_assessment")
    # The record was fetched by authenticated owner; never use submitted results.
    unified_result = (unified.result_for(record, confirmed_simulated_input=True)
                      if unified and current_app.config.get("RESEARCH_MEDICAL_CATALOG_ENABLED", False) is True
                      and state["stage"] == "result" else None)
    return view("case",record=record,state=state,profile=profile,history_rows=history_rows,
                categories=CATEGORIES,statuses=STATUSES,warning_questions=questions,
                unified_result=unified_result,
                education=education_for(record, unified_result),
                urgency_fields=urgency_fields(),
                urgency=urgency_view(terminal_urgency(state, confirmed_simulated_input=True)),
                catalog=catalog,terminal=state["stage"] in TERMINAL,
                available=bool(adapt and adapt.available))


@family_assessment_bp.post("/<case_id>/screen")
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
    if checked["status"]=="emergency_warning_reported" or checked.get("triggered_rules"):
        return save(record,terminal(state,"blocked","emergency_warning_reported",screening=checked))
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


@family_assessment_bp.post("/<case_id>/review")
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


@family_assessment_bp.post("/<case_id>/answer")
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


@family_assessment_bp.post("/<case_id>/finish")
@login_required
@role_required("patient")
def finish(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"]!="question":abort(409)
    adapt=service()
    if not adapt or not adapt.available:return save(record,terminal(state,"unavailable","questioning_unavailable"))
    return save(record,advance(state,adapt,finish=True))


@family_assessment_bp.post("/<case_id>/recheck")
@login_required
@role_required("patient")
def recheck(case_id):
    record=checked_record(case_id);state=record["state"]
    if state["stage"] not in ("question","review"):abort(409)
    state.pop("urgency_context", None)
    state.pop("urgency_summary", None)
    state.update(stage="screening",emergency_answers={},screening=None,next_question=None,notice="Confirm the checklist again.")
    return save(record,state)


@family_assessment_bp.post("/<case_id>/delete")
@login_required
@role_required("patient")
def delete(case_id):
    record=checked_record(case_id)
    if singleton("confirm_delete")!="yes":abort(400)
    store().delete_case(owner(),profile_id(),case_id,record["version"])
    flash("Assessment deleted.","success")
    return redirect(url_for("family_assessment.index"),code=303)


@family_assessment_bp.get("/<case_id>/report")
@login_required
@role_required("patient")
def report(case_id):
    record=get_record(case_id)
    if record["state"]["stage"] not in TERMINAL:abort(409)
    try:pdf=create_family_pdf(record, education=education_for(record))
    except Exception:
        flash("The PDF could not be generated. Verify ReportLab is installed.","error")
        return go(case_id)
    return send_file(pdf,mimetype="application/pdf",as_attachment=True,
                     download_name=f"ArogyaMitra-Family-Assessment-{case_id[:12]}.pdf",max_age=0)
