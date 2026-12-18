"""Authenticated server-rendered research chatbot routes, Phase 19.3.5.

No REST API, no new clinical data collection. Flask-WTF's existing global
CSRF protection is required. Only the signed-in patient ID is used as owner.
"""
from __future__ import annotations

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ..utils.decorators import role_required
from ..models.research_chatbot import ChatConflict, ChatNotFound, ChatStorageError, MAX_TURNS
from ..models.research_chatbot import ResearchChatStore
from ..services.chatbot_session_service import ChatbotSessionService
from ..services.offline_medical_catalog import init_offline_medical_catalog
from ..services.chatbot_query_service import init_chatbot_query_service
from ..services.chatbot_context_service import init_chatbot_context_service
from ..services.chatbot_answer_service import init_chatbot_answer_service
from ..services.groq_service import init_groq_education

research_chatbot_bp = Blueprint("research_chatbot", __name__, url_prefix="/patient/medical-chatbot")
EXTENSION_KEY = "arogya_research_chatbot"


def init_research_chatbot(app, *, project_root=None, connection_factory=None):
    """Call once at the end of create_app, after CSRF/login and offline catalog.

    Reuses already registered services. No SQL connection or DDL at startup.
    Only registers the research feature if explicitly enabled.
    """
    if app.config.get("RESEARCH_CHATBOT_ENABLED") is not True:
        return None
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Research chatbot already initialized.")
    if ("csrf" not in app.extensions or app.config.get("WTF_CSRF_ENABLED", True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True):
        raise RuntimeError("Research chatbot requires active Flask-WTF CSRF protection.")
    if "arogya_offline_medical_catalog" not in app.extensions:
        init_offline_medical_catalog(app, project_root=project_root)
    if "arogya_offline_medical_catalog" not in app.extensions:
        raise RuntimeError("Enable and verify the offline medical catalog first.")
    if "arogya_chatbot_query" not in app.extensions:
        init_chatbot_query_service(app, project_root=project_root)
    if "arogya_chatbot_context" not in app.extensions:
        init_chatbot_context_service(app, project_root=project_root)
    if "arogya_chatbot_answer" not in app.extensions:
        init_chatbot_answer_service(app, project_root=project_root)
    engine = app.extensions["arogya_chatbot_answer"]
    if (engine.context_service is not app.extensions["arogya_chatbot_context"]
            or engine.catalog is not app.extensions["arogya_offline_medical_catalog"]):
        raise RuntimeError("Existing chatbot dependencies do not match.")
    cloud = init_groq_education(app, project_root=project_root)
    wrapper = ChatbotSessionService(ResearchChatStore(connection_factory), engine, cloud=cloud)
    app.extensions[EXTENSION_KEY] = wrapper
    app.register_blueprint(research_chatbot_bp)
    return wrapper


def service():
    return current_app.extensions[EXTENSION_KEY]


def owner():
    return current_user.get_id()


def view(page, **kwargs):
    return render_template("assessment/research_chatbot.html", page=page,
                           max_turns=MAX_TURNS,
                           cloud_available=service().cloud is not None, **kwargs)


def singleton(name, default=None):
    values = request.form.getlist(name)
    if len(values) > 1:
        abort(400)
    return values[0] if values else default


def submitted_version():
    value = singleton("version", "")
    if not value.isascii() or not value.isdigit() or len(value) > 2 or int(value) > MAX_TURNS:
        abort(400)
    return int(value)


def confirm():
    return singleton("simulated_consent") == "yes"


def go(cid):
    return redirect(url_for("research_chatbot.conversation", cid=cid), code=303)


@research_chatbot_bp.before_request
def request_guard():
    if current_app.config.get("RESEARCH_CHATBOT_ENABLED") is not True:
        abort(404)
    if request.method == "POST":
        if request.content_length is not None and request.content_length > 16_384:
            abort(413)
        if request.mimetype != "application/x-www-form-urlencoded":
            abort(415)
        # Enforce CSRF explicitly as well as the existing app-wide protection.
        current_app.extensions["csrf"].protect()


@research_chatbot_bp.after_request
def private_response(response):
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@research_chatbot_bp.errorhandler(ChatNotFound)
def not_found(_):
    return view("error", error="Conversation not found."), 404


@research_chatbot_bp.errorhandler(ChatConflict)
def conflict(_):
    return view("error", error="Conversation changed or reached its turn limit. Return to history and reopen it."), 409


@research_chatbot_bp.errorhandler(ChatStorageError)
def unavailable(_):
    return view("error", error="Research chatbot storage or response is unavailable. Verify your local setup."), 503


@research_chatbot_bp.get("/")
@login_required
@role_required("patient")
def index():
    page_value = request.args.get("page", "1")
    if not page_value.isascii() or not page_value.isdigit() or len(page_value) > 5:
        abort(400)
    page = int(page_value)
    if not 1 <= page <= 10000:
        abort(400)
    history, has_next = service().list(owner(), page)
    return view("home", history=history, page_number=page, has_next=has_next)


@research_chatbot_bp.post("/new")
@login_required
@role_required("patient")
def create():
    if not confirm():
        flash("Confirm that this is a simulated educational conversation.", "error")
        return redirect(url_for("research_chatbot.index"), code=303)
    cid = service().create(owner(), confirmed_simulated_input=True)
    return go(cid)


@research_chatbot_bp.get("/<cid>")
@login_required
@role_required("patient")
def conversation(cid):
    # Avoid turning malformed identifiers into storage errors.
    from ..models.research_chatbot import ID_PATTERN
    if ID_PATTERN.fullmatch(cid) is None:
        abort(404)
    return view("conversation", record=service().read(owner(), cid))


@research_chatbot_bp.post("/<cid>/send")
@login_required
@role_required("patient")
def send(cid):
    from ..models.research_chatbot import ID_PATTERN
    if ID_PATTERN.fullmatch(cid) is None:
        abort(404)
    # Never pass submitted owner, context, response, labels or model scores.
    version = submitted_version()
    question = singleton("question", "")
    consent = confirm()
    cloud_consent = singleton("cloud_consent") == "yes"
    saved, result = service().send(owner(), cid, version, question,
                                  confirmed_simulated_input=consent,
                                  cloud_consent=cloud_consent)
    if not saved:
        # Only a fixed service message, not the raw message or context, enters flash.
        flash(result["message"], "error")
    elif cloud_consent and result.get("phase") != "19.3.6":
        flash("No cloud answer was produced; showing the offline response. "
              "The request may have been blocked, declined, or Groq unavailable.", "info")
    return go(cid)


@research_chatbot_bp.post("/<cid>/delete")
@login_required
@role_required("patient")
def delete(cid):
    from ..models.research_chatbot import ID_PATTERN
    if ID_PATTERN.fullmatch(cid) is None:
        abort(404)
    if singleton("confirm_delete") != "yes":
        abort(400)
    service().delete(owner(), cid, submitted_version())
    flash("Simulated conversation deleted.", "success")
    return redirect(url_for("research_chatbot.index"), code=303)
