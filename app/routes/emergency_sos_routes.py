"""Authenticated SOS workspace: HTML/forms only; no automated calls or external API."""
from __future__ import annotations
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from ..utils.decorators import role_required
from ..models.family_profile import FamilyNotFound, FamilyStorageError, FamilyLimit
from ..models.emergency_sos_activity import EmergencySOSStore
from ..services.family_profile_service import owner_id
from ..services.emergency_sos_service import (
    ACTIONS, MAX_EVENTS, PAGE_SIZE, parse_scope, scope_key, parse_page, display_event, sample_contacts, parse_action,
)

emergency_sos_bp = Blueprint("emergency_sos", __name__, url_prefix="/patient/emergency-sos")
EXTENSION_KEY = "arogya_emergency_sos"


def init_emergency_sos(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Emergency SOS already initialized.")
    if not all(k in app.extensions for k in ("arogya_family_health", "arogya_family_medical_card", "csrf")):
        raise RuntimeError("Initialize family profiles, family medical cards and CSRF first.")
    if (app.config.get("WTF_CSRF_ENABLED", True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True):
        raise RuntimeError("Emergency SOS requires active CSRF protection.")
    factory = connection_factory or app.extensions["arogya_family_health"].connection_factory
    app.extensions[EXTENSION_KEY] = EmergencySOSStore(factory)
    app.register_blueprint(emergency_sos_bp)
    return app.extensions[EXTENSION_KEY]


@emergency_sos_bp.app_context_processor
def enabled():
    return {"emergency_sos_enabled": True}


def owner():
    try:
        return owner_id(current_user.get_id())
    except ValueError:
        abort(403)


def store():
    return current_app.extensions[EXTENSION_KEY]


def url_if_registered(endpoint, **kwargs):
    # Older installations may not have every optional personal module.
    return url_for(endpoint, **kwargs) if endpoint in current_app.view_functions else None


def view(**kwargs):
    return render_template("emergency/emergency_sos.html", actions=ACTIONS, max_events=MAX_EVENTS, **kwargs)


def get_scope(raw):
    try:
        return parse_scope(raw)
    except ValueError:
        abort(404)


def read_form(fields):
    if set(request.form) != set(fields) | {"csrf_token"} or any(len(request.form.getlist(k)) != 1 for k in request.form):
        abort(400)
    return {k: request.form[k] for k in fields}


@emergency_sos_bp.before_request
def protect_posts():
    if request.method == "POST":
        if request.content_length is not None and request.content_length > 4096:
            abort(413)
        if request.mimetype != "application/x-www-form-urlencoded":
            abort(415)
        current_app.extensions["csrf"].protect()


@emergency_sos_bp.after_request
def private(response):
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "geolocation=(self)"
    return response


@emergency_sos_bp.errorhandler(FamilyNotFound)
def missing(_):
    return view(error="Profile or practice entry not found."), 404


@emergency_sos_bp.errorhandler(FamilyLimit)
def limit(_):
    return view(error="Practice history is full. Delete an old entry to make room."), 409


@emergency_sos_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Emergency SOS practice storage unavailable.")
    return view(error="Saved records are temporarily unavailable. Calling emergency services does not require this application."), 503


@emergency_sos_bp.get("/")
@login_required
@role_required("patient")
def index():
    if set(request.args) - {"profile", "page"} or any(len(request.args.getlist(k)) != 1 for k in request.args):
        abort(400)
    profile_id = get_scope(request.args.get("profile", "self"))
    try:
        page = parse_page(request.args.get("page", "1"))
    except ValueError:
        abort(400)
    profiles = current_app.extensions["arogya_family_health"].list(owner())
    profile, contacts, contact_error = None, [], False
    if profile_id is not None:
        # Read only after establishing ownership, even if contact retrieval fails.
        profile = current_app.extensions["arogya_family_health"].get(owner(), profile_id)
        try:
            p, row = current_app.extensions["arogya_family_medical_card"].get_contacts(owner(), profile_id)
            if p["profile_id"] != profile_id:
                raise ValueError("Profile mismatch.")
            contacts = sample_contacts(profile_id, row)
        except FamilyNotFound:
            raise
        except (FamilyStorageError, ValueError, KeyError, TypeError):
            contact_error = True
    history_error = False
    try:
        total, rows = store().history(owner(), profile_id, page)
        entries = [display_event(r) for r in rows]
        pages = max(1, (total + PAGE_SIZE - 1) // PAGE_SIZE)
        if page > pages:
            abort(404)
    except FamilyNotFound:
        raise
    except (FamilyStorageError, ValueError, KeyError, TypeError):
        total, entries, pages, history_error = 0, [], 1, True
    personal = profile_id is None
    links = {
        "contacts": url_if_registered("emergency_contacts.index") if personal else
            url_if_registered("family_card.contacts", profile_id=profile_id),
        "card": url_if_registered("medical_card.index") if personal else
            url_if_registered("family_card.index", profile_id=profile_id),
        "nearby": url_if_registered("hospital_directory.nearby"),
        "directory": url_if_registered("hospital_directory.index"),
    }
    return view(error=None, profiles=profiles, profile=profile, scope=scope_key(profile_id),
                contacts=contacts, contact_error=contact_error, links=links, entries=entries,
                history_error=history_error, total=total, page=page, pages=pages)


@emergency_sos_bp.post("/practice")
@login_required
@role_required("patient")
def record_practice():
    data = read_form({"scope", "action", "confirm_practice"})
    scope = get_scope(data["scope"])
    if data["confirm_practice"] != "yes":
        abort(400)
    try:
        action = parse_action(data["action"])
    except ValueError:
        abort(400)
    store().record(owner(), scope, action)
    flash("Practice entry saved. No call or message was sent.", "success")
    return redirect(url_for("emergency_sos.index", profile=scope_key(scope)), code=303)


@emergency_sos_bp.post("/practice/<event_id>/delete")
@login_required
@role_required("patient")
def delete_practice(event_id):
    data = read_form({"scope", "confirm_delete"})
    scope = get_scope(data["scope"])
    if data["confirm_delete"] != "yes":
        abort(400)
    store().delete(owner(), scope, event_id)
    flash("Practice entry deleted.", "success")
    return redirect(url_for("emergency_sos.index", profile=scope_key(scope)), code=303)
