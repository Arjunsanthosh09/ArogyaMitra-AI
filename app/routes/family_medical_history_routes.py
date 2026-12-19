"""Server-rendered family history pages; no API or automatic migration."""
from __future__ import annotations
from datetime import date
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import login_required, current_user
from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError, FamilyNotFound, FamilyConflict, FamilyLimit
from ..models.family_medical_history_model import FamilyHistoryStore
from ..services.family_profile_service import RELATIONSHIPS, owner_id, parse_version
from ..services.family_medical_history_service import (
    CATEGORIES, STATUSES, FIELDS, MAX_RECORDS, MAX_NOTES, blank_form, parse_history, filter_records,
)

family_history_bp = Blueprint("family_history", __name__, url_prefix="/patient/family-health")
EXTENSION_KEY = "arogya_family_history"


def init_family_history(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Family history already initialized.")
    if "arogya_family_health" not in app.extensions:
        raise RuntimeError("Initialize Phase 21.1 family healthcare first.")
    if ("csrf" not in app.extensions or app.config.get("WTF_CSRF_ENABLED", True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True):
        raise RuntimeError("Family history requires Flask-WTF CSRF.")
    # Share the existing connection configuration (or test fixture), not its records.
    factory = connection_factory or app.extensions["arogya_family_health"].connection_factory
    app.extensions[EXTENSION_KEY] = FamilyHistoryStore(factory)
    app.register_blueprint(family_history_bp)
    return app.extensions[EXTENSION_KEY]


@family_history_bp.app_context_processor
def availability():
    return {"family_history_enabled": True}


def owner():
    try:
        return owner_id(current_user.get_id())
    except ValueError:
        abort(403)


def store():
    return current_app.extensions[EXTENSION_KEY]


def page(name, **kwargs):
    return render_template("family/family_medical_history.html", page=name, categories=CATEGORIES,
                           statuses=STATUSES, relationships=RELATIONSHIPS, max_records=MAX_RECORDS,
                           max_notes=MAX_NOTES, today=date.today().isoformat(), **kwargs)


def back(profile_id):
    return redirect(url_for("family_history.index", profile_id=profile_id), code=303)


def fields(allowed):
    if set(request.form) - (set(allowed) | {"csrf_token"}):
        abort(400)
    if any(len(request.form.getlist(k)) != 1 for k in request.form):
        abort(400)
    return {k: request.form.get(k, "") for k in allowed}


def version_from(value):
    try:
        return parse_version(value)
    except ValueError:
        abort(400)


def submitted(*, editing):
    allowed = set(FIELDS) | {"simulated_consent"}
    if editing:
        allowed.add("version")
    vals = fields(allowed)
    version = version_from(vals["version"]) if editing else None
    raw = {k: vals[k] for k in FIELDS}
    record, errors = parse_history(raw)
    if vals["simulated_consent"] != "yes":
        errors["simulated_consent"] = "Confirm that the record is fictional."
    return raw, record, errors, version


@family_history_bp.before_request
def protect_posts():
    if request.method == "POST":
        if request.content_length is not None and request.content_length > 32000:
            abort(413)
        if request.mimetype != "application/x-www-form-urlencoded":
            abort(415)
        current_app.extensions["csrf"].protect()


@family_history_bp.after_request
def private(response):
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@family_history_bp.errorhandler(FamilyNotFound)
def missing(_):
    return page("error", error="Family profile or record not found."), 404


@family_history_bp.errorhandler(FamilyConflict)
def stale(_):
    return page("error", error="This record changed or was deleted. Reopen the family history and try again."), 409


@family_history_bp.errorhandler(FamilyLimit)
def full(_):
    return page("error", error=f"A profile may contain at most {MAX_RECORDS} fictional history records."), 409


@family_history_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Family history storage unavailable; verify MySQL setup.")
    return page("error", error="Family history is temporarily unavailable. Check database configuration and table setup."), 503


@family_history_bp.get("/<profile_id>/history/")
@login_required
@role_required("patient")
def index(profile_id):
    if set(request.args) - {"category", "status"} or any(len(request.args.getlist(k)) != 1 for k in request.args):
        abort(400)
    category, status = request.args.get("category", ""), request.args.get("status", "")
    profile, records = store().list_records(owner(), profile_id)
    try:
        visible = filter_records(records, category=category, status=status)
    except ValueError:
        abort(400)
    return page("index", profile=profile, records=visible, total=len(records),
                counts={"active": sum(r["status"] in {"active", "ongoing"} for r in records),
                        "resolved": sum(r["status"] == "resolved" for r in records)},
                category_filter=category, status_filter=status)


@family_history_bp.route("/<profile_id>/history/new", methods=["GET", "POST"])
@login_required
@role_required("patient")
def create(profile_id):
    profile = current_app.extensions["arogya_family_health"].get(owner(), profile_id)
    if request.method == "GET":
        return page("form", profile=profile, editing=False, form_data=blank_form(),
                    errors={}, record_id=None, version=None)
    raw, record, errors, _ = submitted(editing=False)
    if errors:
        return page("form", profile=profile, editing=False, form_data=raw, errors=errors,
                    record_id=None, version=None), 400
    store().create_record(owner(), profile_id, record)
    flash("Fictional family history record added.", "success")
    return back(profile_id)


@family_history_bp.get("/<profile_id>/history/<record_id>")
@login_required
@role_required("patient")
def detail(profile_id, record_id):
    profile, record = store().get_record(owner(), profile_id, record_id)
    return page("detail", profile=profile, record=record)


@family_history_bp.route("/<profile_id>/history/<record_id>/edit", methods=["GET", "POST"])
@login_required
@role_required("patient")
def edit(profile_id, record_id):
    profile, existing = store().get_record(owner(), profile_id, record_id)
    if request.method == "GET":
        raw = {k: "" if existing[k] is None else str(existing[k]) for k in FIELDS}
        return page("form", profile=profile, editing=True, form_data=raw, errors={},
                    record_id=record_id, version=existing["version"])
    raw, record, errors, version = submitted(editing=True)
    if version != existing["version"]:
        raise FamilyConflict("Stale record.")
    if errors:
        return page("form", profile=profile, editing=True, form_data=raw, errors=errors,
                    record_id=record_id, version=version), 400
    store().update_record(owner(), profile_id, record_id, version, record)
    flash("Family history record updated.", "success")
    return back(profile_id)


@family_history_bp.post("/<profile_id>/history/<record_id>/delete")
@login_required
@role_required("patient")
def delete(profile_id, record_id):
    _, existing = store().get_record(owner(), profile_id, record_id)
    form = fields({"version", "confirm_delete"})
    version = version_from(form["version"])
    if version != existing["version"]:
        raise FamilyConflict("Stale record.")
    if form["confirm_delete"] != "yes":
        flash("Confirm deletion before removing the record.", "error")
        return redirect(url_for("family_history.detail", profile_id=profile_id, record_id=record_id), code=303)
    store().delete_record(owner(), profile_id, record_id, version)
    flash("Fictional family history record deleted.", "success")
    return back(profile_id)
