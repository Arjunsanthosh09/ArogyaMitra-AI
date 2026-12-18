"""Phase 21.1: traditional authenticated Flask pages; no REST API."""
from __future__ import annotations

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required

from ..utils.decorators import role_required
from ..models.family_profile import (
    FamilyProfileStore, FamilyNotFound, FamilyStorageError, FamilyConflict, FamilyLimit,
)
from ..services.family_profile_service import (
    FIELDS, RELATIONSHIPS, GENDERS, BLOOD_GROUPS, MAX_PROFILES,
    blank_form, parse_profile, parse_version, owner_id,
)

family_health_bp = Blueprint("family_health", __name__, url_prefix="/patient/family-health")
EXTENSION_KEY = "arogya_family_health"


def init_family_health(app, *, connection_factory=None):
    """Register once near the end of create_app(), after login and CSRF."""
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Family healthcare already initialized.")
    if ("csrf" not in app.extensions or app.config.get("WTF_CSRF_ENABLED", True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True):
        raise RuntimeError("Family healthcare requires active Flask-WTF CSRF protection.")
    store = FamilyProfileStore(connection_factory)
    app.extensions[EXTENSION_KEY] = store
    app.register_blueprint(family_health_bp)
    return store


def owner():
    try:
        return owner_id(current_user.get_id())
    except ValueError:
        abort(403)


def store():
    return current_app.extensions[EXTENSION_KEY]


def view(page, **kwargs):
    return render_template("family/profiles.html", page=page, relationships=RELATIONSHIPS,
                           genders=GENDERS, blood_groups=BLOOD_GROUPS, max_profiles=MAX_PROFILES, **kwargs)


def go(endpoint="family_health.index", **kwargs):
    return redirect(url_for(endpoint, **kwargs), code=303)


def read_form(allowed):
    if set(request.form.keys()) - (set(allowed) | {"csrf_token"}):
        abort(400)
    if any(len(request.form.getlist(key)) != 1 for key in request.form.keys()):
        abort(400)
    return {key: request.form.get(key, "") for key in allowed}


def version_from(value):
    try:
        return parse_version(value)
    except ValueError:
        abort(400)


def submitted_profile(*, editing=False):
    allowed = set(FIELDS) | {"simulated_consent"}
    if editing:
        allowed.add("version")
    submitted = read_form(allowed)
    version = version_from(submitted["version"]) if editing else None
    form = {key: submitted[key] for key in FIELDS}
    profile, errors = parse_profile(form)
    if submitted["simulated_consent"] != "yes":
        errors["simulated_consent"] = "Confirm that this profile contains fictional academic data only."
    return form, profile, errors, version


@family_health_bp.before_request
def protect_posts():
    if request.method == "POST":
        if request.content_length is not None and request.content_length > 8192:
            abort(413)
        if request.mimetype != "application/x-www-form-urlencoded":
            abort(415)
        current_app.extensions["csrf"].protect()


@family_health_bp.after_request
def private_response(response):
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@family_health_bp.errorhandler(FamilyNotFound)
def not_found(_):
    return view("error", error="Family profile not found."), 404


@family_health_bp.errorhandler(FamilyConflict)
def conflict(_):
    return view("error", error="This profile changed or was removed. Return to the family dashboard, reopen it, and try again."), 409


@family_health_bp.errorhandler(FamilyLimit)
def limit_reached(_):
    return view("error", error=f"The academic profile limit is {MAX_PROFILES}. Remove an unused demo profile before adding another."), 409


@family_health_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Family healthcare storage unavailable; check MySQL setup.")
    return view("error", error="Family profiles are temporarily unavailable. Verify the database table and settings."), 503


@family_health_bp.get("/")
@login_required
@role_required("patient")
def index():
    profiles = store().list(owner())
    return view("index", profiles=profiles)


@family_health_bp.route("/new", methods=["GET", "POST"])
@login_required
@role_required("patient")
def create():
    if request.method == "GET":
        return view("form", editing=False, profile_id=None, form_data=blank_form(), errors={}, version=None)
    form, profile, errors, _ = submitted_profile()
    if errors:
        return view("form", editing=False, profile_id=None, form_data=form, errors=errors, version=None), 400
    profile_id = store().create(owner(), profile)
    flash("Fictional family profile added.", "success")
    return go("family_health.detail", profile_id=profile_id)


@family_health_bp.get("/<profile_id>")
@login_required
@role_required("patient")
def detail(profile_id):
    return view("detail", profile=store().get(owner(), profile_id))


@family_health_bp.route("/<profile_id>/edit", methods=["GET", "POST"])
@login_required
@role_required("patient")
def edit(profile_id):
    record = store().get(owner(), profile_id)
    if request.method == "GET":
        form = {key: "" if record[key] is None else str(record[key]) for key in FIELDS}
        return view("form", editing=True, profile_id=profile_id, form_data=form,
                    version=record["version"], errors={})
    form, profile, errors, version = submitted_profile(editing=True)
    if version != record["version"]:
        raise FamilyConflict("Stale profile.")
    if errors:
        return view("form", editing=True, profile_id=profile_id, form_data=form,
                    version=version, errors=errors), 400
    store().update(owner(), profile_id, version, profile)
    flash("Family profile updated.", "success")
    return go("family_health.detail", profile_id=profile_id)


@family_health_bp.post("/<profile_id>/delete")
@login_required
@role_required("patient")
def delete(profile_id):
    record = store().get(owner(), profile_id)
    form = read_form({"version", "confirm_delete"})
    version = version_from(form["version"])
    if version != record["version"]:
        raise FamilyConflict("Stale profile.")
    if form["confirm_delete"] != "yes":
        flash("Confirm deletion before removing this profile.", "error")
        return go("family_health.detail", profile_id=profile_id)
    store().delete(owner(), profile_id, version)
    flash("Family profile permanently removed from this database.", "success")
    return go()
