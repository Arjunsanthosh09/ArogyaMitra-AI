"""Authenticated family card views, contact settings and PDF; no REST routes."""
from __future__ import annotations

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required
from ..utils.decorators import role_required
from ..models.family_profile import FamilyNotFound, FamilyConflict, FamilyStorageError
from ..models.family_medical_card import FamilyMedicalCardStore
from ..services.family_profile_service import owner_id
from ..services.family_medical_card_service import (
    CONTACT_FIELDS, CONTACT_SLOTS, build_card, contacts_form, parse_contacts, parse_card_version,
)
from ..services.family_medical_card_pdf import create_card_pdf, CardPDFTextError

family_card_bp = Blueprint("family_card", __name__, url_prefix="/patient/family-health")
EXTENSION_KEY = "arogya_family_medical_card"


def init_family_medical_card(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Family medical card already initialized.")
    if not all(k in app.extensions for k in ("arogya_family_health", "arogya_family_history", "csrf")):
        raise RuntimeError("Initialize family profiles, family history and CSRF first.")
    if (app.config.get("WTF_CSRF_ENABLED", True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True):
        raise RuntimeError("Family medical cards require active CSRF protection.")
    factory = connection_factory or app.extensions["arogya_family_health"].connection_factory
    app.extensions[EXTENSION_KEY] = FamilyMedicalCardStore(factory)
    app.register_blueprint(family_card_bp)
    return app.extensions[EXTENSION_KEY]


@family_card_bp.app_context_processor
def enabled():
    return {"family_card_enabled": True}


def owner():
    try:
        return owner_id(current_user.get_id())
    except ValueError:
        abort(403)


def store():
    return current_app.extensions[EXTENSION_KEY]


def view(page, **kwargs):
    return render_template("family/family_medical_card.html", page=page, slots=CONTACT_SLOTS, **kwargs)


def go(profile_id):
    return redirect(url_for("family_card.index", profile_id=profile_id), code=303)


def snapshot(profile_id):
    profile, records, contacts = store().get_snapshot(owner(), profile_id)
    try:
        return build_card(profile, records, contacts)
    except (ValueError, KeyError, TypeError) as exc:
        raise FamilyStorageError("Invalid card data.") from exc


def read_form(allowed):
    if set(request.form) - (set(allowed) | {"csrf_token"}):
        abort(400)
    if any(len(request.form.getlist(k)) != 1 for k in request.form):
        abort(400)
    return {k: request.form.get(k, "") for k in allowed}


@family_card_bp.before_request
def protect_posts():
    if request.method == "POST":
        if request.content_length is not None and request.content_length > 8192:
            abort(413)
        if request.mimetype != "application/x-www-form-urlencoded":
            abort(415)
        current_app.extensions["csrf"].protect()


@family_card_bp.after_request
def private_response(response):
    response.headers["Cache-Control"] = "no-store, private, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@family_card_bp.errorhandler(FamilyNotFound)
def missing(_):
    return view("error", error="Family profile not found."), 404


@family_card_bp.errorhandler(FamilyConflict)
def conflict(_):
    return view("error", error="Contact settings changed or the profile was removed. Reopen the card and try again."), 409


@family_card_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Family medical card storage unavailable.")
    return view("error", error="Medical card temporarily unavailable. Verify the database table and settings."), 503


@family_card_bp.get("/<profile_id>/medical-card/")
@login_required
@role_required("patient")
def index(profile_id):
    return view("card", card=snapshot(profile_id))


@family_card_bp.route("/<profile_id>/medical-card/contacts", methods=["GET", "POST"])
@login_required
@role_required("patient")
def contacts(profile_id):
    profile, row = store().get_contacts(owner(), profile_id)
    version = row["version"] if row else 0
    if request.method == "GET":
        return view("contacts", profile=profile, form_data=contacts_form(row), version=version, errors={})
    submitted = read_form(set(CONTACT_FIELDS) | {"version", "simulated_consent"})
    try:
        submitted_version = parse_card_version(submitted["version"])
    except ValueError:
        abort(400)
    if submitted_version != version:
        raise FamilyConflict("Stale contacts.")
    raw = {k: submitted[k] for k in CONTACT_FIELDS}
    value, errors = parse_contacts(raw)
    if submitted["simulated_consent"] != "yes":
        errors["simulated_consent"] = "Confirm that the contacts are sample information."
    if errors:
        return view("contacts", profile=profile, form_data=raw, version=version, errors=errors), 400
    store().save_contacts(owner(), profile_id, version, value)
    flash("Family medical card contacts updated.", "success")
    return go(profile_id)


@family_card_bp.get("/<profile_id>/medical-card/print")
@login_required
@role_required("patient")
def print_view(profile_id):
    return view("print", card=snapshot(profile_id))


@family_card_bp.post("/<profile_id>/medical-card/download")
@login_required
@role_required("patient")
def download(profile_id):
    card = snapshot(profile_id)
    form = read_form({"confirm_export"})
    if form["confirm_export"] != "yes":
        flash("Confirm the private export notice before downloading.", "error")
        return go(profile_id)
    try:
        pdf = create_card_pdf(card)
    except CardPDFTextError:
        flash("Direct PDF fonts cannot reliably display some text. Use Print / Save as PDF for this card.", "error")
        return go(profile_id)
    except ImportError:
        flash("PDF generation is unavailable. Install ReportLab or use the print view.", "error")
        return go(profile_id)
    except Exception:
        current_app.logger.warning("Family medical card PDF generation failed.")
        flash("The PDF could not be generated. Use the print view or try again.", "error")
        return go(profile_id)
    return send_file(pdf, mimetype="application/pdf", as_attachment=True,
                     download_name=f"ArogyaMitra-Family-Card-{card['reference']}.pdf", max_age=0)
