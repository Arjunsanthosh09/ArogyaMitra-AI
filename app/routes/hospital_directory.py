"""Authenticated server-rendered hospital directory. No REST endpoints or location tracking."""
from __future__ import annotations
import re

from flask import Blueprint, abort, current_app, render_template, request
from flask_login import login_required

from ..utils.decorators import role_required
from ..models.hospital_directory import DirectoryStorageError, HospitalDirectoryStore
from ..models.hospital_coordinate import HospitalCoordinateStore
from ..services.hospital_directory_service import (
    DISTRICTS, TYPES, OWNERSHIPS, DirectoryValidationError, search_criteria, source_url,
)

hospital_directory_bp = Blueprint("hospital_directory", __name__, url_prefix="/patient/hospitals")
EXTENSION_KEY = "arogya_hospital_directory"


def init_hospital_directory(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Hospital directory already initialized")
    store = HospitalDirectoryStore(connection_factory)
    app.extensions[EXTENSION_KEY] = store
    app.register_blueprint(hospital_directory_bp)
    return store


def one_arg(name, default=""):
    values = request.args.getlist(name)
    if len(values) > 1:
        abort(400)
    return values[0] if values else default


@hospital_directory_bp.after_request
def private_headers(response):
    response.headers["Cache-Control"] = "no-store, private"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@hospital_directory_bp.get("/")
@login_required
@role_required("patient")
def index():
    try:
        filters = search_criteria(one_arg("q"), one_arg("district"),
                                  one_arg("facility_type"), one_arg("page", "1"), one_arg("ownership"))
    except DirectoryValidationError:
        return render_template("emergency/hospital_directory.html",
            districts=DISTRICTS, types=TYPES, ownerships=OWNERSHIPS,
            filters=search_criteria(), result=None, error="Invalid search or district filter."), 400
    try:
        result = current_app.extensions[EXTENSION_KEY].search(filters)
    except DirectoryStorageError:
        current_app.logger.warning("Hospital directory query failed; verify the directory table.")
        return render_template("emergency/hospital_directory.html",
            districts=DISTRICTS, types=TYPES, ownerships=OWNERSHIPS,
            filters=filters, result=None, error="Hospital directory unavailable. Please try again later."), 503
    # Do not render unsafe links even if the DB has been modified manually.
    for row in result["rows"]:
        try:
            row["source_url"] = source_url(row["source_url"])
        except DirectoryValidationError:
            row["source_url"] = None
        for field in ("directory_phone", "alt_phone"):
            phone = row.get(field)
            if not isinstance(phone, str) or not re.fullmatch(r"\+91[1-9][0-9]{9}", phone):
                row[field] = None
        if row.get("phone_status") in {"malformed", "missing"}:
            row["directory_phone"] = None
    return render_template("emergency/hospital_directory.html",
        districts=DISTRICTS, types=TYPES, ownerships=OWNERSHIPS,
        filters=filters, result=result, error=None)


@hospital_directory_bp.get("/nearby")
@login_required
@role_required("patient")
def nearby():
    # A read-only HTML page. No location input, tracking, session storage or
    # REST endpoint. The browser calculates distances privately after consent.
    academic_demo = current_app.config.get("HOSPITAL_ACADEMIC_DEMO_MODE", False) is True
    try:
        store = HospitalCoordinateStore(current_app.extensions[EXTENSION_KEY])
        payload = store.academic_payload() if academic_demo else store.reviewed_payload()
    except DirectoryStorageError:
        current_app.logger.warning("Could not load reviewed hospital coordinate directory.")
        return render_template("emergency/nearby_hospitals.html",
            payload={"facilities":[],"directory_count":0,"reviewed_count":0,"unavailable_count":0,"demo_enabled_count":0},
            types=TYPES,ownerships=OWNERSHIPS,districts=DISTRICTS,directory_error=True,academic_demo=academic_demo),503
    response=current_app.make_response(render_template("emergency/nearby_hospitals.html",
        payload=payload,types=TYPES,ownerships=OWNERSHIPS,districts=DISTRICTS,directory_error=False,academic_demo=academic_demo))
    response.headers["Permissions-Policy"]="geolocation=(self)"
    return response
