from datetime import date

import mysql.connector

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    abort,
    current_app
)

from flask_login import current_user

from app.models.patient import Patient
from app.models.medical_history import MedicalHistory

from app.utils.decorators import role_required

from app.utils.validators import (
    validate_medical_record,
    MEDICAL_CATEGORIES,
    MEDICAL_STATUSES
)


medical_history_bp = Blueprint(
    "medical_history",
    __name__,
    url_prefix="/patient/medical-history"
)


def get_patient_id():

    patient = Patient.get_by_user_id(
        current_user.id
    )

    if patient is None:
        abort(404)

    return patient["id"]


# View all records

@medical_history_bp.route("/")
@role_required("patient")
def index():

    patient_id = get_patient_id()

    search = request.args.get(
        "search", ""
    ).strip()[:150]

    category = request.args.get(
        "category", ""
    ).strip()

    if category not in MEDICAL_CATEGORIES:
        category = ""

    records = MedicalHistory.get_all(
        patient_id,
        search,
        category
    )

    statistics = MedicalHistory.get_statistics(
        patient_id
    )

    return render_template(
        "patient/medical_history.html",
        records=records,
        statistics=statistics,
        categories=MEDICAL_CATEGORIES,
        statuses=MEDICAL_STATUSES,
        search=search,
        selected_category=category
    )


# Add medical record

@medical_history_bp.route(
    "/add",
    methods=["GET", "POST"]
)
@role_required("patient")
def add():

    patient_id = get_patient_id()

    errors = {}

    form_data = {
        "title": "",
        "category": "",
        "description": "",
        "status": "unknown",
        "event_date": ""
    }

    if request.method == "POST":

        form_data = request.form.to_dict()

        errors, data = validate_medical_record(
            request.form
        )

        if not errors:

            try:
                MedicalHistory.create(
                    patient_id,
                    data
                )

                flash(
                    "Medical record added successfully.",
                    "success"
                )

                return redirect(
                    url_for("medical_history.index")
                )

            except mysql.connector.Error:

                current_app.logger.error(
                    "Medical record creation failed."
                )

                errors["general"] = (
                    "Unable to save the record. Try again."
                )

    return render_template(
        "patient/medical_record_form.html",
        mode="add",
        form_data=form_data,
        errors=errors,
        categories=MEDICAL_CATEGORIES,
        statuses=MEDICAL_STATUSES,
        today=date.today().isoformat()
    )


# Edit medical record

@medical_history_bp.route(
    "/<int:record_id>/edit",
    methods=["GET", "POST"]
)
@role_required("patient")
def edit(record_id):

    patient_id = get_patient_id()

    record = MedicalHistory.get_by_id(
        record_id,
        patient_id
    )

    if record is None:
        abort(404)

    errors = {}

    form_data = dict(record)

    form_data["event_date"] = (
        record["event_date"].isoformat()
        if record["event_date"]
        else ""
    )

    if request.method == "POST":

        form_data = request.form.to_dict()

        errors, data = validate_medical_record(
            request.form
        )

        if not errors:

            try:
                MedicalHistory.update(
                    record_id,
                    patient_id,
                    data
                )

                flash(
                    "Medical record updated successfully.",
                    "success"
                )

                return redirect(
                    url_for("medical_history.index")
                )

            except mysql.connector.Error:

                current_app.logger.error(
                    "Medical record update failed."
                )

                errors["general"] = (
                    "Unable to update the record."
                )

    return render_template(
        "patient/medical_record_form.html",
        mode="edit",
        record_id=record_id,
        form_data=form_data,
        errors=errors,
        categories=MEDICAL_CATEGORIES,
        statuses=MEDICAL_STATUSES,
        today=date.today().isoformat()
    )


# Delete medical record

@medical_history_bp.route(
    "/<int:record_id>/delete",
    methods=["POST"]
)
@role_required("patient")
def delete(record_id):

    patient_id = get_patient_id()

    try:

        deleted = MedicalHistory.delete(
            record_id,
            patient_id
        )

        if not deleted:
            abort(404)

        flash(
            "Medical record deleted successfully.",
            "success"
        )

    except mysql.connector.Error:

        current_app.logger.error(
            "Medical record deletion failed."
        )

        flash(
            "Unable to delete the medical record.",
            "error"
        )

    return redirect(
        url_for("medical_history.index")
    )