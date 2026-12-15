from datetime import date

import mysql.connector
from app.models.emergency_contact import EmergencyContact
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

from app.utils.decorators import role_required

from app.utils.validators import (
    validate_profile,
    calculate_age,
    KERALA_DISTRICTS,
    BLOOD_GROUPS,
    SEX_OPTIONS
)


patient_bp = Blueprint(
    "patient",
    __name__,
    url_prefix="/patient"
)


# =====================================
# Patient Dashboard
# =====================================

@patient_bp.route("/dashboard")
@role_required("patient")
def dashboard():

    patient = Patient.get_by_user_id(
        current_user.id
    )

    if patient is None:
        abort(404)

    emergency_statistics = (
        EmergencyContact.get_statistics(
            patient["id"]
        )
    )

    primary_contact = EmergencyContact.get_primary(
        patient["id"]
    )

    return render_template(
        "patient/dashboard.html",
        patient=patient,
        emergency_statistics=emergency_statistics,
        primary_contact=primary_contact
    )

# =====================================
# Patient Profile
# =====================================

@patient_bp.route(
    "/profile",
    methods=["GET", "POST"]
)
@role_required("patient")
def profile():

    patient = Patient.get_by_user_id(
        current_user.id
    )

    if patient is None:

        abort(404)

    errors = {}

    form_data = dict(patient)

    form_data["date_of_birth"] = (
        patient["date_of_birth"].isoformat()
        if patient["date_of_birth"]
        else ""
    )

    if request.method == "POST":

        errors, cleaned_data = validate_profile(
            request.form
        )

        form_data.update(request.form.to_dict())

        if not errors:

            try:

                Patient.update_profile(
                    current_user.id,
                    cleaned_data
                )

                flash(
                    "Your profile has been updated successfully.",
                    "success"
                )

                return redirect(
                    url_for("patient.profile")
                )

            except mysql.connector.Error:

                current_app.logger.exception(
                    "Patient profile update failed"
                )

                errors["general"] = (
                    "Unable to update your profile. "
                    "Please try again later."
                )

    age = calculate_age(
        patient["date_of_birth"]
    )

    return render_template(
        "patient/profile.html",
        patient=patient,
        form_data=form_data,
        errors=errors,
        age=age,
        districts=KERALA_DISTRICTS,
        blood_groups=BLOOD_GROUPS,
        sex_options=SEX_OPTIONS,
        today=date.today().isoformat()
    )