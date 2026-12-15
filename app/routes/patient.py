from flask import Blueprint, render_template, abort

from flask_login import current_user

from app.models.patient import Patient
from app.utils.decorators import role_required


patient_bp = Blueprint(
    "patient",
    __name__,
    url_prefix="/patient"
)


@patient_bp.route("/dashboard")
@role_required("patient")
def dashboard():

    patient = Patient.get_by_user_id(
        current_user.id
    )

    if patient is None:

        abort(404)

    return render_template(
        "patient/dashboard.html",
        patient=patient
    )