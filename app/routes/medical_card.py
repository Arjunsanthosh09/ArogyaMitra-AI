import mysql.connector

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    abort,
    send_file,
    current_app
)

from flask_login import current_user

from app.models.patient import Patient
from app.models.medical_card import MedicalCard

from app.services.medical_card_service import (
    MedicalCardService
)

from app.utils.decorators import role_required

from app.utils.validators import (
    validate_medical_card
)


medical_card_bp = Blueprint(
    "medical_card",
    __name__,
    url_prefix="/patient/medical-card"
)


# ====================================
# View Medical Card
# ====================================

@medical_card_bp.route("/")
@role_required("patient")
def index():

    card = MedicalCardService.get_card_data(
        current_user.id
    )

    if card is None:
        abort(404)

    return render_template(
        "patient/medical_card.html",
        card=card
    )


# ====================================
# Edit Emergency Notes
# ====================================

@medical_card_bp.route(
    "/edit",
    methods=["GET", "POST"]
)
@role_required("patient")
def edit():

    patient = Patient.get_by_user_id(
        current_user.id
    )

    if patient is None:
        abort(404)

    existing_card = MedicalCard.get_by_patient_id(
        patient["id"]
    )

    errors = {}

    form_data = {
        "emergency_notes": (
            existing_card.get("emergency_notes") or ""
            if existing_card else ""
        )
    }

    if request.method == "POST":

        errors, data = validate_medical_card(
            request.form
        )

        form_data = data

        if not errors:

            try:

                MedicalCard.save_notes(
                    patient["id"],
                    data["emergency_notes"]
                )

                flash(
                    "Emergency notes updated successfully.",
                    "success"
                )

                return redirect(
                    url_for("medical_card.index")
                )

            except mysql.connector.Error:

                current_app.logger.error(
                    "Medical card notes update failed."
                )

                errors["general"] = (
                    "Unable to save emergency notes. "
                    "Please try again."
                )

    return render_template(
        "patient/edit_medical_card.html",
        form_data=form_data,
        errors=errors
    )


# ====================================
# Download Medical Card PDF
# ====================================

@medical_card_bp.route("/download")
@role_required("patient")
def download():

    card = MedicalCardService.get_card_data(
        current_user.id
    )

    if card is None:
        abort(404)

    try:

        pdf_buffer = MedicalCardService.generate_pdf(
            card
        )

    except Exception:

        current_app.logger.error(
            "Medical card PDF generation failed."
        )

        flash(
            "Unable to generate the medical card PDF.",
            "error"
        )

        return redirect(
            url_for("medical_card.index")
        )

    response = send_file(
        pdf_buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=(
            f'ArogyaMitra-{card["card_id"]}.pdf'
        ),
        max_age=0
    )

    response.headers["Cache-Control"] = (
        "no-store, private"
    )

    return response