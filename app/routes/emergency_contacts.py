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

from app.models.emergency_contact import (
    EmergencyContact
)

from app.utils.decorators import role_required

from app.utils.validators import (
    validate_emergency_contact,
    CONTACT_RELATIONSHIPS
)


emergency_contacts_bp = Blueprint(
    "emergency_contacts",
    __name__,
    url_prefix="/patient/emergency-contacts"
)


def get_patient_id():

    patient = Patient.get_by_user_id(
        current_user.id
    )

    if patient is None:
        abort(404)

    return patient["id"]


# ====================================
# View Emergency Contacts
# ====================================

@emergency_contacts_bp.route("/")
@role_required("patient")
def index():

    patient_id = get_patient_id()

    search = request.args.get(
        "search", ""
    ).strip()[:150]

    contacts = EmergencyContact.get_all(
        patient_id,
        search
    )

    statistics = EmergencyContact.get_statistics(
        patient_id
    )

    primary_contact = EmergencyContact.get_primary(
        patient_id
    )

    return render_template(
        "patient/emergency_contacts.html",
        contacts=contacts,
        statistics=statistics,
        primary_contact=primary_contact,
        search=search
    )


# ====================================
# Add Emergency Contact
# ====================================

@emergency_contacts_bp.route(
    "/add",
    methods=["GET", "POST"]
)
@role_required("patient")
def add():

    patient_id = get_patient_id()

    errors = {}

    form_data = {
        "full_name": "",
        "relationship": "",
        "phone": "",
        "alternate_phone": "",
        "email": "",
        "address": "",
        "is_primary": False,
        "consent_given": False
    }

    if request.method == "POST":

        errors, data = validate_emergency_contact(
            request.form
        )

        form_data = data

        if not errors:

            try:

                EmergencyContact.create(
                    patient_id,
                    data
                )

                flash(
                    "Emergency contact added successfully.",
                    "success"
                )

                return redirect(
                    url_for("emergency_contacts.index")
                )

            except mysql.connector.IntegrityError as error:

                if error.errno == 1062:

                    errors["general"] = (
                        "A contact with this number "
                        "already exists or a contact "
                        "selection conflict occurred."
                    )

                else:

                    errors["general"] = (
                        "Unable to save the contact."
                    )

            except mysql.connector.Error:

                current_app.logger.error(
                    "Emergency contact creation failed."
                )

                errors["general"] = (
                    "Unable to save contact. Try again."
                )

    return render_template(
        "patient/emergency_contact_form.html",
        mode="add",
        form_data=form_data,
        errors=errors,
        relationships=CONTACT_RELATIONSHIPS,
        existing_primary=False
    )


# ====================================
# Edit Emergency Contact
# ====================================

@emergency_contacts_bp.route(
    "/<int:contact_id>/edit",
    methods=["GET", "POST"]
)
@role_required("patient")
def edit(contact_id):

    patient_id = get_patient_id()

    contact = EmergencyContact.get_by_id(
        contact_id,
        patient_id
    )

    if contact is None:
        abort(404)

    errors = {}

    form_data = dict(contact)

    if request.method == "POST":

        errors, data = validate_emergency_contact(
            request.form
        )

        form_data = data

        if not errors:

            try:

                updated = EmergencyContact.update(
                    contact_id,
                    patient_id,
                    data
                )

                if not updated:
                    abort(404)

                flash(
                    "Emergency contact updated successfully.",
                    "success"
                )

                return redirect(
                    url_for("emergency_contacts.index")
                )

            except mysql.connector.IntegrityError as error:

                if error.errno == 1062:

                    errors["general"] = (
                        "This phone number is already "
                        "registered or a contact "
                        "selection conflict occurred."
                    )

                else:

                    errors["general"] = (
                        "Unable to update the contact."
                    )

            except mysql.connector.Error:

                current_app.logger.error(
                    "Emergency contact update failed."
                )

                errors["general"] = (
                    "Unable to update contact."
                )

    return render_template(
        "patient/emergency_contact_form.html",
        mode="edit",
        contact_id=contact_id,
        form_data=form_data,
        errors=errors,
        relationships=CONTACT_RELATIONSHIPS,
        existing_primary=bool(contact["is_primary"])
    )


# ====================================
# Set Primary Contact
# ====================================

@emergency_contacts_bp.route(
    "/<int:contact_id>/primary",
    methods=["POST"]
)
@role_required("patient")
def set_primary(contact_id):

    patient_id = get_patient_id()

    try:

        updated = EmergencyContact.set_primary(
            contact_id,
            patient_id
        )

        if not updated:
            abort(404)

        flash(
            "Primary emergency contact updated.",
            "success"
        )

    except mysql.connector.Error:

        current_app.logger.error(
            "Primary contact update failed."
        )

        flash(
            "Unable to update primary contact.",
            "error"
        )

    return redirect(
        url_for("emergency_contacts.index")
    )


# ====================================
# Delete Emergency Contact
# ====================================

@emergency_contacts_bp.route(
    "/<int:contact_id>/delete",
    methods=["POST"]
)
@role_required("patient")
def delete(contact_id):

    patient_id = get_patient_id()

    try:

        deleted = EmergencyContact.delete(
            contact_id,
            patient_id
        )

        if not deleted:
            abort(404)

        flash(
            "Emergency contact deleted successfully.",
            "success"
        )

    except mysql.connector.Error:

        current_app.logger.error(
            "Emergency contact deletion failed."
        )

        flash(
            "Unable to delete emergency contact.",
            "error"
        )

    return redirect(
        url_for("emergency_contacts.index")
    )