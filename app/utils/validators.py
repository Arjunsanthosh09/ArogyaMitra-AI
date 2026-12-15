import re
from datetime import date
from datetime import date

from email_validator import (
    validate_email,
    EmailNotValidError
)


def validate_registration(data):

    errors = {}

    full_name = data.get("full_name", "").strip()
    email = data.get("email", "").strip()
    phone = data.get("phone", "").strip()
    password = data.get("password", "")
    confirm_password = data.get("confirm_password", "")

    # Full name validation

    if len(full_name) < 2 or len(full_name) > 100:

        errors["full_name"] = (
            "Full name must contain 2 to 100 characters."
        )

    # Email validation

    try:

        result = validate_email(
            email,
            check_deliverability=False
        )

        email = result.normalized.lower()

        if len(email) > 254:

            errors["email"] = "Email address is too long."

    except EmailNotValidError:

        errors["email"] = (
            "Please enter a valid email address."
        )

    # Indian mobile number validation

    phone = re.sub(r"[\s-]", "", phone)

    if phone.startswith("+91"):

        phone = phone[3:]

    if not re.fullmatch(r"[6-9]\d{9}", phone):

        errors["phone"] = (
            "Enter a valid 10-digit Indian mobile number."
        )

    # Password validation

    if len(password) < 12:

        errors["password"] = (
            "Password must contain at least 12 characters."
        )

    elif len(password) > 128:

        errors["password"] = (
            "Password must not exceed 128 characters."
        )

    # Confirm password

    if password != confirm_password:

        errors["confirm_password"] = (
            "Passwords do not match."
        )

    # Academic prototype acknowledgement

    if data.get("consent") != "yes":

        errors["consent"] = (
            "Please acknowledge the academic project notice."
        )

    cleaned_data = {
        "full_name": full_name,
        "email": email,
        "phone": phone,
        "password": password
    }

    return errors, cleaned_data




KERALA_DISTRICTS = [
    "Alappuzha",
    "Ernakulam",
    "Idukki",
    "Kannur",
    "Kasaragod",
    "Kollam",
    "Kottayam",
    "Kozhikode",
    "Malappuram",
    "Palakkad",
    "Pathanamthitta",
    "Thiruvananthapuram",
    "Thrissur",
    "Wayanad"
]


BLOOD_GROUPS = [
    "A+",
    "A-",
    "B+",
    "B-",
    "AB+",
    "AB-",
    "O+",
    "O-"
]


SEX_OPTIONS = [
    "male",
    "female",
    "other"
]


def calculate_age(date_of_birth):

    if not date_of_birth:

        return None

    today = date.today()

    age = today.year - date_of_birth.year

    if (
        (today.month, today.day) <
        (date_of_birth.month, date_of_birth.day)
    ):

        age -= 1

    return age


def validate_profile(form):

    errors = {}

    full_name = form.get("full_name", "").strip()

    phone = form.get("phone", "").strip()

    dob = form.get("date_of_birth", "").strip()

    sex = form.get("sex", "").strip()

    blood_group = form.get("blood_group", "").strip()

    district = form.get("district", "").strip()

    preferred_language = form.get(
        "preferred_language", "en"
    ).strip()

    # Full name validation

    if not 2 <= len(full_name) <= 100:

        errors["full_name"] = (
            "Full name must contain 2 to 100 characters."
        )

    # Mobile number validation

    phone = re.sub(r"[\s-]", "", phone)

    if phone.startswith("+91"):

        phone = phone[3:]

    if not re.fullmatch(r"[6-9]\d{9}", phone):

        errors["phone"] = (
            "Enter a valid 10-digit Indian mobile number."
        )

    # Date of birth validation

    date_of_birth = None

    if dob:

        try:

            date_of_birth = date.fromisoformat(dob)

            age = calculate_age(date_of_birth)

            if age < 0 or age > 120:

                errors["date_of_birth"] = (
                    "Please enter a valid date of birth."
                )

        except ValueError:

            errors["date_of_birth"] = (
                "Invalid date format."
            )

    # Sex validation

    if sex and sex not in SEX_OPTIONS:

        errors["sex"] = "Please select a valid option."

    # Blood group validation

    if blood_group and blood_group not in BLOOD_GROUPS:

        errors["blood_group"] = (
            "Please select a valid blood group."
        )

    # District validation

    if district and district not in KERALA_DISTRICTS:

        errors["district"] = (
            "Please select a valid Kerala district."
        )

    # Language validation

    if preferred_language not in ["en", "ml"]:

        errors["preferred_language"] = (
            "Please select a supported language."
        )

    cleaned_data = {
        "full_name": full_name,
        "phone": phone,
        "date_of_birth": date_of_birth,
        "sex": sex or None,
        "blood_group": blood_group or None,
        "district": district or None,
        "preferred_language": preferred_language
    }

    return errors, cleaned_data



MEDICAL_CATEGORIES = {
    "condition": "Chronic Condition",
    "allergy": "Allergy",
    "surgery": "Surgery",
    "medication": "Medication",
    "illness": "Previous Illness",
    "family_history": "Family History",
    "hospitalisation": "Hospitalisation",
    "other": "Other"
}


MEDICAL_STATUSES = {
    "active": "Active",
    "resolved": "Resolved",
    "ongoing": "Ongoing",
    "unknown": "Unknown"
}


def validate_medical_record(form):

    errors = {}

    title = form.get("title", "").strip()

    category = form.get("category", "").strip()

    description = form.get(
        "description", ""
    ).strip()

    status = form.get(
        "status", "unknown"
    ).strip()

    raw_date = form.get(
        "event_date", ""
    ).strip()

    event_date = None

    if not 2 <= len(title) <= 150:
        errors["title"] = (
            "Enter a title between 2 and 150 characters."
        )

    if category not in MEDICAL_CATEGORIES:
        errors["category"] = (
            "Select a valid medical category."
        )

    if not 3 <= len(description) <= 5000:
        errors["description"] = (
            "Description must contain 3 to 5000 characters."
        )

    if status not in MEDICAL_STATUSES:
        errors["status"] = (
            "Select a valid status."
        )

    if raw_date:
        try:
            event_date = date.fromisoformat(raw_date)

            if event_date > date.today():
                errors["event_date"] = (
                    "The event date cannot be in the future."
                )

        except ValueError:
            errors["event_date"] = (
                "Enter a valid date."
            )

    data = {
        "title": title,
        "category": category,
        "description": description,
        "status": status,
        "event_date": event_date
    }

    return errors, data

import re

from email_validator import (
    validate_email,
    EmailNotValidError
)


CONTACT_RELATIONSHIPS = [
    "Father",
    "Mother",
    "Spouse",
    "Brother",
    "Sister",
    "Son",
    "Daughter",
    "Guardian",
    "Friend",
    "Relative",
    "Caregiver",
    "Other"
]


def normalize_contact_phone(phone):

    phone = re.sub(r"[\s-]", "", phone)

    if phone.startswith("+91"):
        phone = phone[3:]

    return phone


def validate_emergency_contact(form):

    errors = {}

    full_name = form.get(
        "full_name", ""
    ).strip()

    relationship = form.get(
        "relationship", ""
    ).strip()

    phone = normalize_contact_phone(
        form.get("phone", "")
    )

    alternate_phone = normalize_contact_phone(
        form.get("alternate_phone", "")
    )

    email = form.get("email", "").strip()

    address = form.get("address", "").strip()

    is_primary = (
        form.get("is_primary") == "yes"
    )

    consent_given = (
        form.get("consent_given") == "yes"
    )

    # Full name

    if not 2 <= len(full_name) <= 150:

        errors["full_name"] = (
            "Enter a valid name between "
            "2 and 150 characters."
        )

    # Relationship

    if relationship not in CONTACT_RELATIONSHIPS:

        errors["relationship"] = (
            "Select a valid relationship."
        )

    # Primary phone

    if not re.fullmatch(r"[6-9]\d{9}", phone):

        errors["phone"] = (
            "Enter a valid 10-digit Indian "
            "mobile number."
        )

    # Alternative phone

    if alternate_phone:

        if not re.fullmatch(
            r"[6-9]\d{9}", alternate_phone
        ):

            errors["alternate_phone"] = (
                "Enter a valid alternative "
                "mobile number."
            )

        elif alternate_phone == phone:

            errors["alternate_phone"] = (
                "Alternative number must be "
                "different from the primary number."
            )

    # Email

    if email:

        try:

            result = validate_email(
                email,
                check_deliverability=False
            )

            email = result.normalized

            if len(email) > 254:
                errors["email"] = "Email is too long."

        except EmailNotValidError:

            errors["email"] = (
                "Enter a valid email address."
            )

    # Address

    if len(address) > 500:

        errors["address"] = (
            "Address cannot exceed 500 characters."
        )

    # Permission acknowledgement

    if not consent_given:

        errors["consent_given"] = (
            "Confirm that you have permission "
            "to store this contact's information."
        )

    data = {
        "full_name": full_name,
        "relationship": relationship,
        "phone": phone,
        "alternate_phone": alternate_phone or None,
        "email": email or None,
        "address": address or None,
        "is_primary": is_primary,
        "consent_given": int(consent_given)
    }

    return errors, data

def validate_medical_card(form):

    errors = {}

    emergency_notes = form.get(
        "emergency_notes", ""
    ).strip()

    if len(emergency_notes) > 2000:

        errors["emergency_notes"] = (
            "Emergency notes cannot exceed "
            "2000 characters."
        )

    data = {
        "emergency_notes": emergency_notes or None
    }

    return errors, data