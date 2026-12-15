import re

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