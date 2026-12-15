import re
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