import mysql.connector

from flask import (
    Blueprint,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    session,
    current_app
)

from flask_login import (
    login_user,
    logout_user,
    login_required,
    current_user
)

from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from app.models.user import User
from app.extensions import limiter
from app.utils.validators import validate_registration


auth_bp = Blueprint("auth", __name__)

# Used to reduce timing differences when an email does not exist.
DUMMY_PASSWORD_HASH = generate_password_hash(
    "not-a-real-account-password"
)


# =====================================
# Patient Registration
# =====================================

@auth_bp.route("/register", methods=["GET", "POST"])
@limiter.limit("5 per minute", methods=["POST"])
def register():

    if current_user.is_authenticated:

        return redirect(url_for("main.index"))

    errors = {}

    if request.method == "POST":

        errors, data = validate_registration(request.form)

        if not errors:

            try:

                if User.get_by_email(data["email"]):

                    errors["email"] = (
                        "An account already exists with this email."
                    )

                else:

                    User.create_patient(
                        full_name=data["full_name"],
                        email=data["email"],
                        phone=data["phone"],
                        password=data["password"]
                    )

                    flash(
                        "Registration successful! Please log in.",
                        "success"
                    )

                    return redirect(url_for("auth.login"))

            except mysql.connector.IntegrityError as error:

                if error.errno == 1062:

                    errors["email"] = (
                        "An account with these details already exists."
                    )

                else:

                    current_app.logger.exception(
                        "Registration integrity error"
                    )

                    errors["general"] = (
                        "Registration failed. Please try again."
                    )

            except mysql.connector.Error:

                current_app.logger.exception(
                    "Patient registration failed"
                )

                errors["general"] = (
                    "Registration failed. Please try again later."
                )

    return render_template(
        "auth/register.html",
        errors=errors
    )


# =====================================
# Patient Login
# =====================================

@auth_bp.route("/login", methods=["GET", "POST"])
@limiter.limit("10 per minute", methods=["POST"])
def login():

    if current_user.is_authenticated:

        if current_user.role == "patient":

            return redirect(
                url_for("patient.dashboard")
            )

        return redirect(url_for("main.index"))

    error = None

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        remember = (
            request.form.get("remember") == "yes"
        )

        if not email or not password:

            error = "Please enter your email and password."

        elif len(email) > 254 or len(password) > 128:

            error = "Invalid email or password."

        else:

            try:

                user = User.get_by_email(email)

                if user:

                    valid_password = user.verify_password(
                        password
                    )

                else:

                    check_password_hash(
                        DUMMY_PASSWORD_HASH,
                        password
                    )

                    valid_password = False

                if (
                    user
                    and valid_password
                    and user.is_active
                    and user.role == "patient"
                ):

                    session.clear()

                    login_user(
                        user,
                        remember=remember
                    )

                    flash(
                        f"Welcome back, {user.full_name}!",
                        "success"
                    )

                    return redirect(
                        url_for("patient.dashboard")
                    )

                error = "Invalid email or password."

            except mysql.connector.Error:

                current_app.logger.exception(
                    "Patient login failed"
                )

                error = (
                    "Unable to log in. Please try again later."
                )

    return render_template(
        "auth/login.html",
        error=error
    )


# =====================================
# Secure Logout
# =====================================

@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():

    session.clear()

    logout_user()

    flash(
        "You have been logged out successfully.",
        "success"
    )

    return redirect(url_for("main.index"))