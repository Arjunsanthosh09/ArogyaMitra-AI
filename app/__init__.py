from datetime import timedelta

from flask import Flask, app
from app.routes.medical_history import medical_history_bp
from app.config import Config
from app.routes.emergency_contacts import (
    emergency_contacts_bp
)
from app.services.triage_service import (
    init_triage_service
)
from app.services.symptom_extractor import (
    init_symptom_extractor
)
from app.services.adaptive_questioning import (
    init_adaptive_questioning
)
from app.services.offline_medical_catalog import (
    init_offline_medical_catalog
)
from app.routes.research_assessment import (
    research_assessment_bp,
    init_research_assessment
)
from app.routes.medical_card import medical_card_bp
from app.extensions import (
    csrf,
    login_manager,
    limiter,
    init_db,
    test_db_connection
)
from app.services.prediction_service import (
    init_prediction_service
)

from app.models.user import User



def create_app():

    app = Flask(__name__)

    app.config.from_object(Config)

    if not app.config["SECRET_KEY"]:

        raise RuntimeError(
            "SECRET_KEY is missing from the .env file"
        )
    app.register_blueprint(emergency_contacts_bp)
    app.register_blueprint(medical_card_bp)
    # Session configuration
    app.register_blueprint(medical_history_bp)
    app.config["PERMANENT_SESSION_LIFETIME"] = (
        timedelta(minutes=30)
    )

    app.config["REMEMBER_COOKIE_DURATION"] = (
        timedelta(days=7)
    )

    app.config["REMEMBER_COOKIE_HTTPONLY"] = True

    app.config["REMEMBER_COOKIE_SAMESITE"] = "Lax"

    app.config["REMEMBER_COOKIE_SECURE"] = (
        app.config["SESSION_COOKIE_SECURE"]
    )

    # Initialise extensions

    csrf.init_app(app)

    login_manager.init_app(app)

    limiter.init_app(app)

    init_db(app)
    init_prediction_service(app)
    # Load authenticated users

    @login_manager.user_loader
    def load_user(user_id):

        try:

            user = User.get_by_id(int(user_id))

        except (ValueError, TypeError):

            return None

        if user and user.is_active:

            return user

        return None

    # Private directories

    for folder in [
        "UPLOAD_FOLDER",
        "PRESCRIPTION_FOLDER",
        "LAB_REPORT_FOLDER"
    ]:

        app.config[folder].mkdir(
            parents=True,
            exist_ok=True
        )

    # Register blueprints

    from app.routes.main import main_bp
    from app.routes.auth import auth_bp
    from app.routes.patient import patient_bp

    app.register_blueprint(main_bp)
    app.register_blueprint(auth_bp)
    app.register_blueprint(patient_bp)

    # Prevent caching of authenticated pages

    @app.after_request
    def secure_response(response):

        from flask_login import current_user

        if current_user.is_authenticated:

            response.headers["Cache-Control"] = (
                "no-store, private"
            )

        response.headers["X-Content-Type-Options"] = (
            "nosniff"
        )

        response.headers["X-Frame-Options"] = "DENY"

        response.headers["Referrer-Policy"] = (
            "strict-origin-when-cross-origin"
        )

        return response

    # Database connection test

    with app.app_context():

        if test_db_connection():

            print(
                "[SUCCESS] MySQL connected successfully."
            )

        else:

            print(
                "[ERROR] MySQL connection failed."
            )
    # Initialise AI prediction service
    init_prediction_service(app)

    # Initialise emergency screening service
    init_triage_service(app)
    # Initialise prediction service
    init_prediction_service(app)

    # Initialise emergency screening
    init_triage_service(app)

    # Initialise symptom extraction
    init_symptom_extractor(app)

    # Phase 13 - Disease prediction
    init_prediction_service(app)

    # Phase 14 - Emergency screening
    init_triage_service(app)

    # Phase 15 - Symptom extraction
    init_symptom_extractor(app)

    # Phase 16 - Adaptive questioning
    init_adaptive_questioning(app)

    init_prediction_service(app)

    init_triage_service(app)

    init_symptom_extractor(app)

    init_adaptive_questioning(app)

    init_research_assessment(app)

    app.register_blueprint(
        research_assessment_bp
    )
        # Phase 19.1 - Offline Medical Information Catalog

    app.config["RESEARCH_MEDICAL_CATALOG_ENABLED"] = True

    init_offline_medical_catalog(app)

    return app


