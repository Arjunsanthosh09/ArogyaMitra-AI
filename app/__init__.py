from datetime import timedelta

from flask import Flask
from flask_login import current_user

from app.config import Config
from app.models.user import User

# Extensions
from app.extensions import (
    csrf,
    login_manager,
    limiter,
    init_db,
    test_db_connection
)

# Blueprints
from app.routes.medical_history import medical_history_bp
from app.routes.emergency_contacts import emergency_contacts_bp
from app.routes.medical_card import medical_card_bp

from app.routes.research_assessment import (
    research_assessment_bp,
    init_research_assessment
)

# AI Services
from app.services.prediction_service import (
    init_prediction_service
)
from app.routes.lab_report_routes import (
    configure_lab_report_limits,
    init_lab_reports
)
from app.routes.medication_review_routes import (
    init_medication_review
)
from app.routes.medication_review_routes import (
    init_medication_review
)
from app.routes.family_medical_card_routes import (
    init_family_medical_card
)
from app.routes.prescription_vision_routes import (
    init_prescription_vision
)
from app.routes.prescription_analysis_routes import (
    init_prescription_analysis
)
from app.routes.prescription_upload_routes import (
    configure_prescription_upload_limits,
    init_prescription_uploads
)
from app.routes.family_reminder_routes import (
    init_family_reminders
)
from app.routes.family_assessment_routes import (
    init_family_assessment
)
from app.services.triage_service import (
    init_triage_service
)
from app.routes.prescription_ocr_routes import (
    init_prescription_ocr
)
from app.routes.emergency_sos_routes import (
    init_emergency_sos
)
from app.routes.research_chatbot import (
    init_research_chatbot
)
from app.routes.hospital_directory import (
    init_hospital_directory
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
from app.routes.family_profiles import (
    init_family_health
)
from app.routes.family_medical_history_routes import (
    init_family_history
)
from app.services.unified_assessment_service import (
    init_unified_assessment
)


def create_app():

    # ==========================================
    # APPLICATION CONFIGURATION
    # ==========================================

    app = Flask(__name__)

    app.config.from_object(Config)
    app.config.from_object(Config)
    configure_prescription_upload_limits(app)
    # Hospital academic demonstration mode  
    app.config["HOSPITAL_ACADEMIC_DEMO_MODE"] = True
    if not app.config["SECRET_KEY"]:
        raise RuntimeError(
            "SECRET_KEY is missing from the .env file"
        )

    # Enable offline medical knowledge
    app.config["RESEARCH_MEDICAL_CATALOG_ENABLED"] = True

    # ==========================================
    # SESSION CONFIGURATION
    # ==========================================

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

    configure_lab_report_limits(app)
    # ==========================================
    # INITIALIZE FLASK EXTENSIONS
    # ==========================================

    csrf.init_app(app)

    login_manager.init_app(app)

    limiter.init_app(app)

    init_db(app)

    # ==========================================
    # AUTHENTICATED USER LOADER
    # ==========================================

    @login_manager.user_loader
    def load_user(user_id):

        try:
            user = User.get_by_id(int(user_id))

        except (ValueError, TypeError):
            return None

        if user and user.is_active:
            return user

        return None

    # ==========================================
    # CREATE PRIVATE DIRECTORIES
    # ==========================================

    for folder in [
        "UPLOAD_FOLDER",
        "PRESCRIPTION_FOLDER",
        "LAB_REPORT_FOLDER"
    ]:

        app.config[folder].mkdir(
            parents=True,
            exist_ok=True
        )

    # ==========================================
    # REGISTER BLUEPRINTS
    # ==========================================

    from app.routes.main import main_bp
    from app.routes.auth import auth_bp
    from app.routes.patient import patient_bp

    app.register_blueprint(main_bp)

    app.register_blueprint(auth_bp)

    app.register_blueprint(patient_bp)

    app.register_blueprint(emergency_contacts_bp)

    app.register_blueprint(medical_card_bp)

    app.register_blueprint(medical_history_bp)

    # ==========================================
    # SECURITY HEADERS
    # ==========================================

    @app.after_request
    def secure_response(response):

        if current_user.is_authenticated:
            response.headers.setdefault(
                "Cache-Control", "no-store, private"
            )

        response.headers.setdefault(
            "X-Content-Type-Options", "nosniff"
        )

        response.headers.setdefault(
            "X-Frame-Options", "DENY"
        )

        response.headers.setdefault(
            "Referrer-Policy",
            "strict-origin-when-cross-origin"
        )

        return response
    # ==========================================
    # DATABASE CONNECTION TEST
    # ==========================================

    with app.app_context():

        if test_db_connection():

            print(
                "[SUCCESS] MySQL connected successfully."
            )

        else:

            print(
                "[ERROR] MySQL connection failed."
            )

    # ==========================================
    # INITIALIZE AI SERVICES
    # ==========================================

    # 1. Hybrid disease prediction
    init_prediction_service(app)

    # 2. Emergency warning screening
    init_triage_service(app)

    # 3. Symptom extraction
    init_symptom_extractor(app)

    # 4. Adaptive questioning
    init_adaptive_questioning(app)

    # 5. Research assessment
    init_research_assessment(app)

    # Register assessment routes
    app.register_blueprint(research_assessment_bp)

    # 6. Offline medical knowledge catalog
    init_offline_medical_catalog(app)

    # 7. Unified AI assessment
    init_unified_assessment(app)

    app.config["RESEARCH_CHATBOT_ENABLED"] = True

    init_research_chatbot(app)
    
    # Hospital directory
    init_hospital_directory(app)
    
    # Family Healthcare
    init_family_health(app)

    # Phase 21.2 - Family Medical History
    init_family_history(app)
    
    # Family AI Symptom Checker
    init_family_assessment(app)
    
    init_family_medical_card(app)
    # Family Healthcare Reminders
    init_family_reminders(app)

    # Phase 22 — Emergency SOS
    init_emergency_sos(app)
    # Phase 23.1 — Prescription Upload
    init_prescription_uploads(app)
    
    # Prescription OCR engine
    init_prescription_ocr(app)
    
    # AI prescription analysis module — NEW
    init_prescription_analysis(app)
    
    init_prescription_vision(app)
    
    init_medication_review(app)
    
    init_lab_reports(app)
    return app