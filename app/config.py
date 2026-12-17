import os
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


class Config:

    # Application configuration
    SECRET_KEY = os.getenv("SECRET_KEY")

    DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"

    # MySQL configuration
    DB_HOST = os.getenv("DB_HOST", "localhost")
    DB_PORT = int(os.getenv("DB_PORT", "3306"))
    DB_USER = os.getenv("DB_USER", "root")
    DB_PASSWORD = os.getenv("DB_PASSWORD", "")
    DB_NAME = os.getenv("DB_NAME", "arogyamitra")

    # Project directories
    BASE_DIR = BASE_DIR

    DATASET_FOLDER = BASE_DIR / "datasets"

    MODEL_FOLDER = BASE_DIR / "trained_models"

    VECTOR_STORE_FOLDER = BASE_DIR / "rag" / "vector_store"

    UPLOAD_FOLDER = BASE_DIR / "instance" / "private_uploads"

    PRESCRIPTION_FOLDER = UPLOAD_FOLDER / "prescriptions"

    LAB_REPORT_FOLDER = UPLOAD_FOLDER / "lab_reports"

    # Maximum upload size: 16 MB
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024

    # Session security
    SESSION_COOKIE_HTTPONLY = True

    SESSION_COOKIE_SAMESITE = "Lax"

    SESSION_COOKIE_SECURE = (
        os.getenv("COOKIE_SECURE", "0") == "1"
    )

    # Application information
    APP_NAME = "ArogyaMitra AI"

    APP_VERSION = "1.0.0"

    DEFAULT_LANGUAGE = "en"

    SUPPORTED_LANGUAGES = ["en", "ml"]
    RESEARCH_MEDICAL_CATALOG_ENABLED = True