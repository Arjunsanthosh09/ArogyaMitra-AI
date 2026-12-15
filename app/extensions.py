import mysql.connector

from flask import current_app, g
from flask_wtf.csrf import CSRFProtect
from flask_login import LoginManager
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address


csrf = CSRFProtect()

login_manager = LoginManager()

login_manager.login_view = "auth.login"
login_manager.login_message = "Please log in to continue."
login_manager.login_message_category = "info"

login_manager.session_protection = "strong"


limiter = Limiter(
    key_func=get_remote_address,
    storage_uri="memory://"
)


def get_db():

    if "db" not in g:

        g.db = mysql.connector.connect(
            host=current_app.config["DB_HOST"],
            port=current_app.config["DB_PORT"],
            user=current_app.config["DB_USER"],
            password=current_app.config["DB_PASSWORD"],
            database=current_app.config["DB_NAME"],
            charset="utf8mb4",
            autocommit=False,
            connection_timeout=10
        )

    return g.db


def close_db(error=None):

    db = g.pop("db", None)

    if db is not None:
        db.close()


def init_db(app):

    app.teardown_appcontext(close_db)


def test_db_connection():

    cursor = None

    try:

        cursor = get_db().cursor()
        cursor.execute("SELECT 1")
        cursor.fetchone()

        return True

    except mysql.connector.Error:

        current_app.logger.exception(
            "MySQL database connection failed"
        )

        return False

    finally:

        if cursor is not None:
            cursor.close()