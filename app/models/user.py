from flask_login import UserMixin
from werkzeug.security import (
    generate_password_hash,
    check_password_hash
)

from app.extensions import get_db


class User(UserMixin):

    def __init__(self, data):

        self.id = data["id"]
        self.full_name = data["full_name"]
        self.email = data["email"]
        self.phone = data["phone"]
        self.password_hash = data["password_hash"]
        self.role = data["role"]
        self.preferred_language = data["preferred_language"]
        self.active = bool(data["is_active"])

    @property
    def is_active(self):

        return self.active

    def get_id(self):

        return str(self.id)

    def verify_password(self, password):

        return check_password_hash(
            self.password_hash,
            password
        )

    @staticmethod
    def get_by_id(user_id):

        cursor = get_db().cursor(dictionary=True)

        try:

            cursor.execute(
                "SELECT * FROM users WHERE id = %s",
                (user_id,)
            )

            data = cursor.fetchone()

            return User(data) if data else None

        finally:

            cursor.close()

    @staticmethod
    def get_by_email(email):

        cursor = get_db().cursor(dictionary=True)

        try:

            cursor.execute(
                "SELECT * FROM users WHERE email = %s",
                (email,)
            )

            data = cursor.fetchone()

            return User(data) if data else None

        finally:

            cursor.close()

    @staticmethod
    def create_patient(full_name, email, phone, password):

        db = get_db()
        cursor = db.cursor()

        try:

            password_hash = generate_password_hash(password)

            query = """
                INSERT INTO users (
                    full_name,
                    email,
                    phone,
                    password_hash,
                    role,
                    preferred_language,
                    is_active
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """

            cursor.execute(
                query,
                (
                    full_name,
                    email,
                    phone,
                    password_hash,
                    "patient",
                    "en",
                    1
                )
            )

            user_id = cursor.lastrowid

            cursor.execute(
                """
                INSERT INTO patients (user_id)
                VALUES (%s)
                """,
                (user_id,)
            )

            db.commit()

            return user_id

        except Exception:

            db.rollback()
            raise

        finally:

            cursor.close()