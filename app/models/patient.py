from app.extensions import get_db


class Patient:

    @staticmethod
    def get_by_user_id(user_id):

        cursor = get_db().cursor(dictionary=True)

        try:

            query = """
                SELECT
                    patients.*,
                    users.full_name,
                    users.email,
                    users.phone,
                    users.preferred_language

                FROM patients

                INNER JOIN users
                    ON patients.user_id = users.id

                WHERE patients.user_id = %s
            """

            cursor.execute(query, (user_id,))

            return cursor.fetchone()

        finally:

            cursor.close()

    @staticmethod
    def update_profile(user_id, data):

        db = get_db()
        cursor = db.cursor()

        try:

            # Update account information

            user_query = """
                UPDATE users

                SET
                    full_name = %s,
                    phone = %s,
                    preferred_language = %s

                WHERE id = %s
            """

            cursor.execute(
                user_query,
                (
                    data["full_name"],
                    data["phone"],
                    data["preferred_language"],
                    user_id
                )
            )

            # Update patient information

            patient_query = """
                UPDATE patients

                SET
                    date_of_birth = %s,
                    sex = %s,
                    blood_group = %s,
                    district = %s

                WHERE user_id = %s
            """

            cursor.execute(
                patient_query,
                (
                    data["date_of_birth"],
                    data["sex"],
                    data["blood_group"],
                    data["district"],
                    user_id
                )
            )

            db.commit()

            return True

        except Exception:

            db.rollback()
            raise

        finally:

            cursor.close()