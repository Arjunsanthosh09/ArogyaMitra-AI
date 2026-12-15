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