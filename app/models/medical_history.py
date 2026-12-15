from app.extensions import get_db


class MedicalHistory:

    @staticmethod
    def get_all(patient_id, search="", category=""):

        cursor = get_db().cursor(dictionary=True)

        try:
            query = """
                SELECT *
                FROM medical_history
                WHERE patient_id = %s
            """

            params = [patient_id]

            if search:
                query += """
                    AND (
                        title LIKE %s
                        OR description LIKE %s
                    )
                """

                params.extend([
                    f"%{search}%",
                    f"%{search}%"
                ])

            if category:
                query += " AND category = %s"
                params.append(category)

            query += """
                ORDER BY
                    COALESCE(event_date, DATE(recorded_at)) DESC,
                    id DESC
            """

            cursor.execute(query, tuple(params))

            return cursor.fetchall()

        finally:
            cursor.close()

    @staticmethod
    def get_by_id(record_id, patient_id):

        cursor = get_db().cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM medical_history
                WHERE id = %s
                AND patient_id = %s
            """, (record_id, patient_id))

            return cursor.fetchone()

        finally:
            cursor.close()

    @staticmethod
    def create(patient_id, data):

        db = get_db()
        cursor = db.cursor()

        try:
            cursor.execute("""
                INSERT INTO medical_history (
                    patient_id,
                    title,
                    category,
                    description,
                    status,
                    event_date
                )
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (
                patient_id,
                data["title"],
                data["category"],
                data["description"],
                data["status"],
                data["event_date"]
            ))

            db.commit()

            return cursor.lastrowid

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()

    @staticmethod
    def update(record_id, patient_id, data):

        db = get_db()
        cursor = db.cursor()

        try:
            cursor.execute("""
                UPDATE medical_history
                SET
                    title = %s,
                    category = %s,
                    description = %s,
                    status = %s,
                    event_date = %s
                WHERE id = %s
                AND patient_id = %s
            """, (
                data["title"],
                data["category"],
                data["description"],
                data["status"],
                data["event_date"],
                record_id,
                patient_id
            ))

            db.commit()

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()

    @staticmethod
    def delete(record_id, patient_id):

        db = get_db()
        cursor = db.cursor()

        try:
            cursor.execute("""
                DELETE FROM medical_history
                WHERE id = %s
                AND patient_id = %s
            """, (record_id, patient_id))

            deleted = cursor.rowcount

            db.commit()

            return deleted > 0

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()

    @staticmethod
    def get_statistics(patient_id):

        cursor = get_db().cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT
                    COUNT(*) AS total,

                    COUNT(
                        CASE WHEN category = 'condition'
                        THEN 1 END
                    ) AS conditions,

                    COUNT(
                        CASE WHEN category = 'allergy'
                        THEN 1 END
                    ) AS allergies,

                    COUNT(
                        CASE WHEN category = 'medication'
                        THEN 1 END
                    ) AS medications

                FROM medical_history
                WHERE patient_id = %s
            """, (patient_id,))

            return cursor.fetchone()

        finally:
            cursor.close()