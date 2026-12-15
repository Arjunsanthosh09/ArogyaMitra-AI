from app.extensions import get_db


class MedicalCard:

    @staticmethod
    def get_by_patient_id(patient_id):

        cursor = get_db().cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM medical_cards
                WHERE patient_id = %s
            """, (patient_id,))

            return cursor.fetchone()

        finally:
            cursor.close()

    @staticmethod
    def get_medical_history(patient_id):

        cursor = get_db().cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM medical_history
                WHERE patient_id = %s
                ORDER BY recorded_at DESC, id DESC
            """, (patient_id,))

            return cursor.fetchall()

        finally:
            cursor.close()

    @staticmethod
    def save_notes(patient_id, emergency_notes):

        db = get_db()
        cursor = db.cursor()

        try:
            cursor.execute("""
                INSERT INTO medical_cards (
                    patient_id,
                    emergency_notes
                )
                VALUES (%s, %s)

                ON DUPLICATE KEY UPDATE
                    emergency_notes = %s
            """, (
                patient_id,
                emergency_notes,
                emergency_notes
            ))

            db.commit()

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()