from app.extensions import get_db


class EmergencyContact:

    @staticmethod
    def get_all(patient_id, search=""):

        cursor = get_db().cursor(dictionary=True)

        try:
            query = """
                SELECT *
                FROM emergency_contacts
                WHERE patient_id = %s
            """

            params = [patient_id]

            if search:
                query += """
                    AND (
                        full_name LIKE %s
                        OR relationship LIKE %s
                        OR phone LIKE %s
                    )
                """

                params.extend([f"%{search}%"] * 3)

            query += """
                ORDER BY is_primary DESC, full_name ASC
            """

            cursor.execute(query, tuple(params))

            return cursor.fetchall()

        finally:
            cursor.close()

    @staticmethod
    def get_by_id(contact_id, patient_id):

        cursor = get_db().cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM emergency_contacts
                WHERE id = %s AND patient_id = %s
            """, (contact_id, patient_id))

            return cursor.fetchone()

        finally:
            cursor.close()

    @staticmethod
    def get_primary(patient_id):

        cursor = get_db().cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT *
                FROM emergency_contacts
                WHERE patient_id = %s
                AND is_primary = 1
            """, (patient_id,))

            return cursor.fetchone()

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
                        CASE WHEN is_primary = 1
                        THEN 1 END
                    ) AS primary_count
                FROM emergency_contacts
                WHERE patient_id = %s
            """, (patient_id,))

            return cursor.fetchone()

        finally:
            cursor.close()

    @staticmethod
    def _lock_patient(cursor, patient_id):

        cursor.execute("""
            SELECT id
            FROM patients
            WHERE id = %s
            FOR UPDATE
        """, (patient_id,))

        if cursor.fetchone() is None:
            raise ValueError("Patient not found.")

    @staticmethod
    def create(patient_id, data):

        db = get_db()
        cursor = db.cursor()

        try:
            EmergencyContact._lock_patient(
                cursor, patient_id
            )

            cursor.execute("""
                SELECT id
                FROM emergency_contacts
                WHERE patient_id = %s
                LIMIT 1
                FOR UPDATE
            """, (patient_id,))

            first_contact = cursor.fetchone() is None

            is_primary = (
                first_contact or data["is_primary"]
            )

            if is_primary:

                cursor.execute("""
                    UPDATE emergency_contacts
                    SET is_primary = 0
                    WHERE patient_id = %s
                """, (patient_id,))

            cursor.execute("""
                INSERT INTO emergency_contacts (
                    patient_id,
                    full_name,
                    relationship,
                    phone,
                    alternate_phone,
                    email,
                    address,
                    is_primary,
                    consent_given
                )
                VALUES (
                    %s, %s, %s, %s, %s,
                    %s, %s, %s, %s
                )
            """, (
                patient_id,
                data["full_name"],
                data["relationship"],
                data["phone"],
                data["alternate_phone"],
                data["email"],
                data["address"],
                int(is_primary),
                data["consent_given"]
            ))

            contact_id = cursor.lastrowid

            db.commit()

            return contact_id

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()

    @staticmethod
    def update(contact_id, patient_id, data):

        db = get_db()
        cursor = db.cursor()

        try:
            EmergencyContact._lock_patient(
                cursor, patient_id
            )

            cursor.execute("""
                SELECT is_primary
                FROM emergency_contacts
                WHERE id = %s AND patient_id = %s
                FOR UPDATE
            """, (contact_id, patient_id))

            existing = cursor.fetchone()

            if existing is None:
                db.rollback()
                return False

            is_primary = (
                bool(existing[0])
                or data["is_primary"]
            )

            if is_primary:

                cursor.execute("""
                    UPDATE emergency_contacts
                    SET is_primary = 0
                    WHERE patient_id = %s
                """, (patient_id,))

            cursor.execute("""
                UPDATE emergency_contacts
                SET
                    full_name = %s,
                    relationship = %s,
                    phone = %s,
                    alternate_phone = %s,
                    email = %s,
                    address = %s,
                    is_primary = %s,
                    consent_given = %s
                WHERE id = %s
                AND patient_id = %s
            """, (
                data["full_name"],
                data["relationship"],
                data["phone"],
                data["alternate_phone"],
                data["email"],
                data["address"],
                int(is_primary),
                data["consent_given"],
                contact_id,
                patient_id
            ))

            db.commit()

            return True

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()

    @staticmethod
    def set_primary(contact_id, patient_id):

        db = get_db()
        cursor = db.cursor()

        try:
            EmergencyContact._lock_patient(
                cursor, patient_id
            )

            cursor.execute("""
                SELECT id
                FROM emergency_contacts
                WHERE id = %s AND patient_id = %s
                FOR UPDATE
            """, (contact_id, patient_id))

            if cursor.fetchone() is None:
                db.rollback()
                return False

            cursor.execute("""
                UPDATE emergency_contacts
                SET is_primary = 0
                WHERE patient_id = %s
            """, (patient_id,))

            cursor.execute("""
                UPDATE emergency_contacts
                SET is_primary = 1
                WHERE id = %s AND patient_id = %s
            """, (contact_id, patient_id))

            db.commit()

            return True

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()

    @staticmethod
    def delete(contact_id, patient_id):

        db = get_db()
        cursor = db.cursor()

        try:
            EmergencyContact._lock_patient(
                cursor, patient_id
            )

            cursor.execute("""
                SELECT is_primary
                FROM emergency_contacts
                WHERE id = %s AND patient_id = %s
                FOR UPDATE
            """, (contact_id, patient_id))

            contact = cursor.fetchone()

            if contact is None:
                db.rollback()
                return False

            was_primary = bool(contact[0])

            cursor.execute("""
                DELETE FROM emergency_contacts
                WHERE id = %s AND patient_id = %s
            """, (contact_id, patient_id))

            if was_primary:

                cursor.execute("""
                    UPDATE emergency_contacts
                    SET is_primary = 1
                    WHERE patient_id = %s
                    ORDER BY id ASC
                    LIMIT 1
                """, (patient_id,))

            db.commit()

            return True

        except Exception:
            db.rollback()
            raise

        finally:
            cursor.close()