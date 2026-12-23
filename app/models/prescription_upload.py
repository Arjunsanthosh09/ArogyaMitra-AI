"""Private MySQL BLOB repository; no public file paths, no automatic DDL."""
from __future__ import annotations
import hashlib
import uuid

from .family_profile import FamilyProfileStore, FamilyStorageError
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.prescription_upload_service import (
    MAX_DOCUMENTS, MAX_ACCOUNT_BYTES, MAX_FILE_BYTES, TYPE_EXT, check_validated, parse_label, utc_for_db,
)


class PrescriptionNotFound(FamilyStorageError):
    pass


class PrescriptionDuplicate(FamilyStorageError):
    pass


class PrescriptionQuota(FamilyStorageError):
    pass


METADATA = "document_id,display_label,file_kind,size_bytes,page_count,uploaded_at_utc"


class PrescriptionUploadStore(FamilyProfileStore):
    """Reuse the same working connection factory and transaction cleanup as Phase 21."""

    @staticmethod
    def _document_id(value):
        if not valid_profile_id(value):
            raise PrescriptionNotFound("Document not found.")
        return value

    @staticmethod
    def _usage(cur, uid):
        cur.execute("SELECT COUNT(*) AS total, COALESCE(SUM(size_bytes),0) AS bytes_used "
                    "FROM prescription_documents WHERE owner_user_id=%s", (uid,))
        row = cur.fetchone()
        return int(row["total"]), int(row["bytes_used"])

    def create_document(self, owner, label, document, *, now=None):
        uid = owner_id(owner)
        label = parse_label(label)
        doc = check_validated(document)
        stamp = utc_for_db(now)
        key = uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            # Lock account first to serialize duplicate and quota checks.
            cur.execute("SELECT id FROM users WHERE id=%s FOR UPDATE", (uid,))
            if cur.fetchone() is None:
                raise PrescriptionNotFound("Account not found.")
            cur.execute("SELECT document_id FROM prescription_documents "
                        "WHERE owner_user_id=%s AND content_sha256=%s", (uid,doc.sha256))
            if cur.fetchone() is not None:
                raise PrescriptionDuplicate("This exact document is already stored.")
            count, size = self._usage(cur, uid)
            if count >= MAX_DOCUMENTS or size + doc.size_bytes > MAX_ACCOUNT_BYTES:
                raise PrescriptionQuota("Document storage quota reached.")
            cur.execute("INSERT INTO prescription_documents "
                        "(document_id,owner_user_id,display_label,file_kind,size_bytes,page_count,"
                        "content_sha256,uploaded_at_utc,document_bytes) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                        (key,uid,label,doc.kind,doc.size_bytes,doc.page_count,doc.sha256,stamp,doc.data))
        return key

    def list_documents(self, owner):
        uid=owner_id(owner)
        with self._cursor() as cur:
            count, used=self._usage(cur,uid)
            cur.execute("SELECT " + METADATA + " FROM prescription_documents WHERE owner_user_id=%s "
                        "ORDER BY uploaded_at_utc DESC,document_id DESC LIMIT %s", (uid,MAX_DOCUMENTS))
            rows=cur.fetchall()
        return count, used, rows

    def get_metadata(self, owner, document_id):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor() as cur:
            cur.execute("SELECT " + METADATA + " FROM prescription_documents "
                        "WHERE owner_user_id=%s AND document_id=%s", (uid,key))
            row=cur.fetchone()
        if row is None:
            raise PrescriptionNotFound("Document not found.")
        return row

    def get_document(self, owner, document_id):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor() as cur:
            cur.execute("SELECT " + METADATA + ",content_sha256,document_bytes FROM prescription_documents "
                        "WHERE owner_user_id=%s AND document_id=%s", (uid,key))
            row=cur.fetchone()
        if row is None:
            raise PrescriptionNotFound("Document not found.")
        raw=row.pop("document_bytes")
        if not isinstance(raw,(bytes,bytearray,memoryview)):
            raise FamilyStorageError("Invalid stored document.")
        data=bytes(raw)
        if (row["file_kind"] not in TYPE_EXT or not 1 <= len(data) <= MAX_FILE_BYTES
                or len(data)!=row["size_bytes"] or hashlib.sha256(data).hexdigest()!=row["content_sha256"]):
            raise FamilyStorageError("Document integrity check failed.")
        # Metadata and bytes remain separate; do not log either.
        return row,data

    def delete_document(self, owner, document_id):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor(write=True) as cur:
            cur.execute("DELETE FROM prescription_documents WHERE owner_user_id=%s AND document_id=%s", (uid,key))
            if cur.rowcount != 1:
                raise PrescriptionNotFound("Document not found.")
