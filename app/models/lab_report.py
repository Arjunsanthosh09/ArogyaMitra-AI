"""Private lab report repository: original BLOB and local OCR generation."""
from __future__ import annotations
import hashlib
import uuid
from datetime import timedelta

from .family_profile import FamilyProfileStore, FamilyStorageError
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.prescription_upload_service import (
    MAX_DOCUMENTS, MAX_ACCOUNT_BYTES, MAX_FILE_BYTES, TYPE_EXT, check_validated, parse_label, utc_for_db,
)

from ..services.prescription_ocr_service import (utc_now, db_datetime, encode_result, decode_result, MODES, LEASE_SECONDS)


class LabReportNotFound(FamilyStorageError):
    pass


class LabReportDuplicate(FamilyStorageError):
    pass


class LabReportQuota(FamilyStorageError):
    pass


METADATA = "document_id,display_label,file_kind,size_bytes,page_count,uploaded_at_utc"


class LabReportStore(FamilyProfileStore):
    """Reuse the same working connection factory and transaction cleanup as Phase 21."""

    @staticmethod
    def _document_id(value):
        if not valid_profile_id(value):
            raise LabReportNotFound("Document not found.")
        return value

    @staticmethod
    def _usage(cur, uid):
        cur.execute("SELECT COUNT(*) AS total, COALESCE(SUM(size_bytes),0) AS bytes_used "
                    "FROM lab_report_documents WHERE owner_user_id=%s", (uid,))
        row = cur.fetchone()
        return int(row["total"]), int(row["bytes_used"])

    def create_document(self, owner, label, document, *, now=None):
        uid = owner_id(owner)
        parsed = parse_label(label)
        label = parsed if label.strip() else "Lab report"
        doc = check_validated(document)
        stamp = utc_for_db(now)
        key = uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            # Lock account first to serialize duplicate and quota checks.
            cur.execute("SELECT id FROM users WHERE id=%s FOR UPDATE", (uid,))
            if cur.fetchone() is None:
                raise LabReportNotFound("Account not found.")
            cur.execute("SELECT document_id FROM lab_report_documents "
                        "WHERE owner_user_id=%s AND content_sha256=%s", (uid,doc.sha256))
            if cur.fetchone() is not None:
                raise LabReportDuplicate("This exact document is already stored.")
            count, size = self._usage(cur, uid)
            if count >= MAX_DOCUMENTS or size + doc.size_bytes > MAX_ACCOUNT_BYTES:
                raise LabReportQuota("Document storage quota reached.")
            cur.execute("INSERT INTO lab_report_documents "
                        "(document_id,owner_user_id,display_label,file_kind,size_bytes,page_count,"
                        "content_sha256,uploaded_at_utc,document_bytes) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                        (key,uid,label,doc.kind,doc.size_bytes,doc.page_count,doc.sha256,stamp,doc.data))
        return key

    def list_documents(self, owner):
        uid=owner_id(owner)
        with self._cursor() as cur:
            count, used=self._usage(cur,uid)
            cur.execute("SELECT " + ",".join("d."+field for field in METADATA.split(",")) + ",r.status AS extraction_status "
                        "FROM lab_report_documents d LEFT JOIN lab_report_ocr_results r ON r.document_id=d.document_id "
                        "WHERE d.owner_user_id=%s ORDER BY d.uploaded_at_utc DESC,d.document_id DESC LIMIT %s", (uid,MAX_DOCUMENTS))
            rows=cur.fetchall()
        return count, used, rows

    def get_metadata(self, owner, document_id):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor() as cur:
            cur.execute("SELECT " + METADATA + " FROM lab_report_documents "
                        "WHERE owner_user_id=%s AND document_id=%s", (uid,key))
            row=cur.fetchone()
        if row is None:
            raise LabReportNotFound("Document not found.")
        return row

    def get_document(self, owner, document_id):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor() as cur:
            cur.execute("SELECT " + METADATA + ",content_sha256,document_bytes FROM lab_report_documents "
                        "WHERE owner_user_id=%s AND document_id=%s", (uid,key))
            row=cur.fetchone()
        if row is None:
            raise LabReportNotFound("Document not found.")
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
            cur.execute("DELETE FROM lab_report_documents WHERE owner_user_id=%s AND document_id=%s", (uid,key))
            if cur.rowcount != 1:
                raise LabReportNotFound("Document not found.")


class LabReportConflict(FamilyStorageError):
    pass


class LabReportOCRStore(LabReportStore):
    @staticmethod
    def _parent(cur, uid, key, lock=False):
        cur.execute("SELECT document_id,content_sha256,page_count FROM lab_report_documents "
                    "WHERE owner_user_id=%s AND document_id=%s"+(" FOR UPDATE" if lock else ""), (uid,key))
        row=cur.fetchone()
        if row is None:
            raise LabReportNotFound("Document not found.")
        return row

    @staticmethod
    def _row(cur,key,lock=False):
        cur.execute("SELECT document_id,source_sha256,job_token,mode,status,started_at_utc,"
                    "finished_at_utc,result_json FROM lab_report_ocr_results WHERE document_id=%s"
                    +(" FOR UPDATE" if lock else ""), (key,))
        return cur.fetchone()

    @staticmethod
    def _active(row,stamp):
        return row["status"]=="running" and stamp < db_datetime(row["started_at_utc"])+timedelta(seconds=LEASE_SECONDS)

    def get_result(self,owner,document_id,*,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        # One consistent ownership-checked join, including when no draft exists.
        with self._cursor() as cur:
            cur.execute("SELECT d.content_sha256,d.page_count,r.document_id AS result_id,r.source_sha256,"
                        "r.mode,r.status,r.started_at_utc,r.finished_at_utc,r.result_json "
                        "FROM lab_report_documents d LEFT JOIN lab_report_ocr_results r "
                        "ON r.document_id=d.document_id WHERE d.owner_user_id=%s AND d.document_id=%s",(uid,key))
            row=cur.fetchone()
            if row is None:
                raise LabReportNotFound("Document not found.")
            if row["result_id"] is None:
                return None
            if row["source_sha256"]!=row["content_sha256"] or row["mode"] not in MODES:
                raise FamilyStorageError("Invalid OCR draft identity.")
            try:
                started=db_datetime(row["started_at_utc"])
                running=row["status"]=="running"
                if running:
                    if row["result_json"] is not None or row["finished_at_utc"] is not None:
                        raise ValueError("Invalid running draft")
                    pages,finished=[],None
                else:
                    finished=db_datetime(row["finished_at_utc"])
                    if finished < started:
                        raise ValueError("Invalid draft timestamps")
                    pages=decode_result(row["result_json"],row["page_count"],row["status"])
                return {"mode":row["mode"],"status":row["status"],"pages":pages,
                        "active":self._active(row,utc_now(now)),
                        "started_at":started.isoformat(sep=" ",timespec="seconds")+" UTC",
                        "finished_at":finished.isoformat(sep=" ",timespec="seconds")+" UTC" if finished else None}
            except (ValueError,TypeError,KeyError,OverflowError) as exc:
                raise FamilyStorageError("Invalid OCR draft.") from exc

    def claim(self,owner,document_id,source_hash,mode,*,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        if mode not in MODES:
            raise ValueError("Invalid extraction mode")
        stamp=utc_now(now)
        token=uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            if doc["content_sha256"]!=source_hash:
                raise LabReportConflict("Document changed.")
            row=self._row(cur,key,True)
            if row is not None and self._active(row,stamp):
                raise LabReportConflict("Extraction already running.")
            if row is not None:
                # Replace old OCR generation atomically; structured rows are derived on read.
                cur.execute("DELETE FROM lab_report_ocr_results WHERE document_id=%s",(key,))
            cur.execute("INSERT INTO lab_report_ocr_results "
                        "(document_id,source_sha256,job_token,mode,status,started_at_utc,finished_at_utc,result_json) "
                        "VALUES (%s,%s,%s,%s,%s,%s,NULL,NULL)",(key,source_hash,token,mode,"running",stamp))
        return token

    def finish(self,owner,document_id,token,pages,*,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        if not valid_profile_id(token):
            raise LabReportConflict("Invalid extraction token.")
        stamp=utc_now(now)
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            row=self._row(cur,key,True)
            if (row is None or row["job_token"]!=token or row["status"]!="running"
                    or row["source_sha256"]!=doc["content_sha256"]
                    or not self._active(row,stamp) or stamp<db_datetime(row["started_at_utc"])):
                raise LabReportConflict("Extraction expired or replaced.")
            status,payload=encode_result(pages,doc["page_count"])
            cur.execute("UPDATE lab_report_ocr_results SET status=%s,finished_at_utc=%s,result_json=%s "
                        "WHERE document_id=%s AND job_token=%s",(status,stamp,payload,key,token))
            if cur.rowcount!=1:
                raise LabReportConflict("Extraction expired or replaced.")
        return status

    def delete_result(self,owner,document_id):
        uid,key=owner_id(owner),self._document_id(document_id)
        with self._cursor(write=True) as cur:
            self._parent(cur,uid,key,True)
            # A worker that is still running cannot recreate this deleted draft.
            cur.execute("DELETE FROM lab_report_ocr_results WHERE document_id=%s",(key,))
