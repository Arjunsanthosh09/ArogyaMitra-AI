"""Owner-scoped OCR draft repository with row locks, leases and cascading deletion."""
from __future__ import annotations
from datetime import timedelta
import uuid
from .prescription_upload import PrescriptionUploadStore, PrescriptionNotFound
from .family_profile import FamilyStorageError
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.prescription_ocr_service import (utc_now,db_datetime,encode_result,decode_result,
                                               MODES,LEASE_SECONDS)


class OCRConflict(FamilyStorageError):
    pass


class PrescriptionOCRStore(PrescriptionUploadStore):
    @staticmethod
    def _parent(cur, uid, key, lock=False):
        cur.execute("SELECT document_id,content_sha256,page_count FROM prescription_documents "
                    "WHERE owner_user_id=%s AND document_id=%s"+(" FOR UPDATE" if lock else ""), (uid,key))
        row=cur.fetchone()
        if row is None:
            raise PrescriptionNotFound("Document not found.")
        return row

    @staticmethod
    def _row(cur,key,lock=False):
        cur.execute("SELECT document_id,source_sha256,job_token,mode,status,started_at_utc,"
                    "finished_at_utc,result_json FROM prescription_ocr_results WHERE document_id=%s"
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
                        "FROM prescription_documents d LEFT JOIN prescription_ocr_results r "
                        "ON r.document_id=d.document_id WHERE d.owner_user_id=%s AND d.document_id=%s",(uid,key))
            row=cur.fetchone()
            if row is None:
                raise PrescriptionNotFound("Document not found.")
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
                raise OCRConflict("Document changed.")
            row=self._row(cur,key,True)
            if row is not None and self._active(row,stamp):
                raise OCRConflict("Extraction already running.")
            if row is None:
                cur.execute("INSERT INTO prescription_ocr_results "
                            "(document_id,source_sha256,job_token,mode,status,started_at_utc,finished_at_utc,result_json) "
                            "VALUES (%s,%s,%s,%s,%s,%s,NULL,NULL)",(key,source_hash,token,mode,"running",stamp))
            else:
                cur.execute("UPDATE prescription_ocr_results SET source_sha256=%s,job_token=%s,mode=%s,"
                            "status=%s,started_at_utc=%s,finished_at_utc=NULL,result_json=NULL WHERE document_id=%s",
                            (source_hash,token,mode,"running",stamp,key))
        return token

    def finish(self,owner,document_id,token,pages,*,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        if not valid_profile_id(token):
            raise OCRConflict("Invalid extraction token.")
        stamp=utc_now(now)
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            row=self._row(cur,key,True)
            if (row is None or row["job_token"]!=token or row["status"]!="running"
                    or row["source_sha256"]!=doc["content_sha256"]
                    or not self._active(row,stamp) or stamp<db_datetime(row["started_at_utc"])):
                raise OCRConflict("Extraction expired or replaced.")
            status,payload=encode_result(pages,doc["page_count"])
            cur.execute("UPDATE prescription_ocr_results SET status=%s,finished_at_utc=%s,result_json=%s "
                        "WHERE document_id=%s AND job_token=%s",(status,stamp,payload,key,token))
            if cur.rowcount!=1:
                raise OCRConflict("Extraction expired or replaced.")
        return status

    def delete_result(self,owner,document_id):
        uid,key=owner_id(owner),self._document_id(document_id)
        with self._cursor(write=True) as cur:
            self._parent(cur,uid,key,True)
            # A worker that is still running cannot recreate this deleted draft.
            cur.execute("DELETE FROM prescription_ocr_results WHERE document_id=%s",(key,))
