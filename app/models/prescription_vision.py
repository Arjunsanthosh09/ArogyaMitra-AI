"""Private per-page visual drafts; never replace the OCR or medicine analysis."""
from datetime import timedelta
import re
import uuid

from .prescription_ocr import PrescriptionOCRStore
from .family_profile import FamilyStorageError
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.prescription_ocr_service import db_datetime, utc_now
from ..services.prescription_vision_service import (
    MODEL, CONSENT_VERSION, LEASE_SECONDS, ERRORS, validate_transcript, page_number,
)


class VisionConflict(FamilyStorageError):
    pass


def _hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


class PrescriptionVisionStore(PrescriptionOCRStore):
    @staticmethod
    def _vision_row(cur, key, page, lock=False):
        cur.execute("SELECT document_id,page_number,source_sha256,preview_digest,job_token,"
                    "model_name,consent_version,status,consented_at_utc,finished_at_utc,error_code,transcript "
                    "FROM prescription_vision_results WHERE document_id=%s AND page_number=%s"
                    + (" FOR UPDATE" if lock else ""), (key, page))
        return cur.fetchone()

    @staticmethod
    def _vision_active(row, stamp):
        return row["status"] == "running" and stamp < db_datetime(row["consented_at_utc"]) + timedelta(seconds=LEASE_SECONDS)

    def get_vision(self, owner, document_id, page, *, now=None):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor() as cur:
            doc = self._parent(cur, uid, key)
            page_number(page, doc["page_count"])
            row = self._vision_row(cur, key, page)
            if row is None:
                return None
            try:
                if (row["source_sha256"] != doc["content_sha256"] or not _hash(row["preview_digest"])
                        or row["model_name"] != MODEL or row["consent_version"] != CONSENT_VERSION
                        or not valid_profile_id(row["job_token"])):
                    raise ValueError("Invalid draft identity")
                started = db_datetime(row["consented_at_utc"])
                status = row["status"]
                finished = None
                if status == "running":
                    if any(row[k] is not None for k in ("transcript", "error_code", "finished_at_utc")):
                        raise ValueError("Invalid running job")
                else:
                    finished = db_datetime(row["finished_at_utc"])
                    if finished < started:
                        raise ValueError("Invalid timestamps")
                    if status == "draft" and row["error_code"] is None:
                        validate_transcript(row["transcript"])
                    elif status != "failed" or row["error_code"] not in ERRORS or row["transcript"] is not None:
                        raise ValueError("Invalid result")
                return {"status": status, "active": self._vision_active(row, utc_now(now)),
                        "model": row["model_name"], "transcript": row["transcript"],
                        "error": row["error_code"],
                        "finished_at": finished.isoformat(sep=" ", timespec="seconds")+" UTC" if finished else None}
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                raise FamilyStorageError("Invalid visual draft.") from exc

    def claim_vision(self, owner, document_id, page, source_hash, preview_digest, model, *, now=None):
        uid, key = owner_id(owner), self._document_id(document_id)
        if not _hash(source_hash) or not _hash(preview_digest) or model != MODEL:
            raise ValueError("Invalid vision request")
        stamp, token = utc_now(now), uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            doc = self._parent(cur, uid, key, True)
            page_number(page, doc["page_count"])
            row = self._vision_row(cur, key, page, True)
            if doc["content_sha256"] != source_hash or (row and self._vision_active(row, stamp)):
                raise VisionConflict("Document changed or job already running.")
            cur.execute("DELETE FROM prescription_vision_results WHERE document_id=%s AND page_number=%s", (key, page))
            cur.execute("INSERT INTO prescription_vision_results (document_id,page_number,source_sha256,"
                        "preview_digest,job_token,model_name,consent_version,status,consented_at_utc,"
                        "finished_at_utc,error_code,transcript) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,NULL,NULL)",
                        (key,page,source_hash,preview_digest,token,model,CONSENT_VERSION,"running",stamp))
        return token

    def finish_vision(self, owner, document_id, page, token, *, transcript=None, error=None, now=None):
        uid, key = owner_id(owner), self._document_id(document_id)
        if not valid_profile_id(token):
            raise VisionConflict("Invalid job token.")
        if error is None:
            validate_transcript(transcript)
            status = "draft"
        elif error in ERRORS and transcript is None:
            status = "failed"
        else:
            raise ValueError("Invalid result")
        stamp = utc_now(now)
        with self._cursor(write=True) as cur:
            doc = self._parent(cur, uid, key, True)
            page_number(page, doc["page_count"])
            row = self._vision_row(cur, key, page, True)
            if (not row or row["job_token"] != token or row["source_sha256"] != doc["content_sha256"]
                    or not self._vision_active(row, stamp) or stamp < db_datetime(row["consented_at_utc"])):
                raise VisionConflict("Visual draft expired or replaced.")
            cur.execute("UPDATE prescription_vision_results SET status=%s,finished_at_utc=%s,error_code=%s,"
                        "transcript=%s WHERE document_id=%s AND page_number=%s AND job_token=%s",
                        (status,stamp,error,transcript,key,page,token))
            if cur.rowcount != 1:
                raise VisionConflict("Visual draft expired or replaced.")
        return status

    def delete_vision(self, owner, document_id, page):
        uid, key = owner_id(owner), self._document_id(document_id)
        with self._cursor(write=True) as cur:
            doc = self._parent(cur, uid, key, True)
            page_number(page, doc["page_count"])
            cur.execute("DELETE FROM prescription_vision_results WHERE document_id=%s AND page_number=%s", (key,page))
