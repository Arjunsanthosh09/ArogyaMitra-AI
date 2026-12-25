"""Patient-owned AI drafts bound to an exact OCR generation and consent."""
from __future__ import annotations

from datetime import timedelta
import hmac
import re
import uuid
from .family_profile import FamilyStorageError
from .prescription_ocr import PrescriptionOCRStore
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.prescription_ocr_service import db_datetime, decode_result, utc_now
from ..services.prescription_analysis_service import (
    CONSENT_VERSION, MODELS, ERROR_CODES, AnalysisError, canonical, parse_json,
    source_digest, source_preview, validate_analysis, summary_for, presentation_for,
)

LEASE_SECONDS = 180
DIGEST_RE = re.compile(r"[0-9a-f]{64}")


class AnalysisConflict(FamilyStorageError):
    pass


class PrescriptionAnalysisStore(PrescriptionOCRStore):
    def _source(self,cur,uid,key,lock=False):
        doc=self._parent(cur,uid,key,lock)
        ocr=self._row(cur,key,lock)
        if ocr is None or ocr["status"] not in {"draft","partial"}:
            return {"pages":[],"preview":[],"issue":"ocr_required","digest":None,"token":None}
        if (ocr["source_sha256"] != doc["content_sha256"]
                or not valid_profile_id(ocr["job_token"])):
            raise FamilyStorageError("Invalid OCR source.")
        pages=decode_result(ocr["result_json"],doc["page_count"],ocr["status"])
        preview,issue=source_preview(pages)
        return {"pages":pages,"preview":preview,"issue":issue,
                "digest":source_digest(ocr["job_token"],pages),"token":ocr["job_token"]}

    @staticmethod
    def _analysis_row(cur,key,lock=False):
        cur.execute("SELECT document_id,ocr_token,source_digest,job_token,model_name,consent_version,"
                    "status,consented_at_utc,finished_at_utc,error_code,result_json "
                    "FROM prescription_analysis_results WHERE document_id=%s"+(" FOR UPDATE" if lock else ""),(key,))
        return cur.fetchone()

    @staticmethod
    def _active_analysis(row,stamp):
        return row["status"]=="running" and stamp < db_datetime(row["consented_at_utc"])+timedelta(seconds=LEASE_SECONDS)

    @staticmethod
    def _matches(row,source):
        return (not source["issue"] and row["ocr_token"]==source["token"]
                and row["source_digest"]==source["digest"] and row["consent_version"]==CONSENT_VERSION)

    def get_view(self,owner,document_id,*,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        stamp=utc_now(now)
        # Lock in the same order as claim, finish and the OCR module.
        # Short transaction only; no cloud call in the repository.
        with self._cursor(write=True) as cur:
            source=self._source(cur,uid,key,True)
            row=self._analysis_row(cur,key,True)
            view={"preview":source["preview"],"issue":source["issue"],
                  "digest":source["digest"],"analysis":None}
            if row is None:
                return view
            if not self._matches(row,source):
                # Never display a stale result, even if an older OCR writer was used.
                # The next explicit analysis replaces it; normal OCR replacement cascades.
                return view
            if (row["model_name"] not in MODELS or not valid_profile_id(row["job_token"])
                    or row["status"] not in {"running","draft","failed"}):
                raise FamilyStorageError("Invalid stored analysis.")
            started=db_datetime(row["consented_at_utc"])
            state=row["status"]
            finished=db_datetime(row["finished_at_utc"]) if row["finished_at_utc"] is not None else None
            if (state=="running") != (finished is None) or (finished is not None and finished<started):
                raise FamilyStorageError("Invalid stored analysis timestamps.")
            if state=="draft":
                if row["error_code"] is not None:
                    raise FamilyStorageError("Invalid stored analysis.")
                result=validate_analysis(parse_json(row["result_json"]),source["pages"])
                summary=summary_for(result,source["pages"])
                display_result=presentation_for(result,source["pages"])
            else:
                if row["result_json"] is not None or (state=="running" and row["error_code"] is not None) or (
                        state=="failed" and row["error_code"] not in ERROR_CODES):
                    raise FamilyStorageError("Invalid stored analysis.")
                result=summary=display_result=None
            view["analysis"]={"token":row["job_token"],"status":state,
                              "model":row["model_name"],"active":self._active_analysis(row,stamp),
                              "finished_at":finished.isoformat(sep=" ",timespec="seconds")+" UTC" if finished else None,
                              "error":row["error_code"],"result":result,"display_result":display_result,"summary":summary}
            return view

    def claim(self,owner,document_id,digest,model,*,consent,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        if (consent is not True or model not in MODELS or not isinstance(digest,str)
                or not DIGEST_RE.fullmatch(digest)):
            raise AnalysisConflict("Valid, current consent is required.")
        stamp=utc_now(now)
        token=uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            source=self._source(cur,uid,key,True)
            if source["issue"] or not hmac.compare_digest(source["digest"],digest):
                raise AnalysisConflict("OCR source changed. Review the current preview.")
            row=self._analysis_row(cur,key,True)
            if row is not None and self._matches(row,source) and self._active_analysis(row,stamp):
                raise AnalysisConflict("Analysis already running.")
            if row is not None:
                cur.execute("DELETE FROM prescription_analysis_results WHERE document_id=%s",(key,))
            cur.execute("INSERT INTO prescription_analysis_results "
                        "(document_id,ocr_token,source_digest,job_token,model_name,consent_version,status,"
                        "consented_at_utc,finished_at_utc,error_code,result_json) "
                        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL,NULL,NULL)",
                        (key,source["token"],digest,token,model,CONSENT_VERSION,"running",stamp))
        return token,source["pages"]

    def finish(self,owner,document_id,token,*,result=None,error=None,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        if not valid_profile_id(token) or (result is None)==(error is None) or (error is not None and error not in ERROR_CODES):
            raise AnalysisConflict("Invalid completion.")
        stamp=utc_now(now)
        with self._cursor(write=True) as cur:
            source=self._source(cur,uid,key,True)
            row=self._analysis_row(cur,key,True)
            if (row is None or not self._matches(row,source) or row["job_token"]!=token
                    or not self._active_analysis(row,stamp) or stamp<db_datetime(row["consented_at_utc"])):
                raise AnalysisConflict("Analysis expired, replaced or cancelled.")
            if result is not None:
                try:
                    payload=canonical(validate_analysis(result,source["pages"]))
                    status="draft"
                except AnalysisError:
                    status,payload,error="failed",None,"invalid_response"
            else:
                status,payload="failed",None
            cur.execute("UPDATE prescription_analysis_results SET status=%s,finished_at_utc=%s,"
                        "error_code=%s,result_json=%s WHERE document_id=%s AND job_token=%s",
                        (status,stamp,error,payload,key,token))
            if cur.rowcount!=1:
                raise AnalysisConflict("Analysis replaced.")
        return status

    def delete_analysis(self,owner,document_id,token):
        uid,key=owner_id(owner),self._document_id(document_id)
        if not valid_profile_id(token):
            raise AnalysisConflict("Invalid analysis reference.")
        with self._cursor(write=True) as cur:
            self._parent(cur,uid,key,True)
            self._row(cur,key,True)
            row=self._analysis_row(cur,key,True)
            if row is None or row["job_token"]!=token:
                raise AnalysisConflict("Analysis already changed.")
            cur.execute("DELETE FROM prescription_analysis_results WHERE document_id=%s AND job_token=%s",(key,token))
