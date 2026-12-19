"""Per-profile assessment storage. The authenticated owner is verified in every transaction."""
from __future__ import annotations
import json
import uuid
from .family_profile import FamilyProfileStore, FamilyNotFound, FamilyConflict, FamilyLimit, FamilyStorageError
from ..services.family_profile_service import owner_id, valid_profile_id, MAX_VERSION
from ..services.research_assessment_flow import TERMINAL
from ..services.research_urgency import _locked_result

MAX_CASES = 50
MAX_STATE_BYTES = 160_000
ACTIVE = {"screening", "review", "question"}
STAGES = ACTIVE | TERMINAL


def supported_age(age):
    return type(age) is int and 18 <= age <= 109


def encode_state(state):
    if (not isinstance(state, dict) or state.get("stage") not in STAGES
            or not supported_age(state.get("age")) or state.get("sex") not in ("M","F")):
        raise FamilyStorageError("Invalid assessment state.")
    if state["stage"] == "result" and not _locked_result(state):
        raise FamilyStorageError("Assessment result is missing the verified model gate.")
    if state["stage"] in {"blocked","abstained","unavailable"} and (
            not isinstance(state.get("result"),dict) or state["result"].get("prediction") is not None):
        raise FamilyStorageError("A blocked or inconclusive assessment cannot contain candidates.")
    if state["stage"] in TERMINAL and ({"text","review","emergency_answers","evidence_answers","next_question","urgency_context"} & state.keys()):
        raise FamilyStorageError("Completed assessment contains draft data.")
    try:
        raw = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",",":"))
        if len(raw.encode("utf-8")) > MAX_STATE_BYTES:
            raise ValueError()
        return raw
    except (ValueError, TypeError) as exc:
        raise FamilyStorageError("Invalid assessment state.") from exc


class FamilyAssessmentStore(FamilyProfileStore):
    @staticmethod
    def _parent(cur, owner, profile_id, *, lock=False):
        if not valid_profile_id(profile_id):
            raise FamilyNotFound("Family profile not found.")
        cur.execute("SELECT profile_id,display_name,relationship,age_years,gender FROM family_health_profiles "
                    "WHERE owner_user_id=%s AND profile_id=%s" + (" FOR UPDATE" if lock else ""),
                    (owner_id(owner),profile_id))
        parent = cur.fetchone()
        if parent is None:
            raise FamilyNotFound("Family profile not found.")
        return parent

    def list_cases(self, owner, profile_id):
        with self._cursor() as cur:
            profile = self._parent(cur,owner,profile_id)
            cur.execute("SELECT case_id,stage,version,created_at,updated_at FROM family_assessments "
                        "WHERE profile_id=%s ORDER BY updated_at DESC,case_id DESC LIMIT %s",(profile_id,MAX_CASES))
            return profile,cur.fetchall()

    def get_case(self, owner, profile_id, case_id):
        if not valid_profile_id(case_id):
            raise FamilyNotFound("Assessment not found.")
        with self._cursor() as cur:
            self._parent(cur,owner,profile_id)
            cur.execute("SELECT case_id,profile_id,stage,state_json,show_history,version,created_at,updated_at "
                        "FROM family_assessments WHERE profile_id=%s AND case_id=%s",(profile_id,case_id))
            row = cur.fetchone()
            if row is None:
                raise FamilyNotFound("Assessment not found.")
            try:
                raw=row.pop("state_json")
                if isinstance(raw,bytes):
                    raw=raw.decode("utf-8")
                if not isinstance(raw,str) or len(raw.encode("utf-8"))>MAX_STATE_BYTES:
                    raise ValueError()
                state=json.loads(raw)
                encode_state(state)
                if state["stage"]!=row["stage"] or row["show_history"] not in (0,1):
                    raise ValueError()
                row["state"]=state
                row["show_history"]=bool(row["show_history"])
                return row
            except (TypeError,ValueError,KeyError,UnicodeError) as exc:
                raise FamilyStorageError("Invalid stored assessment.") from exc

    def create_case(self, owner, profile_id, state, *, show_history=False):
        if type(show_history) is not bool or not isinstance(state,dict) or state.get("stage")!="screening":
            raise FamilyStorageError("Invalid new assessment.")
        raw=encode_state(state)
        cid=uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            parent=self._parent(cur,owner,profile_id,lock=True)
            if not supported_age(parent["age_years"]) or parent["age_years"]!=state["age"]:
                raise FamilyConflict("Profile age changed or is unsupported.")
            cur.execute("SELECT COUNT(*) AS total FROM family_assessments WHERE profile_id=%s",(profile_id,))
            if int(cur.fetchone()["total"])>=MAX_CASES:
                raise FamilyLimit("Assessment limit reached.")
            cur.execute("INSERT INTO family_assessments (case_id,profile_id,stage,state_json,show_history) "
                        "VALUES (%s,%s,%s,%s,%s)",(cid,profile_id,state["stage"],raw,int(show_history)))
        return cid

    def save_case(self, owner, profile_id, case_id, version, state):
        if not valid_profile_id(case_id):
            raise FamilyNotFound("Assessment not found.")
        version=self._version(version)
        if version==MAX_VERSION:
            raise FamilyConflict("Assessment version limit reached.")
        raw=encode_state(state)
        with self._cursor(write=True) as cur:
            self._parent(cur,owner,profile_id,lock=True)
            cur.execute("UPDATE family_assessments SET stage=%s,state_json=%s,version=version+1 "
                        "WHERE profile_id=%s AND case_id=%s AND version=%s AND stage IN ('screening','review','question')",
                        (state["stage"],raw,profile_id,case_id,version))
            if cur.rowcount!=1:
                raise FamilyConflict("Assessment changed or is unavailable.")

    def delete_case(self, owner, profile_id, case_id, version):
        if not valid_profile_id(case_id):
            raise FamilyNotFound("Assessment not found.")
        version=self._version(version)
        with self._cursor(write=True) as cur:
            self._parent(cur,owner,profile_id,lock=True)
            cur.execute("DELETE FROM family_assessments WHERE profile_id=%s AND case_id=%s AND version=%s",
                        (profile_id,case_id,version))
            if cur.rowcount!=1:
                raise FamilyConflict("Assessment changed or is unavailable.")
