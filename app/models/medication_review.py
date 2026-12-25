"""Independent, versioned personal transcription entries (not verified prescriptions)."""
from __future__ import annotations
import uuid

from .prescription_analysis import PrescriptionAnalysisStore
from .prescription_upload import PrescriptionNotFound
from .family_profile import FamilyStorageError
from ..services.family_profile_service import owner_id, valid_profile_id
from ..services.prescription_ocr_service import utc_now, db_datetime
from ..services.medication_reference_service import FIELDS, MAX_ENTRIES, validate_entry
from ..services.medication_automation_service import draft_cards, DRAFT_ID, import_plan


class MedicationConflict(FamilyStorageError):
    pass


class MedicationLimit(FamilyStorageError):
    pass


COLUMNS = "document_id,entry_id,revision,page_number,medicine_name,strength,dosage,frequency,duration,food,instructions,created_at_utc,updated_at_utc"


class MedicationReviewStore(PrescriptionAnalysisStore):
    @staticmethod
    def _entry_id(value):
        if not valid_profile_id(value):
            raise PrescriptionNotFound("Entry not found.")
        return value

    @staticmethod
    def _project(row,count):
        try:
            if not valid_profile_id(row["entry_id"]) or not valid_profile_id(row["revision"]):
                raise ValueError("Invalid entry")
            data=validate_entry({"page":row["page_number"],"name":row["medicine_name"],
                                 **{k:row[k] for k in FIELDS if k!="name"}},count)
            created, updated=db_datetime(row["created_at_utc"]),db_datetime(row["updated_at_utc"])
            if updated<created:
                raise ValueError("Invalid timestamps")
            return {**data,"entry_id":row["entry_id"],"revision":row["revision"],
                    "created_at":created.isoformat(sep=" ",timespec="seconds")+" UTC",
                    "updated_at":updated.isoformat(sep=" ",timespec="seconds")+" UTC"}
        except (ValueError,TypeError,KeyError) as exc:
            raise FamilyStorageError("Invalid saved medication transcription.") from exc

    @staticmethod
    def _entry_row(cur,key,entry,lock=False):
        cur.execute("SELECT "+COLUMNS+" FROM prescription_medication_reviews WHERE document_id=%s AND entry_id=%s"
                    +(" FOR UPDATE" if lock else ""),(key,entry))
        row=cur.fetchone()
        if row is None:
            raise PrescriptionNotFound("Entry not found.")
        return row

    def list_entries(self,owner,document_id):
        uid,key=owner_id(owner),self._document_id(document_id)
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            cur.execute("SELECT "+COLUMNS+" FROM prescription_medication_reviews WHERE document_id=%s "
                        "ORDER BY created_at_utc,entry_id LIMIT %s",(key,MAX_ENTRIES+1))
            rows=cur.fetchall()
            if len(rows)>MAX_ENTRIES:
                raise FamilyStorageError("Medication entry limit exceeded.")
            return [self._project(row,doc["page_count"]) for row in rows]

    def get_entry(self,owner,document_id,entry_id,*,revision=None):
        uid,key,entry=owner_id(owner),self._document_id(document_id),self._entry_id(entry_id)
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            row=self._entry_row(cur,key,entry,True)
            if revision is not None and row["revision"]!=revision:
                raise MedicationConflict("Entry changed. Review it again.")
            return self._project(row,doc["page_count"])

    def get_reference_entry(self,owner,document_id,entry_id,*,revision=None):
        """Resolve a saved entry or a read-only draft occurrence, never another owner."""
        match=DRAFT_ID.fullmatch(entry_id) if isinstance(entry_id,str) else None
        if not match:
            return self.get_entry(owner,document_id,entry_id,revision=revision)
        view=self.get_view(owner,document_id)
        cards=draft_cards(view["analysis"])
        index=int(match.group(1))-1
        if index>=len(cards):
            if revision is not None:
                raise MedicationConflict("Draft changed.")
            raise PrescriptionNotFound("Draft entry not found.")
        card=cards[index]
        if revision is not None and card["revision"]!=revision:
            raise MedicationConflict("Draft changed.")
        return card

    def import_draft(self,owner,document_id,revision,*,reviewed,now=None):
        """Explicitly reviewed bulk save. Parent lock serializes with OCR/analysis
        replacement and manual saves. Repeated submissions do not add exact copies.
        """
        uid,key=owner_id(owner),self._document_id(document_id)
        if reviewed is not True or not valid_profile_id(revision):
            raise MedicationConflict("Current source comparison required.")
        stamp=utc_now(now)
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            view=self._view_locked(cur,uid,key,stamp)
            cards=draft_cards(view["analysis"])
            if not cards or cards[0]["revision"]!=revision:
                raise MedicationConflict("Draft changed.")
            cur.execute("SELECT "+COLUMNS+" FROM prescription_medication_reviews WHERE document_id=%s "
                        "ORDER BY created_at_utc,entry_id LIMIT %s",(key,MAX_ENTRIES+1))
            saved=[self._project(row,doc["page_count"]) for row in cur.fetchall()]
            pending,duplicates,invalid=import_plan(cards,saved,doc["page_count"])
            if len(saved)+len(pending)>MAX_ENTRIES:
                raise MedicationLimit("Medication entry limit reached.")
            for data in pending:
                cur.execute("INSERT INTO prescription_medication_reviews ("+COLUMNS+") "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (key,uuid.uuid4().hex,uuid.uuid4().hex,data["page"],
                             *(data[k] for k in FIELDS),stamp,stamp))
        return {"saved":len(pending),"duplicates":duplicates,"requires_correction":invalid}

    def save_entry(self,owner,document_id,data,*,reviewed,entry_id=None,revision=None,now=None):
        uid,key=owner_id(owner),self._document_id(document_id)
        if reviewed is not True:
            raise MedicationConflict("Source comparison is required.")
        if entry_id is None and revision is not None or entry_id is not None and not valid_profile_id(revision):
            raise MedicationConflict("Invalid revision.")
        entry=self._entry_id(entry_id) if entry_id is not None else uuid.uuid4().hex
        stamp,token=utc_now(now),uuid.uuid4().hex
        with self._cursor(write=True) as cur:
            doc=self._parent(cur,uid,key,True)
            try:
                values=validate_entry(data,doc["page_count"])
            except ValueError:
                raise MedicationConflict("Invalid transcription fields.") from None
            fields=tuple(values[k] for k in FIELDS)
            if entry_id is None:
                cur.execute("SELECT COUNT(*) AS total FROM prescription_medication_reviews WHERE document_id=%s",(key,))
                if int(cur.fetchone()["total"])>=MAX_ENTRIES:
                    raise MedicationLimit("Medication entry limit reached.")
                cur.execute("INSERT INTO prescription_medication_reviews ("+COLUMNS+") "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                            (key,entry,token,values["page"],*fields,stamp,stamp))
            else:
                row=self._entry_row(cur,key,entry,True)
                if row["revision"]!=revision or stamp<db_datetime(row["updated_at_utc"]):
                    raise MedicationConflict("Entry changed. Reload and review again.")
                cur.execute("UPDATE prescription_medication_reviews SET revision=%s,page_number=%s,"
                            "medicine_name=%s,strength=%s,dosage=%s,frequency=%s,duration=%s,food=%s,"
                            "instructions=%s,updated_at_utc=%s WHERE document_id=%s AND entry_id=%s AND revision=%s",
                            (token,values["page"],*fields,stamp,key,entry,revision))
                if cur.rowcount!=1:
                    raise MedicationConflict("Entry changed.")
        return entry

    def delete_entry(self,owner,document_id,entry_id,revision):
        uid,key,entry=owner_id(owner),self._document_id(document_id),self._entry_id(entry_id)
        with self._cursor(write=True) as cur:
            self._parent(cur,uid,key,True)
            row=self._entry_row(cur,key,entry,True)
            if row["revision"]!=revision:
                raise MedicationConflict("Entry changed.")
            cur.execute("DELETE FROM prescription_medication_reviews WHERE document_id=%s AND entry_id=%s AND revision=%s",
                        (key,entry,revision))
