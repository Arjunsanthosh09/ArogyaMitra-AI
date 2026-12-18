"""Coordinate review repository. Reuses existing hospital directory connection.
All writes require a human review decision. User location never reaches this module.
"""
from __future__ import annotations
from datetime import date
from .hospital_directory import HospitalDirectoryStore,TABLE,PUBLIC_PREDICATE, PUBLIC_FIELDS
from ..services.hospital_directory_service import require
from ..services.hospital_coordinate_service import (
    IDENTITY_FIELDS,STATE_FIELDS,identity_hash,state_hash,state_matches,
    desired_state,validate_decision,reviewed_public_record,checked_date,
)
REVIEW_SELECT=",".join(IDENTITY_FIELDS+("geocode_query",)+STATE_FIELDS+("is_active","dedupe_status"))
PUBLIC_SELECT=PUBLIC_FIELDS+",latitude,longitude,coordinate_source_url,coordinate_checked_on,is_active,dedupe_status"

class HospitalCoordinateStore:
    def __init__(self,directory_store=None):
        self.directory=directory_store or HospitalDirectoryStore()

    def export_rows(self):
        with self.directory.cursor() as cur:
            cur.execute(f"SELECT {REVIEW_SELECT} FROM {TABLE} WHERE {PUBLIC_PREDICATE} ORDER BY district,name,facility_key")
            return cur.fetchall()

    def reviewed_payload(self,today=None):
        with self.directory.cursor() as cur:
            cur.execute(f"SELECT {PUBLIC_SELECT} FROM {TABLE} WHERE {PUBLIC_PREDICATE} ORDER BY district,name,facility_key")
            rows=cur.fetchall()
        valid=[item for row in rows if (item:=reviewed_public_record(row,today)) is not None]
        return {"facilities":valid,"directory_count":len(rows),"reviewed_count":len(valid),
                "unavailable_count":len(rows)-len(valid)}

    def review(self,decisions,*,apply=False,today=None):
        today=today or date.today()
        stats={"approved":0,"revoked":0,"unchanged":0}
        seen=set()
        for d in decisions:
            validate_decision(d,today)
            require(d.key not in seen,"Duplicate decision")
            seen.add(d.key)
        if not decisions:
            return stats
        with self.directory.cursor(write=apply) as cur:
            # Pre-check ALL decisions before any UPDATE. In apply mode lock each row
            # in stable order; a stale export or failed write aborts the entire batch.
            pending=[]
            for d in sorted(decisions,key=lambda item:item.key):
                query=f"SELECT {REVIEW_SELECT} FROM {TABLE} WHERE facility_key=%s"
                cur.execute(query+(" FOR UPDATE" if apply else ""),(d.key,))
                row=cur.fetchone()
                require(row is not None,f"Unknown facility: {d.key}")
                require(row["is_active"]==1 and row["dedupe_status"]=="unique",
                        f"Facility inactive or duplicate review pending: {d.key}")
                require(identity_hash(row)==d.identity,f"Facility details changed; re-export: {d.key}")
                if state_matches(row,d):
                    stats["unchanged"]+=1
                    continue
                require(state_hash(row)==d.state,f"Review state changed; re-export: {d.key}")
                if row["coordinate_checked_on"] is not None:
                    old=checked_date(row["coordinate_checked_on"],today,fresh=False)
                    require(d.checked_on>=old,f"Older review cannot replace newer review: {d.key}")
                pending.append(d)
                stats["approved" if d.action=="approve" else "revoked"]+=1
            if apply:
                for d in pending:
                    cur.execute(f"UPDATE {TABLE} SET latitude=%s,longitude=%s,coordinate_source_url=%s,"
                                "coordinate_checked_on=%s WHERE facility_key=%s",desired_state(d)+(d.key,))
        return stats
