"""Verify Phase 18.1 artifacts and read only the inspected local sources."""
from __future__ import annotations
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

from . import inspect_medical_datasets as inspection

SOURCES={"medlineplus":{".xml",".zip"},"icmr":{".pdf"},"who":{".pdf"}}
SHA=re.compile(r"^[0-9a-f]{64}$")

class CorpusError(RuntimeError):
    pass

def require(ok, message):
    if not ok:raise CorpusError(message)

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_text(text):
    return sha_bytes(text.encode("utf-8"))

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def read_csv(path):
    with path.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))

def checked_path(root, source, value):
    require(source in SOURCES and isinstance(value,str) and "\\" not in value and ":" not in value,
            "Invalid source path")
    rel=PurePosixPath(value)
    require(not rel.is_absolute() and ".." not in rel.parts and len(rel.parts)>2
            and rel.parts[:2]==("datasets",source) and rel.suffix.lower() in SOURCES[source],
            f"Invalid source location: {value}")
    path=root.joinpath(*rel.parts)
    # Reject symlinks, including directory symlinks; never read outside the project.
    require(not any(p.is_symlink() for p in [path,*path.parents] if p!=root and root in p.parents),
            f"Symlink source not permitted: {value}")
    require(path.is_file() and path.resolve().is_relative_to(root.resolve()),f"Missing source: {value}")
    return path

def verify_sha(path, expected):
    require(isinstance(expected,str) and SHA.fullmatch(expected) is not None,
            f"Invalid recorded SHA256 for {path.name}")
    require(inspection.digest(path)==expected,f"Source changed: {path.name}. Rerun Phase 18.1.")

def source_key(row):
    return row["path"]+("::"+row["member"] if row.get("member") else "")

def load_inputs(root, *, expected=49):
    root=root.resolve(); report=root/"reports/medical_dataset_inspection"
    files=["inspection_summary.json","source_inventory.csv","medlineplus_topics.csv",
           "pdf_page_audit.csv","mapping_review_queue.json"]
    report_hashes={name:inspection.digest(report/name) for name in files}
    summary=read_json(report/files[0]); inventory=read_csv(report/files[1])
    topics=read_csv(report/files[2]); page_audit=read_csv(report/files[3]); queue=read_json(report/files[4])
    require(summary.get("phase")=="18.1" and summary.get("status")=="inspection_completed",
            "Complete Phase 18.1 first")
    cond,verified,cond_hash=inspection.load_conditions(root,expected)
    require(verified and summary.get("locked_manifest_classes_verified") is True
            and cond_hash==summary.get("condition_metadata_sha256") and summary.get("condition_count")==expected,
            "Condition metadata or locked manifest mismatch. Rerun Phase 18.1.")
    require(dict(Counter(r.get("status") for r in inventory))==summary.get("source_inventory_status_counts"),
            "Inventory and summary do not agree")
    require(not any(r.get("status")=="error" for r in inventory),"Resolve failed source files and rerun inspection")
    seen={}
    for row in inventory:
        p=checked_path(root,row["source"],row["path"]); sha=row.get("sha256")
        if row["path"] in seen:
            require(seen[row["path"]]==sha,"Conflicting source file hashes")
        else:
            verify_sha(p,sha);seen[row["path"]]=sha
    # Detect additions/removals that would otherwise silently invalidate the audit.
    actual=set()
    for source,extensions in SOURCES.items():
        for p in (root/"datasets"/source).rglob("*"):
            if p.is_file() and p.suffix.lower() in extensions:
                checked_path(root,source,p.relative_to(root).as_posix())
                actual.add(p.relative_to(root).as_posix())
    require(actual==set(seen),"Source inventory changed. Rerun Phase 18.1.")
    select=summary.get("selected_medlineplus_snapshot")
    chosen=[r for r in inventory if r["source"]=="medlineplus" and r["status"]=="inspected" and source_key(r)==select]
    require(len(chosen)==1,"Selected MedlinePlus snapshot is missing or duplicated")
    row=chosen[0]; path=checked_path(root,"medlineplus",row["path"])
    require(row.get("xml_sha256")==summary.get("selected_medlineplus_sha256"),"Snapshot hash mismatch")
    data=next((data for member,data in inspection.xml_items(path) if member==row.get("member","")),None)
    require(data is not None and sha_bytes(data)==row["xml_sha256"],"Selected XML content changed")
    verify_sha(path,row["sha256"])
    # Recheck the XML eligibility, rather than trusting editable CSV flags.
    parsed=inspection.read_medline(data)
    require(parsed["valid_snapshot"] and parsed["counts"]==summary.get("topic_language_counts")
            and parsed["generated_date"]==summary.get("selected_medlineplus_generation_date"),"XML snapshot audit mismatch")
    actual_topics={t["topic_id"]:t for t in parsed["topics"]}
    require(len(actual_topics)==len(parsed["topics"])==len(topics)==summary.get("english_topics"),"Topic list mismatch")
    require(len({t["topic_id"] for t in topics})==len(topics),"Duplicate topic audit rows")
    allowed={}
    for t in topics:
        orig=actual_topics.get(t["topic_id"])
        require(orig is not None and (t["title"]==inspection.safe_csv_cell(orig["title"]))
                and t["url"]==orig["url"]
                and t["eligible_for_mapping_review"] in ("True","False")
                and (t["eligible_for_mapping_review"]=="True")==orig["eligible_for_mapping_review"]
                and json.loads(t["reasons"])==orig["reasons"],
                "MedlinePlus topic eligibility audit mismatch")
        if orig["eligible_for_mapping_review"]:allowed[orig["topic_id"]]=orig
    require(len(allowed)==summary.get("eligible_english_topics"),"Eligible topic count mismatch")
    require(queue.get("status")=="unreviewed" and queue.get("approved_for_patient_use") is False
            and queue.get("medlineplus_snapshot")==select
            and queue.get("medlineplus_snapshot_sha256")==row["xml_sha256"],"Review queue does not match snapshot")
    q=queue.get("conditions")
    require(isinstance(q,list) and len(q)==len(cond) and {v.get("condition") for v in q}=={v["condition"] for v in cond}
            and all(v.get("approved") is False and v.get("care_content_verified") is False for v in q),
            "Mapping queue mismatch; no automatic approval allowed")
    pdfs=[r for r in inventory if r["source"] in ("icmr","who") and r["status"]=="inspected"]
    require(len(pdfs)==summary.get("pdf_files_inspected") and {p["source"] for p in pdfs}=={"icmr","who"},
            "PDF inventory is incomplete")
    audits=defaultdict(dict)
    for p in page_audit:
        key=(p["source"],p["path"]); n=int(p["page"])
        require(n>0 and n not in audits[key],"Duplicate or invalid audited page")
        audits[key][n]=p
    require(set(audits)=={(r["source"],r["path"]) for r in pdfs},"PDF audit source mismatch")
    require(dict(Counter(p["status"] for p in page_audit))==summary.get("pdf_page_status_counts"),"PDF audit counts mismatch")
    for r in pdfs:
        require(set(audits[(r["source"],r["path"])])==set(range(1,int(r["pages"])+1)),
                "PDF page audit incomplete: "+r["path"])
    # Detect reports that changed mid-read.
    for f,h in report_hashes.items():verify_sha(report/f,h)
    return dict(root=root,summary=summary,report_hashes=report_hashes,xml=data,selected=row,
                eligible_topics=allowed,all_topics=actual_topics,pdfs=pdfs,page_audits=audits,
                conditions=cond,source_hashes=seen)
