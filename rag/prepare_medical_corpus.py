"""Phase 18.2: prepare an offline, unreviewed medical research corpus.

Run from project root: python rag/prepare_medical_corpus.py
Optional: --ocr --tessdata PATH
PDF text is metadata-only by default. --retain-guideline-text is intended for
local private research after the user confirms permission to retain it.
No database, models, external services or clinical recommendations.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import uuid
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
if __package__ in (None,""):sys.path.insert(0,str(ROOT))
from rag.document_loader import load_inputs, verify_sha, require
from rag.inspect_medical_datasets import digest, safe_csv_cell, SOURCE_REFERENCES
from rag.xml_parser import parse_xml
from rag.pdf_parser import parse_guidelines
from rag.ocr_service import OCRService

def json_file(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")

def jsonl(path,rows):
    with path.open("w",encoding="utf-8",newline="\n") as f:
        for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")

def csv_file(path,rows,cols):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader()
        for row in rows:w.writerow({k:safe_csv_cell(row.get(k,"")) for k in cols})

def mark_duplicates(records,field):
    """Keep every source occurrence; mark exact duplicates, never fuzzy-merge."""
    seen={};count=0
    for r in records:
        sha=r.get(field)
        key=(r["source"],sha)
        r["duplicate_of"]=seen.get(key) if sha else None
        if sha:
            if key in seen:count+=1
            else:seen[key]=r["document_id"]
    return count

def build(root, *, enable_ocr=False,tessdata=None,max_ocr_pages=80,dpi=200,retain_text=False,expected=49):
    root=root.resolve()
    inputs=load_inputs(root,expected=expected)
    print("[1/4] Inspection, source hashes and locked model condition metadata verified.")
    med,xml_review=parse_xml(inputs)
    require(bool(med),"No MedlinePlus summaries passed extraction checks")
    require(len(med)+len(xml_review)==len(inputs["all_topics"]),"XML extraction count mismatch")
    print(f"[2/4] MedlinePlus summaries parsed: {len(med)}; review/excluded: {len(xml_review)}")
    ocr=OCRService(enable_ocr,tessdata,max_ocr_pages,dpi)
    guidelines,pdf_review=parse_guidelines(inputs,ocr,retain_text=retain_text)
    pages=[r for source in ("icmr","who") for r in guidelines[source]]
    require(len(pages)==sum(int(r["pages"]) for r in inputs["pdfs"]),"PDF page extraction count mismatch")
    med_duplicates=mark_duplicates(med,"text_sha256")
    pdf_duplicates=mark_duplicates(pages,"native_text_sha256")
    # OCR remains a separate, unreviewed record; do not replace a page's native hash.
    review=xml_review+pdf_review
    print(f"[3/4] PDF pages processed: {len(pages)}; flagged for extraction review: {len(pdf_review)}")
    for p,h in inputs["source_hashes"].items():verify_sha(root/p,h)
    for p,h in inputs["report_hashes"].items():verify_sha(root/"reports/medical_dataset_inspection"/p,h)
    # Every build is immutable. Commit pointer last; failed runs never publish partial files.
    base=root/"datasets/processed/medical_knowledge"
    runs=base/"runs";runs.mkdir(parents=True,exist_ok=True)
    build_id=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"_"+uuid.uuid4().hex[:10]
    stage=Path(tempfile.mkdtemp(prefix=".stage_",dir=runs))
    final=runs/build_id
    try:
        jsonl(stage/"medlineplus_documents.jsonl",med)
        jsonl(stage/"icmr_documents.jsonl",guidelines["icmr"])
        jsonl(stage/"who_documents.jsonl",guidelines["who"])
        csv_file(stage/"extraction_review_queue.csv",review,["source","path","page","topic_id","title","url","status","issues","ocr_status"])
        summary=dict(project="ArogyaMitra AI",phase="18.2",status="corpus_prepared_for_research_review",
            build_id=build_id,created_at_utc=datetime.now(timezone.utc).isoformat(),
            condition_count=len(inputs["conditions"]),locked_manifest_classes_verified=True,
            medlineplus_snapshot=inputs["summary"]["selected_medlineplus_snapshot"],
            medlineplus_snapshot_sha256=inputs["summary"]["selected_medlineplus_sha256"],
            english_topics_inspected=len(inputs["all_topics"]),medlineplus_documents=len(med),
            medlineplus_excluded_by_inspection=sum(r["status"]=="inspection_excluded" for r in xml_review),
            medlineplus_additional_review=sum(r["status"]=="extraction_review_required" for r in xml_review),
            medlineplus_exact_duplicate_occurrences=med_duplicates,
            icmr_pdf_pages=len(guidelines["icmr"]),who_pdf_pages=len(guidelines["who"]),
            pdf_pages_processed=len(pages),pdf_native_status_counts=dict(Counter(p["native_status"] for p in pages)),
            pdf_extraction_review_pages=len(pdf_review),
            pdf_audit_mismatch_pages=sum("audit_text_mismatch" in r["issues"] for r in pages),
            pdf_exact_duplicate_occurrences=pdf_duplicates,all_pdf_pages_require_manual_layout_review=True,
            guideline_text_retained=bool(retain_text),guideline_index_eligible_pages=0,ocr=ocr.stats(),
            pdf_ocr_status_counts=dict(Counter(p["ocr_status"] for p in pages)),
            review_queue_rows=len(review),approved_condition_mappings=0,approved_patient_care_documents=0,
            clinical_accuracy_measured=False,patient_care_content_approved=False,
            source_references=SOURCE_REFERENCES,
            limitations=["Only the eligible MedlinePlus full-summary element is parsed; no linked third-party page fetched.",
                         "XML headings are preserved when explicitly present. No inferred remedy or section labels.",
                         "PDFs are clinician-oriented reference material. All page layouts, licensing and medical meaning require review.",
                         "OCR text may contain dangerous numeric, negation or unit errors. It is never merged with native text or indexed.",
                         "Exact duplicates retain all citations; no clinical equivalence is inferred. File hashes do not establish publisher authenticity.",
                         "No document is approved for real patient care, and no actual medical advice, prediction or database write is performed."])
        json_file(stage/"parsing_summary.json",summary)
        files={p.name:dict(path=f"runs/{build_id}/{p.name}",sha256=digest(p),size_bytes=p.stat().st_size)
               for p in sorted(stage.iterdir())}
        manifest=dict(project="ArogyaMitra AI",phase="18.2",build_id=build_id,status=summary["status"],
            source_hashes=inputs["source_hashes"],inspection_report_hashes=inputs["report_hashes"],
            condition_metadata_sha256=inputs["summary"]["condition_metadata_sha256"],
            files=files,records=dict(medlineplus=len(med),icmr=len(guidelines["icmr"]),who=len(guidelines["who"])),
            approved_for_patient_use=False,clinical_accuracy_measured=False,
            guideline_text_retained=bool(retain_text),research_index_scope="medlineplus_only_pending_mapping_review")
        json_file(stage/"corpus_manifest.json",manifest)
        stage.rename(final)
        # Pointer file is complete or old; readers must match build and hashes.
        pointer=base/("."+build_id+".tmp")
        json_file(pointer,manifest);os.replace(pointer,base/"corpus_manifest.json")
        report=root/"reports/medical_corpus";report.mkdir(parents=True,exist_ok=True)
        for name in ("parsing_summary.json","extraction_review_queue.csv"):
            tmp=report/("."+build_id+"_"+name)
            shutil.copyfile(final/name,tmp);os.replace(tmp,report/name)
    finally:
        if stage.exists():shutil.rmtree(stage)
    print(f"[4/4] Corpus committed: {final}")
    return summary,manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--ocr",action="store_true",help="Try OCR on flagged pages only; never approve OCR")
    p.add_argument("--tessdata",type=Path,help="Folder containing eng.traineddata")
    p.add_argument("--max-ocr-pages",type=int,default=80)
    p.add_argument("--dpi",type=int,default=200)
    p.add_argument("--retain-guideline-text",action="store_true",
        help="Retain private review text only if you have checked reuse/storage permissions; not for patient indexing")
    a=p.parse_args()
    try:
        summary,manifest=build(a.root,enable_ocr=a.ocr,tessdata=a.tessdata,
            max_ocr_pages=a.max_ocr_pages,dpi=a.dpi,retain_text=a.retain_guideline_text)
    except Exception as e:
        print(f"[ERROR] Corpus preparation failed: {type(e).__name__}: {e}",file=sys.stderr)
        print("Do not use a previous build as current evidence. Resolve errors and rerun Phase 18.1 if source data changed.",file=sys.stderr)
        return 2
    print(json.dumps(summary,indent=2,ensure_ascii=True))
    print("Current manifest:",a.root.resolve()/"datasets/processed/medical_knowledge/corpus_manifest.json")
    return 0

if __name__=="__main__":sys.exit(main())
