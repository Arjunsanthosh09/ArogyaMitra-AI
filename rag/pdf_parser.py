"""Page-level guideline metadata and optional private text, never patient content."""
from __future__ import annotations
import pymupdf
from .document_loader import checked_path,verify_sha,require,sha_text
from .medical_text_cleaner import clean_text,quality
from .inspect_medical_datasets import SOURCE_REFERENCES,MIN_PAGE_CHARS,MAX_PDF_PAGES,MAX_PDF_BYTES

def parse_guidelines(inputs,ocr,*,retain_text=False):
    root=inputs["root"];result={"icmr":[],"who":[]};review=[]
    for row in inputs["pdfs"]:
        source=row["source"];path=checked_path(root,source,row["path"]);verify_sha(path,row["sha256"])
        require(path.stat().st_size<=MAX_PDF_BYTES,"PDF exceeds inspection size limit")
        audit=inputs["page_audits"][(source,row["path"])]
        with pymupdf.open(path) as doc:
            require(doc.is_pdf and not doc.needs_pass and doc.page_count==int(row["pages"])
                    and 1<=doc.page_count<=MAX_PDF_PAGES,"PDF differs from audited document")
            for page in doc:
                n=page.number+1;old=audit[n];raw="";native="";ocr_text=None;ocr_status="not_needed"
                issues=["manual_layout_review_required","source_license_not_evaluated"]
                try:
                    raw=page.get_text("text",sort=True)
                    native=clean_text(raw)
                    baseline=" ".join(raw.split())
                    status=("no_extractable_text" if not baseline else "sparse_or_corrupt_text"
                            if "\ufffd" in baseline or len(baseline)<MIN_PAGE_CHARS else "text_present_unverified")
                    if (status!=old["status"] or len(baseline)!=int(old.get("characters") or 0)
                            or len(baseline.split())!=int(old.get("words") or 0)):
                        issues.append("audit_text_mismatch")
                except Exception:
                    status="page_error";issues.append("native_extraction_error")
                native_issues=quality(native,minimum=MIN_PAGE_CHARS)
                issues.extend(native_issues)
                if status!="text_present_unverified" or native_issues:
                    # Never silently replace native text with OCR or merge them.
                    candidate,ocr_status=ocr.read(page)
                    if candidate is not None:
                        ocr_text=clean_text(candidate)
                        issues.extend("ocr_"+x for x in quality(ocr_text))
                        issues.append("ocr_manual_comparison_required")
                # Keep even good-looking native text outside the research education index.
                # A flowchart's reading order may reverse or omit branching logic.
                record=dict(document_id=f"{source}:{row['sha256']}:p{n}",source=source,
                    source_path=row["path"],source_file_sha256=row["sha256"],page=n,
                    title=path.stem,source_reference_url=SOURCE_REFERENCES[source],
                    source_attribution="Indian Council of Medical Research" if source=="icmr" else "World Health Organization / ICRC",
                    source_reference_kind="publisher_collection_not_verified_document_url",
                    audience="clinician_reference_only",native_status=status,
                    inspection_status=old["status"],native_text_sha256=sha_text(native) if native else None,
                    native_characters=len(native),native_words=len(native.split()),
                    ocr_status=ocr_status,ocr_text_sha256=sha_text(ocr_text) if ocr_text else None,
                    ocr_characters=len(ocr_text) if ocr_text else 0,
                    extraction_method="native_pdf_and_separate_optional_ocr",
                    extraction_status="manual_review_required",issues=sorted(set(issues)),
                    retained_text=bool(retain_text),
                    authenticity_verified=False,clinical_reviewed=False,approved_for_patient_use=False,
                    eligible_for_research_index=False)
                if retain_text:
                    # Store source wording only in a local, segregated review file.
                    record["native_text"]=native
                    record["ocr_text"]=ocr_text
                result[source].append(record)
                if status!="text_present_unverified" or native_issues or "audit_text_mismatch" in issues:
                    review.append(dict(source=source,path=row["path"],page=n,status="page_review_required",
                                       issues=sorted(set(issues)),ocr_status=ocr_status))
        verify_sha(path,row["sha256"])
    return result,review
