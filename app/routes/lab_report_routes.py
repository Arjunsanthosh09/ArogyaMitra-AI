"""Phase 24.1 — private lab report uploads, OCR and literal interval review."""
from __future__ import annotations

import io
import os
from threading import BoundedSemaphore

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, send_file, url_for
from flask_login import login_required

from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError
from ..models.lab_report import LabReportOCRStore, LabReportNotFound, LabReportDuplicate, LabReportQuota, LabReportConflict
from ..services.prescription_upload_service import (
    MAX_DOCUMENTS, MAX_ACCOUNT_BYTES, MAX_FILE_BYTES, MAX_UPLOAD_BODY_BYTES, TYPE_EXT,
    UploadValidationError, UploadDependencyError, validate_document, display_record, size_text,
)
from ..services.prescription_ocr_service import PrescriptionOCREngine, MODES
from ..services.prescription_ocr_worker import failed
from ..services.lab_report_analysis_service import analyze_pages
from .prescription_upload_routes import owner, private
from .prescription_ocr_routes import form_is

lab_report_bp=Blueprint("lab_reports",__name__,url_prefix="/patient/lab-reports")
EXTENSION_KEY="arogya_lab_reports"
LIMIT_KEY="arogya_lab_report_limits"
STATUS_LABELS={"running":"Processing","draft":"Draft ready","partial":"Partial extraction",
               "no_text":"No text found","failed":"Extraction failed",None:"Stored"}


def configure_lab_report_limits(app):
    """Call once before csrf.init_app(app) and before body-reading hooks."""
    if LIMIT_KEY in app.extensions:
        raise RuntimeError("Lab report limits already configured.")
    if "csrf" in app.extensions:
        raise RuntimeError("Configure lab report limits before initializing CSRF.")
    prop=getattr(app.request_class,"max_content_length",None)
    if not isinstance(prop,property) or prop.fset is None:
        raise RuntimeError("Flask 3.1+ is required for per-request upload limits.")

    @app.before_request
    def restrict_lab_report_body():
        if request.blueprint!="lab_reports" or request.method!="POST":
            return
        upload=request.endpoint=="lab_reports.upload"
        bound=MAX_UPLOAD_BODY_BYTES if upload else 8192
        if request.max_content_length is not None:
            bound=min(bound,request.max_content_length)
        request.max_content_length=bound
        parts=request.max_form_parts
        memory=request.max_form_memory_size
        request.max_form_parts=8 if parts is None else min(parts,8)
        request.max_form_memory_size=131072 if memory is None else min(memory,131072)
        if request.content_length is None:
            abort(411)
        if request.content_length>bound:
            abort(413)
        if request.mimetype!=("multipart/form-data" if upload else "application/x-www-form-urlencoded"):
            abort(415)

    app.extensions[LIMIT_KEY]=True


def init_lab_reports(app, *, engine=None, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Lab reports already initialized.")
    if not app.extensions.get(LIMIT_KEY) or "csrf" not in app.extensions:
        raise RuntimeError("Configure lab report limits and initialize CSRF first.")
    if (app.config.get("WTF_CSRF_ENABLED",True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT",True) is not True
            or "POST" not in app.config.get("WTF_CSRF_METHODS",{"POST","PUT","PATCH","DELETE"})):
        raise RuntimeError("Lab reports require active POST CSRF protection.")
    family=app.extensions.get("arogya_family_health")
    if connection_factory is None and family is None:
        raise RuntimeError("Initialize the family connection factory first.")
    factory=connection_factory if connection_factory is not None else family.connection_factory
    worker=engine if engine is not None else PrescriptionOCREngine(
        app.config.get("TESSERACT_CMD",os.getenv("TESSERACT_CMD","tesseract")),
        app.config.get("LAB_REPORT_OCR_LANGUAGE",os.getenv("LAB_REPORT_OCR_LANGUAGE","eng")))
    service=LabReportOCRStore(factory)
    # Share the existing local OCR slot if available; independent on standalone deployments.
    rx_ocr=app.extensions.get("arogya_prescription_ocr")
    slot=rx_ocr["slot"] if rx_ocr else BoundedSemaphore(1)
    app.extensions[EXTENSION_KEY]={"store":service,"engine":worker,"slot":slot}
    app.register_blueprint(lab_report_bp)
    return service


@lab_report_bp.app_context_processor
def enabled():
    return {"lab_reports_enabled":True}


lab_report_bp.after_request(private)


def runtime():
    return current_app.extensions[EXTENSION_KEY]


def store():
    return runtime()["store"]


def dashboard(*,form_error=None,status=200):
    count,used,rows=store().list_documents(owner())
    try:
        documents=[{**display_record(row),"status_label":STATUS_LABELS[row["extraction_status"]]}
                   for row in rows]
        used_label=size_text(used)
    except (ValueError,TypeError,KeyError) as exc:
        raise FamilyStorageError("Invalid lab report metadata.") from exc
    return render_template("lab/lab_reports.html",documents=documents,count=count,used=used_label,
                           used_pct=min(100,round(used*100/MAX_ACCOUNT_BYTES)),
                           max_documents=MAX_DOCUMENTS,max_account=size_text(MAX_ACCOUNT_BYTES),
                           full=count>=MAX_DOCUMENTS or used>=MAX_ACCOUNT_BYTES,form_error=form_error),status


def page(document_id,*,notice=None,status=200):
    uid=owner()
    doc=display_record(store().get_metadata(uid,document_id))
    draft=store().get_result(uid,document_id)
    analysis=analyze_pages(draft["pages"],doc["page_count"]) if draft and draft["status"]!="running" else None
    return render_template("lab/lab_report_detail.html",doc=doc,draft=draft,analysis=analysis,
                           status_label=STATUS_LABELS[draft["status"] if draft else None],notice=notice),status


def error_page(message,code):
    return render_template("lab/lab_reports.html",error=message),code


@lab_report_bp.errorhandler(LabReportNotFound)
def not_found(_):
    return error_page("Lab report not found.",404)


@lab_report_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Lab report storage unavailable.")
    return error_page("Private report storage is unavailable. Check the database and try again.",503)


@lab_report_bp.errorhandler(UploadDependencyError)
def dependency_missing(_):
    return error_page("The document validator is unavailable. Install Pillow and PyMuPDF.",503)


@lab_report_bp.errorhandler(411)
@lab_report_bp.errorhandler(413)
@lab_report_bp.errorhandler(415)
def invalid_body(exc):
    return error_page("Invalid upload or form size. Choose one JPG, PNG or PDF up to 5 MiB.",exc.code)


@lab_report_bp.get("/")
@login_required
@role_required("patient")
def index():
    return dashboard()


@lab_report_bp.post("/upload")
@login_required
@role_required("patient")
def upload():
    current_app.extensions["csrf"].protect()
    if (set(request.form)!={"csrf_token","label","consent"}
            or any(len(request.form.getlist(k))!=1 for k in request.form)
            or set(request.files)!={"document"} or len(request.files.getlist("document"))!=1
            or request.form["consent"]!="yes"):
        return dashboard(form_error="Choose one report and confirm permission to store it.",status=400)
    item=request.files["document"]
    try:
        doc=validate_document(item.filename,item.stream)
        key=store().create_document(owner(),request.form["label"],doc)
    except UploadValidationError as exc:
        return dashboard(form_error=str(exc),status=400)
    except LabReportDuplicate:
        return dashboard(form_error="This exact file is already stored in your account.",status=409)
    except LabReportQuota:
        return dashboard(form_error="Report storage limit reached. Delete an old report before uploading.",status=409)
    flash("Lab report stored. Extract its text to review the results.","success")
    return redirect(url_for("lab_reports.detail",document_id=key),code=303)


@lab_report_bp.get("/<document_id>/")
@login_required
@role_required("patient")
def detail(document_id):
    return page(document_id)


@lab_report_bp.get("/<document_id>/download")
@login_required
@role_required("patient")
def download(document_id):
    row,data=store().get_document(owner(),document_id)
    name="ArogyaMitra-Lab-Report-"+row["document_id"][:12]+"."+TYPE_EXT[row["file_kind"]]
    return send_file(io.BytesIO(data),mimetype="application/octet-stream",as_attachment=True,
                     download_name=name,conditional=False,etag=False,max_age=0)


@lab_report_bp.post("/<document_id>/extract")
@login_required
@role_required("patient")
def extract(document_id):
    current_app.extensions["csrf"].protect()
    if (not form_is({"csrf_token","mode","consent"}) or request.form["mode"] not in MODES
            or request.form["consent"]!="yes"):
        return page(document_id,notice="Choose an extraction method and confirm permission.",status=400)
    uid=owner()
    slot=runtime()["slot"]
    if not slot.acquire(blocking=False):
        return page(document_id,notice="The local extractor is busy. Try again shortly.",status=409)
    try:
        row,raw=store().get_document(uid,document_id)
        mode=request.form["mode"]
        try:
            token=store().claim(uid,document_id,row["content_sha256"],mode)
        except LabReportConflict:
            return page(document_id,notice="Extraction already running or report changed.",status=409)
        try:
            pages=runtime()["engine"].run(raw,row["file_kind"],row["page_count"],mode)
            # Validate worker output before persisting; no stale result is written.
            from ..services.prescription_ocr_service import encode_result
            encode_result(pages,row["page_count"])
        except (ValueError,TypeError,KeyError):
            pages=[failed(i,"worker_error") for i in range(1,row["page_count"]+1)]
        try:
            status=store().finish(uid,document_id,token,pages)
        except LabReportConflict:
            return page(document_id,notice="Extraction was replaced or cancelled. No draft recreated.",status=409)
    finally:
        slot.release()
    flash("Report extraction finished. Review the source and draft values.",
          "success" if status=="draft" else "warning")
    return redirect(url_for("lab_reports.detail",document_id=document_id),code=303)


@lab_report_bp.post("/<document_id>/delete-extraction")
@login_required
@role_required("patient")
def delete_extraction(document_id):
    current_app.extensions["csrf"].protect()
    if not form_is({"csrf_token","confirm_delete"}) or request.form["confirm_delete"]!="yes":
        abort(400)
    store().delete_result(owner(),document_id)
    flash("Extracted text removed; the original report remains saved.","success")
    return redirect(url_for("lab_reports.detail",document_id=document_id),code=303)


@lab_report_bp.post("/<document_id>/delete")
@login_required
@role_required("patient")
def delete(document_id):
    current_app.extensions["csrf"].protect()
    if not form_is({"csrf_token","confirm_delete"}) or request.form["confirm_delete"]!="yes":
        abort(400)
    store().delete_document(owner(),document_id)
    flash("Lab report and its extracted draft removed from this database.","success")
    return redirect(url_for("lab_reports.index"),code=303)
