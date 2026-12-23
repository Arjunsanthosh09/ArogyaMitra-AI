"""Phase 23.2: server-rendered, private prescription text extraction and review."""
from __future__ import annotations
import os
from threading import BoundedSemaphore
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import login_required
from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError
from ..models.prescription_upload import PrescriptionNotFound
from ..models.prescription_ocr import PrescriptionOCRStore, OCRConflict
from ..services.prescription_ocr_service import PrescriptionOCREngine, MODES
from ..services.prescription_upload_service import display_record
from .prescription_upload_routes import owner, private, LIMIT_KEY, EXTENSION_KEY as UPLOAD_KEY

prescription_ocr_bp=Blueprint("prescription_ocr",__name__,url_prefix="/patient/prescriptions")
EXTENSION_KEY="arogya_prescription_ocr"


def init_prescription_ocr(app, *, engine=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Prescription OCR already initialized.")
    if UPLOAD_KEY not in app.extensions or LIMIT_KEY not in app.extensions or "csrf" not in app.extensions:
        raise RuntimeError("Initialize prescription uploads and CSRF first.")
    # The Phase 23.2 upload-route replacement extends the early request bound to OCR forms.
    if not app.extensions.get("arogya_prescription_ocr_post_limits"):
        raise RuntimeError("Install the Phase 23.2 prescription upload routes before enabling OCR.")
    service=PrescriptionOCRStore(app.extensions[UPLOAD_KEY].connection_factory)
    worker=engine or PrescriptionOCREngine(
        app.config.get("TESSERACT_CMD",os.getenv("TESSERACT_CMD","tesseract")),
        app.config.get("PRESCRIPTION_OCR_LANGUAGE",os.getenv("PRESCRIPTION_OCR_LANGUAGE","eng")))
    app.extensions[EXTENSION_KEY]={"store":service,"engine":worker,"slot":BoundedSemaphore(1)}
    app.register_blueprint(prescription_ocr_bp)
    return service


@prescription_ocr_bp.app_context_processor
def enabled():
    return {"prescription_ocr_enabled":True}


prescription_ocr_bp.after_request(private)


def runtime():
    return current_app.extensions[EXTENSION_KEY]


def store():
    return runtime()["store"]


def page(document_id, *, notice=None, status=200):
    uid=owner()
    doc=display_record(store().get_metadata(uid,document_id))
    draft=store().get_result(uid,document_id)
    return render_template("prescription/prescription_ocr.html",doc=doc,draft=draft,notice=notice),status


def form_is(fields):
    return (not request.files and set(request.form)==fields
            and all(len(request.form.getlist(k))==1 for k in fields))


@prescription_ocr_bp.errorhandler(PrescriptionNotFound)
def not_found(_):
    return render_template("prescription/prescription_ocr.html",error="Document not found."),404


@prescription_ocr_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Prescription OCR storage unavailable.")
    return render_template("prescription/prescription_ocr.html",
                           error="Text extraction storage is unavailable. Check the database and try again."),503


@prescription_ocr_bp.errorhandler(411)
@prescription_ocr_bp.errorhandler(413)
@prescription_ocr_bp.errorhandler(415)
def invalid_body(exc):
    return render_template("prescription/prescription_ocr.html",error="Invalid extraction form. Reload and try again."),exc.code


@prescription_ocr_bp.get("/<document_id>/ocr/")
@login_required
@role_required("patient")
def index(document_id):
    return page(document_id)


@prescription_ocr_bp.post("/<document_id>/ocr/extract")
@login_required
@role_required("patient")
def extract(document_id):
    current_app.extensions["csrf"].protect()
    if (not form_is({"csrf_token","mode","consent"}) or request.form["mode"] not in MODES
            or request.form["consent"]!="yes"):
        return page(document_id,notice="Choose a mode and confirm extraction.",status=400)
    uid=owner()
    # Do not hold SQL transactions while decoding documents or running OCR.
    slot=runtime()["slot"]
    if not slot.acquire(blocking=False):
        return page(document_id,notice="The local extractor is busy. Please try again shortly.",status=409)
    try:
        row,raw=store().get_document(uid,document_id)
        mode=request.form["mode"]
        try:
            token=store().claim(uid,document_id,row["content_sha256"],mode)
        except OCRConflict:
            return page(document_id,notice="Extraction already running or document changed. Reload this page.",status=409)
        try:
            pages=runtime()["engine"].run(raw,row["file_kind"],row["page_count"],mode)
            status=store().finish(uid,document_id,token,pages)
        except OCRConflict:
            return page(document_id,notice="Extraction was replaced or cancelled. No draft was recreated.",status=409)
        except (ValueError,TypeError):
            current_app.logger.warning("Prescription OCR rejected an invalid draft.")
            from ..services.prescription_ocr_worker import failed
            status=store().finish(uid,document_id,token,
                                  [failed(i,"worker_error") for i in range(1,row["page_count"]+1)])
    finally:
        slot.release()
    flash({"draft":"Draft text extracted. Review it against your original.",
           "partial":"Some pages need further review.",
           "no_text":"No readable text was extracted.",
           "failed":"Extraction could not be completed. Check the displayed page statuses."}[status],
          "success" if status=="draft" else "warning")
    return redirect(url_for("prescription_ocr.index",document_id=document_id),code=303)


@prescription_ocr_bp.post("/<document_id>/ocr/delete")
@login_required
@role_required("patient")
def delete(document_id):
    current_app.extensions["csrf"].protect()
    if not form_is({"csrf_token","confirm_delete"}) or request.form["confirm_delete"]!="yes":
        abort(400)
    store().delete_result(owner(),document_id)
    flash("Extracted text removed. The original document is still stored.","success")
    return redirect(url_for("prescription_ocr.index",document_id=document_id),code=303)
