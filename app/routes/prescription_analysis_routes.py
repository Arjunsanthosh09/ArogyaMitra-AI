"""Consent-gated patient prescription analysis, server-rendered and private."""
from __future__ import annotations

from threading import BoundedSemaphore
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import login_required

from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError
from ..models.prescription_upload import PrescriptionNotFound
from ..models.prescription_analysis import PrescriptionAnalysisStore, AnalysisConflict
from ..services.prescription_analysis_service import AnalysisError, make_engine, MODELS
from ..services.prescription_upload_service import display_record
from .prescription_upload_routes import owner, private
from .prescription_ocr_routes import EXTENSION_KEY as OCR_KEY, form_is

prescription_analysis_bp=Blueprint("prescription_analysis",__name__,url_prefix="/patient/prescriptions")
EXTENSION_KEY="arogya_prescription_analysis"


def init_prescription_analysis(app, *, engine=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Prescription analysis already initialized.")
    if OCR_KEY not in app.extensions or "csrf" not in app.extensions:
        raise RuntimeError("Initialize Phase 23.2 prescription OCR first.")
    if not app.extensions.get("arogya_prescription_analysis_post_limits"):
        raise RuntimeError("Install the Phase 23.3 prescription upload routes first.")
    service=PrescriptionAnalysisStore(app.extensions[OCR_KEY]["store"].connection_factory)
    engine=make_engine(app) if engine is None else engine
    if engine is not None and engine.model not in MODELS:
        raise RuntimeError("Unsupported prescription analysis model.")
    app.extensions[EXTENSION_KEY]={"store":service,"engine":engine,"slot":BoundedSemaphore(1)}
    app.register_blueprint(prescription_analysis_bp)
    return service


@prescription_analysis_bp.app_context_processor
def enabled():
    return {"prescription_analysis_enabled":True}


prescription_analysis_bp.after_request(private)


def runtime():
    return current_app.extensions[EXTENSION_KEY]


def page(document_id, *, notice=None, status=200):
    rt=runtime(); uid=owner()
    document=display_record(rt["store"].get_metadata(uid,document_id))
    view=rt["store"].get_view(uid,document_id)
    model=rt["engine"].model if rt["engine"] is not None else None
    return render_template("prescription/prescription_analysis.html",doc=document,
                           view=view,model=model,notice=notice),status


@prescription_analysis_bp.errorhandler(PrescriptionNotFound)
def missing(_):
    return render_template("prescription/prescription_analysis.html",error="Document not found."),404


@prescription_analysis_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Prescription analysis storage unavailable.")
    return render_template("prescription/prescription_analysis.html",
                           error="Private analysis storage is unavailable. Check the database."),503


@prescription_analysis_bp.errorhandler(411)
@prescription_analysis_bp.errorhandler(413)
@prescription_analysis_bp.errorhandler(415)
def invalid_body(exc):
    return render_template("prescription/prescription_analysis.html",
                           error="Invalid analysis form. Reload and try again."),exc.code


@prescription_analysis_bp.get("/<document_id>/analysis/")
@login_required
@role_required("patient")
def index(document_id):
    return page(document_id)


@prescription_analysis_bp.post("/<document_id>/analysis/analyze")
@login_required
@role_required("patient")
def analyze(document_id):
    current_app.extensions["csrf"].protect()
    # Ownership check even on invalid consent or unavailable configuration.
    uid=owner(); rt=runtime(); repo=rt["store"]
    repo.get_metadata(uid,document_id)
    if (not form_is({"csrf_token","source_digest","cloud_consent","safe_sample"})
            or request.form["cloud_consent"]!="yes" or request.form["safe_sample"]!="yes"):
        return page(document_id,notice="Review the exact text and confirm both consent statements.",status=400)
    engine=rt["engine"]
    if engine is None:
        return page(document_id,notice="Cloud analysis is disabled or not configured.",status=503)
    slot=rt["slot"]
    if not slot.acquire(blocking=False):
        return page(document_id,notice="An analysis is already running. Please try again later.",status=409)
    try:
        try:
            token,pages=repo.claim(uid,document_id,request.form["source_digest"],engine.model,consent=True)
        except AnalysisConflict:
            return page(document_id,notice="OCR changed or analysis is already running. Review the current preview.",status=409)
        # The committed source snapshot is the only text sent; no transaction is held.
        try:
            result=engine.analyze(pages)
            status=repo.finish(uid,document_id,token,result=result)
        except AnalysisError as exc:
            status=repo.finish(uid,document_id,token,error=exc.code)
        except AnalysisConflict:
            return page(document_id,notice="Analysis cancelled or superseded. The result was not stored.",status=409)
    except AnalysisConflict:
        return page(document_id,notice="Analysis cancelled or superseded. The result was not stored.",status=409)
    finally:
        slot.release()
    flash("Source-linked draft ready for review." if status=="draft" else
          "Analysis did not produce a usable draft. Review the displayed status.",
          "success" if status=="draft" else "warning")
    return redirect(url_for("prescription_analysis.index",document_id=document_id),code=303)


@prescription_analysis_bp.post("/<document_id>/analysis/delete")
@login_required
@role_required("patient")
def delete(document_id):
    current_app.extensions["csrf"].protect()
    uid=owner(); repo=runtime()["store"]
    repo.get_metadata(uid,document_id)
    if not form_is({"csrf_token","analysis_token","confirm_delete"}) or request.form["confirm_delete"]!="yes":
        abort(400)
    try:
        repo.delete_analysis(uid,document_id,request.form["analysis_token"])
    except AnalysisConflict:
        return page(document_id,notice="Analysis already changed. Reload before deleting.",status=409)
    flash("Local analysis deleted. Original prescription and OCR text remain saved.","success")
    return redirect(url_for("prescription_analysis.index",document_id=document_id),code=303)
