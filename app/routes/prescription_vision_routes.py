"""Server-rendered visual review with explicit consent and owner-scoped drafts."""
from __future__ import annotations
import hmac
import io
from threading import BoundedSemaphore

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, send_file, url_for
from flask_login import login_required
from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError
from ..models.prescription_upload import PrescriptionNotFound
from ..models.prescription_vision import PrescriptionVisionStore, VisionConflict
from ..services.prescription_upload_service import display_record, UploadDependencyError
from ..services.prescription_vision_service import (
    MODEL, VisionError, render_preview, page_number, digest, compare, review_suggested, make_engine,
)
from .prescription_upload_routes import owner, private, EXTENSION_KEY as UPLOAD_KEY
from .prescription_ocr_routes import form_is

prescription_vision_bp = Blueprint("prescription_vision", __name__, url_prefix="/patient/prescriptions")
EXTENSION_KEY = "arogya_prescription_vision"


def init_prescription_vision(app, *, engine=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Prescription vision already initialized.")
    if not all(k in app.extensions for k in ("csrf", UPLOAD_KEY, "arogya_prescription_ocr",
                                               "arogya_prescription_vision_post_limits")):
        raise RuntimeError("Install updated upload routes and initialize OCR before vision.")
    if (app.config.get("WTF_CSRF_ENABLED", True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT", True) is not True
            or "POST" not in app.config.get("WTF_CSRF_METHODS", {"POST","PUT","PATCH","DELETE"})):
        raise RuntimeError("Vision requires POST CSRF protection.")
    worker = engine if engine is not None else make_engine(app)
    if worker is not None and worker.model != MODEL:
        raise RuntimeError("Unsupported vision model.")
    store = PrescriptionVisionStore(app.extensions[UPLOAD_KEY].connection_factory)
    app.extensions[EXTENSION_KEY] = {"store": store, "engine": worker, "slot": BoundedSemaphore(1)}
    app.register_blueprint(prescription_vision_bp)
    return store


@prescription_vision_bp.app_context_processor
def enabled():
    return {"prescription_vision_enabled": True}


prescription_vision_bp.after_request(private)


def runtime():
    return current_app.extensions[EXTENSION_KEY]


def store():
    return runtime()["store"]


def metadata(document_id, page):
    row = store().get_metadata(owner(), document_id)
    try:
        page_number(page, row["page_count"])
    except ValueError:
        abort(404)
    return row


def prepare(document_id, page):
    row, raw = store().get_document(owner(), document_id)
    try:
        page_number(page, row["page_count"])
    except ValueError:
        abort(404)
    try:
        image = render_preview(row, raw, page)
    except Exception:
        # Decoder failures must not expose sensitive source data or provider payloads.
        raise ValueError("Unable to render page preview.") from None
    token = digest(image, row["content_sha256"], page)
    return row, image, token


def view(document_id, page, *, notice=None, status=200):
    uid = owner()
    row = metadata(document_id, page)
    result = store().get_vision(uid, document_id, page)
    ocr = store().get_result(uid, document_id)
    local = None
    if ocr and ocr["pages"]:
        local = ocr["pages"][page-1]
    local_text = local["text"] if local and local["status"] == "text" else None
    diff = compare(local_text, result["transcript"]) if result and result["status"] == "draft" else None
    token = None
    preview_error = False
    try:
        _, _, token = prepare(document_id, page)
    except (ValueError, OSError, ImportError, UploadDependencyError):
        preview_error = True
    return render_template("prescription/prescription_vision.html", doc=display_record(row),
                           page=page, result=result, local=local, local_text=local_text, diff=diff,
                           token=token, preview_error=preview_error, suggested=review_suggested(local),
                           ready=runtime()["engine"] is not None, model=MODEL, notice=notice), status


@prescription_vision_bp.errorhandler(PrescriptionNotFound)
def missing(_):
    return render_template("prescription/prescription_vision.html",error="Document not found."), 404


@prescription_vision_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Visual transcription storage unavailable.")
    return render_template("prescription/prescription_vision.html",
                           error="Private visual draft storage is unavailable. Check the database."), 503


@prescription_vision_bp.errorhandler(411)
@prescription_vision_bp.errorhandler(413)
@prescription_vision_bp.errorhandler(415)
def invalid_body(exc):
    return render_template("prescription/prescription_vision.html",error="Invalid form. Reload and try again."), exc.code


@prescription_vision_bp.get("/<document_id>/vision/<int:page>/")
@login_required
@role_required("patient")
def index(document_id, page):
    return view(document_id, page)


@prescription_vision_bp.get("/<document_id>/vision/<int:page>/preview")
@login_required
@role_required("patient")
def preview(document_id, page):
    try:
        _, image, token = prepare(document_id, page)
    except (ValueError, OSError, ImportError, UploadDependencyError):
        abort(422)
    supplied = request.args.get("digest", "")
    if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("ascii")):
        abort(409)
    return send_file(io.BytesIO(image), mimetype="image/jpeg", conditional=False, etag=False, max_age=0)


@prescription_vision_bp.post("/<document_id>/vision/<int:page>/transcribe")
@login_required
@role_required("patient")
def transcribe(document_id, page):
    current_app.extensions["csrf"].protect()
    metadata(document_id, page)
    if (not form_is({"csrf_token","preview_digest","permission","external_consent"})
            or request.form["permission"] != "yes" or request.form["external_consent"] != "yes"):
        return view(document_id, page, notice="Confirm both image-sharing permissions.", status=400)
    engine = runtime()["engine"]
    if engine is None:
        return view(document_id, page, notice="Visual transcription is not configured.", status=503)
    slot = runtime()["slot"]
    if not slot.acquire(blocking=False):
        return view(document_id, page, notice="Visual transcription is busy. Try again shortly.", status=409)
    try:
        try:
            row, image, expected = prepare(document_id, page)
        except (ValueError, OSError, ImportError, UploadDependencyError):
            return view(document_id, page, notice="Unable to prepare this page.", status=422)
        if not hmac.compare_digest(request.form["preview_digest"].encode("utf-8"), expected.encode("ascii")):
            return view(document_id, page, notice="Page preview changed. Review the new image first.", status=409)
        uid = owner()
        try:
            token = store().claim_vision(uid, document_id, page, row["content_sha256"], expected, engine.model)
        except VisionConflict:
            return view(document_id, page, notice="A request is already running or the page changed.", status=409)
        try:
            transcript = engine.run(image)
            from ..services.prescription_vision_service import validate_transcript
            validate_transcript(transcript)
            error = None
        except VisionError as exc:
            transcript, error = None, exc.code
        except Exception:
            transcript, error = None, "provider_unavailable"
        try:
            store().finish_vision(uid, document_id, page, token, transcript=transcript, error=error)
        except VisionConflict:
            return view(document_id, page, notice="Request expired or the draft was removed.", status=409)
        flash("Visual transcription saved for review." if error is None else "Visual transcription could not be completed.",
              "success" if error is None else "error")
        return redirect(url_for("prescription_vision.index",document_id=document_id,page=page), code=303)
    finally:
        slot.release()


@prescription_vision_bp.post("/<document_id>/vision/<int:page>/delete")
@login_required
@role_required("patient")
def delete(document_id, page):
    current_app.extensions["csrf"].protect()
    metadata(document_id, page)
    if not form_is({"csrf_token","confirm_delete"}) or request.form["confirm_delete"] != "yes":
        return view(document_id, page, notice="Confirm deletion.", status=400)
    store().delete_vision(owner(), document_id, page)
    flash("Visual draft deleted.", "success")
    return redirect(url_for("prescription_vision.index",document_id=document_id,page=page),code=303)
