"""Phase 23.1: authenticated prescription upload, attachment download and deletion."""
from __future__ import annotations
import io
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, send_file, url_for
from flask_login import current_user, login_required
from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError
from ..models.prescription_upload import PrescriptionUploadStore, PrescriptionNotFound, PrescriptionDuplicate, PrescriptionQuota
from ..services.family_profile_service import owner_id
from ..services.prescription_upload_service import (
    MAX_FILE_BYTES, MAX_UPLOAD_BODY_BYTES, MAX_DOCUMENTS, MAX_ACCOUNT_BYTES,
    TYPE_EXT, UploadValidationError, UploadDependencyError, validate_document, parse_label, display_record, size_text,
)

prescription_upload_bp = Blueprint("prescription_uploads", __name__, url_prefix="/patient/prescriptions")
EXTENSION_KEY="arogya_prescription_uploads"
LIMIT_KEY="arogya_prescription_limits"


def configure_prescription_upload_limits(app):
    """IMPORTANT: register this before csrf.init_app(app), and before body-reading hooks."""
    if LIMIT_KEY in app.extensions:
        raise RuntimeError("Prescription upload limits already configured.")
    if "csrf" in app.extensions:
        raise RuntimeError("Configure prescription upload limits before csrf.init_app(app).")
    prop = getattr(app.request_class, "max_content_length", None)
    if not isinstance(prop, property) or prop.fset is None:
        raise RuntimeError("Flask 3.1+ is required for per-request upload limits.")
    @app.before_request
    def restrict_prescription_body():
        if request.blueprint not in {"prescription_uploads","prescription_ocr","prescription_analysis","prescription_vision","medication_review"} or request.method != "POST":
            return
        upload=request.endpoint == "prescription_uploads.upload"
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
        if request.content_length > bound:
            abort(413)
        if request.mimetype != ("multipart/form-data" if upload else "application/x-www-form-urlencoded"):
            abort(415)
    app.extensions[LIMIT_KEY]=True
    app.extensions["arogya_prescription_ocr_post_limits"]=True
    app.extensions["arogya_prescription_analysis_post_limits"]=True
    app.extensions["arogya_prescription_vision_post_limits"]=True
    app.extensions["arogya_medication_review_post_limits"]=True


def init_prescription_uploads(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Prescription uploads already initialized.")
    if LIMIT_KEY not in app.extensions:
        raise RuntimeError("Call configure_prescription_upload_limits before CSRF initialization.")
    if "csrf" not in app.extensions or "arogya_family_health" not in app.extensions:
        raise RuntimeError("Initialize CSRF and the family connection factory first.")
    if (app.config.get("WTF_CSRF_ENABLED",True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT",True) is not True
            or "POST" not in app.config.get("WTF_CSRF_METHODS",{"POST","PUT","PATCH","DELETE"})):
        raise RuntimeError("Prescription uploads require active POST CSRF protection.")
    factory=connection_factory or app.extensions["arogya_family_health"].connection_factory
    app.extensions[EXTENSION_KEY]=PrescriptionUploadStore(factory)
    app.register_blueprint(prescription_upload_bp)
    return app.extensions[EXTENSION_KEY]


@prescription_upload_bp.app_context_processor
def enabled():
    return {"prescription_uploads_enabled": True}


@prescription_upload_bp.after_request
def private(response):
    response.headers["Cache-Control"]="no-store, private, max-age=0"
    response.headers["Pragma"]="no-cache"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    return response


def owner():
    try:
        return owner_id(current_user.get_id())
    except ValueError:
        abort(403)


def store():
    return current_app.extensions[EXTENSION_KEY]


def view(error=None, **kwargs):
    return render_template("prescription/prescription_uploads.html",error=error,
                           max_documents=MAX_DOCUMENTS,max_size=MAX_FILE_BYTES,
                           max_account=size_text(MAX_ACCOUNT_BYTES),**kwargs)


def dashboard(*, form_error=None, status=200):
    count,used,rows=store().list_documents(owner())
    try:
        documents=[display_record(row) for row in rows]
        used_label=size_text(used)
    except (ValueError,TypeError,KeyError) as exc:
        raise FamilyStorageError("Invalid prescription metadata.") from exc
    return view(documents=documents,count=count,used=used_label,
                used_pct=min(100,round(used*100/MAX_ACCOUNT_BYTES)),
                full=count>=MAX_DOCUMENTS or used>=MAX_ACCOUNT_BYTES,form_error=form_error),status


@prescription_upload_bp.errorhandler(PrescriptionNotFound)
def missing(_):
    return view(error="Prescription document not found."),404


@prescription_upload_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Prescription document storage unavailable.")
    return view(error="Private document storage is temporarily unavailable. Please try again after checking the database."),503


@prescription_upload_bp.errorhandler(UploadDependencyError)
def dependency_missing(_):
    current_app.logger.warning("A prescription file validator is unavailable.")
    return view(error="The document validator is unavailable. Install Pillow and PyMuPDF in the application environment."),503


@prescription_upload_bp.errorhandler(413)
def too_large(_):
    return view(error="The request is too large. Choose one JPG, PNG or PDF document up to 5 MiB."),413


@prescription_upload_bp.errorhandler(411)
def missing_length(_):
    return view(error="A bounded upload request is required. Use the upload form in a supported browser."),411


@prescription_upload_bp.errorhandler(415)
def wrong_content(_):
    return view(error="Unsupported request format. Use the prescription dashboard form."),415


@prescription_upload_bp.get("/")
@login_required
@role_required("patient")
def index():
    return dashboard()


@prescription_upload_bp.post("/upload")
@login_required
@role_required("patient")
def upload():
    current_app.extensions["csrf"].protect()
    if (set(request.form)!={"csrf_token","label","consent"}
            or any(len(request.form.getlist(key))!=1 for key in request.form)
            or set(request.files)!={"document"} or len(request.files.getlist("document"))!=1):
        return dashboard(form_error="Submit one file using the upload form and confirm permission.",status=400)
    if request.form["consent"]!="yes":
        return dashboard(form_error="Confirm permission to store this prescription.",status=400)
    item=request.files["document"]
    try:
        label=parse_label(request.form["label"])
        doc=validate_document(item.filename,item.stream)
        store().create_document(owner(),label,doc)
    except UploadValidationError as exc:
        return dashboard(form_error=str(exc),status=400)
    except PrescriptionDuplicate:
        return dashboard(form_error="This exact file is already stored in your account.",status=409)
    except PrescriptionQuota:
        return dashboard(form_error="Your storage limit is reached. Delete an old document and try again.",status=409)
    flash("Prescription document uploaded. OCR has not been run.", "success")
    return redirect(url_for("prescription_uploads.index"),code=303)


@prescription_upload_bp.get("/<document_id>/download")
@login_required
@role_required("patient")
def download(document_id):
    row,data=store().get_document(owner(),document_id)
    # Never use a user-supplied filename or inline PDF/image preview. Attachment only.
    name="ArogyaMitra-Prescription-"+row["document_id"][:12]+"."+TYPE_EXT[row["file_kind"]]
    return send_file(io.BytesIO(data),mimetype="application/octet-stream",as_attachment=True,
                     download_name=name,conditional=False,etag=False,max_age=0)


@prescription_upload_bp.post("/<document_id>/delete")
@login_required
@role_required("patient")
def delete(document_id):
    current_app.extensions["csrf"].protect()
    if (request.files or set(request.form)!={"csrf_token","confirm_delete"}
            or any(len(request.form.getlist(key))!=1 for key in request.form)
            or request.form["confirm_delete"]!="yes"):
        abort(400)
    store().delete_document(owner(),document_id)
    flash("Prescription document removed from this database.", "success")
    return redirect(url_for("prescription_uploads.index"),code=303)
