"""Authenticated prescription transcription review and consented reference navigation."""
from __future__ import annotations
import os
from threading import BoundedSemaphore

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import login_required
from itsdangerous import URLSafeTimedSerializer, BadData
from ..utils.decorators import role_required
from ..models.family_profile import FamilyStorageError
from ..models.prescription_upload import PrescriptionNotFound
from ..models.medication_review import MedicationReviewStore, MedicationConflict, MedicationLimit
from ..services.medication_reference_service import (
    FIELDS, MAX_ENTRIES, ReferenceError, PublicReferenceClient, query_name, validate_entry,
)
from ..services.prescription_upload_service import display_record
from ..services.medication_automation_service import draft_cards, reference_name, automatic_reference
from .prescription_upload_routes import owner, private
from .prescription_ocr_routes import form_is
from .prescription_analysis_routes import EXTENSION_KEY as ANALYSIS_KEY

medication_review_bp=Blueprint("medication_review",__name__,url_prefix="/patient/prescriptions")
EXTENSION_KEY="arogya_medication_review"
FORM_FIELDS=set(FIELDS)|{"page","csrf_token","reviewed"}
MESSAGES={
    "unavailable":"Reference service unavailable. Your saved transcription is unchanged.",
    "timeout":"Reference request timed out. Try again later.",
    "rate_limited":"Reference provider rate limit reached. Try again later.",
    "invalid_response":"Reference response could not be validated. No information was substituted.",
    "response_limit":"Reference response exceeded the size or time limit.",
    "too_many":"Too many exact concepts. Try an exact name including the formulation.",
    "label_changed":"The selected label changed or is no longer available. Select it again.",
}


def init_medication_review(app, *, reference_client=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Medication review already initialized.")
    if ANALYSIS_KEY not in app.extensions or "csrf" not in app.extensions or not app.extensions.get("arogya_medication_review_post_limits"):
        raise RuntimeError("Install updated upload limits and initialize prescription analysis first.")
    if (app.config.get("WTF_CSRF_ENABLED",True) is not True
            or app.config.get("WTF_CSRF_CHECK_DEFAULT",True) is not True
            or "POST" not in app.config.get("WTF_CSRF_METHODS",{"POST","PUT","PATCH","DELETE"})):
        raise RuntimeError("Medication review requires POST CSRF protection.")
    enabled=str(app.config.get("PRESCRIPTION_MEDICINE_REFERENCE_ENABLED",
                               os.getenv("PRESCRIPTION_MEDICINE_REFERENCE_ENABLED","false"))).strip().lower() in {"true","1","yes"}
    client=reference_client if reference_client is not None else (PublicReferenceClient() if enabled else None)
    store=MedicationReviewStore(app.extensions[ANALYSIS_KEY]["store"].connection_factory)
    app.extensions[EXTENSION_KEY]={"store":store,"client":client,"slot":BoundedSemaphore(1)}
    app.register_blueprint(medication_review_bp)
    return store


@medication_review_bp.app_context_processor
def enabled():
    return {"medication_review_enabled":True}


medication_review_bp.after_request(private)


def runtime():
    return current_app.extensions[EXTENSION_KEY]


def store():
    return runtime()["store"]


def page(document_id, *, notice=None,status=200,entry=None,prefill=None,reference=None,candidate_index=None):
    uid=owner()
    doc=display_record(store().get_metadata(uid,document_id))
    entries=store().list_entries(uid,document_id)
    analysis=store().get_view(uid,document_id)["analysis"]
    suggestions=draft_cards(analysis)
    for med in suggestions+entries:
        med["lookup_name"]=reference_name(med)
        med["auto_ticket"]=_ticket("auto",uid,document_id,med) if med["lookup_name"] else None
    if reference is not None and not any(
            m["entry_id"]==reference["entry"]["entry_id"] and m["revision"]==reference["entry"]["revision"]
            for m in suggestions+entries):
        reference=None
        notice="The medicine changed. Start a new lookup."
        status=409
    if candidate_index is not None:
        if not 1<=candidate_index<=len(suggestions):
            abort(404)
        suggestion=suggestions[candidate_index-1]
        prefill={"page":suggestion["page"],**{key:suggestion.get(key) or "" for key in FIELDS}}
    if prefill is None:
        prefill={"page":1,**{k:"" for k in FIELDS}}
    return render_template("prescription/medication_review.html",doc=doc,entries=entries,
                           suggestions=suggestions,entry=entry,prefill=prefill,fields=FIELDS,
                           max_entries=MAX_ENTRIES,lookup_ready=runtime()["client"] is not None,
                           notice=notice,reference=reference,correction_open=entry is not None or candidate_index is not None or (status==400 and prefill is not None),
                           draft_revision=suggestions[0]["revision"] if suggestions else None,
                           analysis_status=analysis["status"] if analysis else None),status


@medication_review_bp.errorhandler(PrescriptionNotFound)
def missing(_):
    return render_template("prescription/medication_review.html",error="Document or medication entry not found."),404


@medication_review_bp.errorhandler(FamilyStorageError)
def unavailable(_):
    current_app.logger.warning("Medication review storage unavailable.")
    return render_template("prescription/medication_review.html",error="Private medication storage is unavailable. Check the database."),503


@medication_review_bp.errorhandler(411)
@medication_review_bp.errorhandler(413)
@medication_review_bp.errorhandler(415)
def invalid_body(exc):
    return render_template("prescription/medication_review.html",error="Invalid form. Reload and try again."),exc.code


@medication_review_bp.get("/<document_id>/medications/")
@login_required
@role_required("patient")
def index(document_id):
    return page(document_id)


@medication_review_bp.get("/<document_id>/medications/from-draft/<int:candidate>")
@login_required
@role_required("patient")
def from_draft(document_id,candidate):
    return page(document_id,candidate_index=candidate)


@medication_review_bp.get("/<document_id>/medications/<entry_id>/edit")
@login_required
@role_required("patient")
def edit(document_id,entry_id):
    row=store().get_entry(owner(),document_id,entry_id)
    return page(document_id,entry=row,prefill=row)


def _save(document_id,entry_id=None):
    uid=owner()
    doc=store().get_metadata(uid,document_id)
    existing=store().get_entry(uid,document_id,entry_id) if entry_id is not None else None
    fields=FORM_FIELDS|({"revision"} if existing else set())
    if not form_is(fields) or request.form["reviewed"]!="yes":
        return page(document_id,notice="Compare the fields with the original and confirm the transcription.",status=400,
                    entry=existing,prefill=existing)
    try:
        data=validate_entry({k:request.form[k] for k in set(FIELDS)|{"page"}},doc["page_count"])
    except ValueError:
        return page(document_id,notice="Check the page number, medicine name and field lengths.",status=400,
                    entry=existing,prefill=existing)
    try:
        store().save_entry(uid,document_id,data,reviewed=True,entry_id=entry_id,
                           revision=request.form.get("revision"))
    except MedicationConflict:
        return page(document_id,notice="The entry changed. Compare again before saving.",status=409)
    except MedicationLimit:
        return page(document_id,notice="The entry limit has been reached.",status=409)
    flash("Medication transcription saved. It is not a verified treatment instruction.","success")
    return redirect(url_for("medication_review.index",document_id=document_id),code=303)


@medication_review_bp.post("/<document_id>/medications/add")
@login_required
@role_required("patient")
def add(document_id):
    current_app.extensions["csrf"].protect()
    return _save(document_id)


@medication_review_bp.post("/<document_id>/medications/<entry_id>/edit")
@login_required
@role_required("patient")
def update(document_id,entry_id):
    current_app.extensions["csrf"].protect()
    return _save(document_id,entry_id)


@medication_review_bp.post("/<document_id>/medications/<entry_id>/delete")
@login_required
@role_required("patient")
def delete(document_id,entry_id):
    current_app.extensions["csrf"].protect()
    uid=owner()
    store().get_entry(uid,document_id,entry_id)
    if not form_is({"csrf_token","revision","confirm_delete"}) or request.form["confirm_delete"]!="yes":
        abort(400)
    try:
        store().delete_entry(uid,document_id,entry_id,request.form["revision"])
    except MedicationConflict:
        return page(document_id,notice="The entry changed. Reload before deleting.",status=409)
    flash("Medication transcription removed. Original and OCR drafts remain saved.","success")
    return redirect(url_for("medication_review.index",document_id=document_id),code=303)


@medication_review_bp.post("/<document_id>/medications/import-draft")
@login_required
@role_required("patient")
def import_draft(document_id):
    current_app.extensions["csrf"].protect()
    if not form_is({"csrf_token","revision","reviewed"}) or request.form["reviewed"]!="yes":
        abort(400)
    try:
        result=store().import_draft(owner(),document_id,request.form["revision"],reviewed=True)
    except MedicationConflict:
        return page(document_id,notice="The extracted draft changed. Review the current cards before saving.",status=409)
    except MedicationLimit:
        return page(document_id,notice="The complete import would exceed the entry limit. Nothing was saved.",status=409)
    flash(f'{result["saved"]} transcription(s) saved; {result["duplicates"]} exact copies skipped; '
          f'{result["requires_correction"]} require individual correction.','success')
    return redirect(url_for("medication_review.index",document_id=document_id),code=303)


def _reference_result(doc,row,raw,*,automatic=False):
    uid=owner()
    result={**raw,"entry":row}
    if raw["stage"]=="concepts":
        result["concepts"]=[{**c,"ticket":_ticket("auto-concept" if automatic else "concept",uid,doc,row,concept=c)}
                            for c in raw["concepts"]]
        result["automatic"]=automatic
    elif raw["stage"]=="labels":
        result["labels"]=[{**label,"ticket":_ticket("label",uid,doc,row,concept=raw["concept"],
                             set_id=label["set_id"],version=label["version"])} for label in raw["labels"]]
    return result


@medication_review_bp.post("/<document_id>/medications/auto-reference")
@login_required
@role_required("patient")
def auto_reference(document_id):
    current_app.extensions["csrf"].protect()
    if not form_is({"csrf_token","ticket","consent"}) or request.form["consent"]!="yes":
        abort(400)
    uid=owner()
    # Check document ownership before decoding or processing selection.
    store().get_metadata(uid,document_id)
    try:
        value=_serializer().loads(request.form["ticket"],max_age=900)
        if not isinstance(value,dict) or value.get("uid")!=uid or value.get("document")!=document_id or value.get("kind")!="auto":
            raise BadData("Wrong scope")
        row=store().get_reference_entry(uid,document_id,value.get("entry"),revision=value.get("revision"))
        _verify("auto",uid,document_id,row)
    except (BadData,ValueError,TypeError,MedicationConflict,PrescriptionNotFound):
        return page(document_id,notice="The medicine selection changed or expired. Refresh and select it again.",status=409)
    name=reference_name(row)
    if not name:
        return page(document_id,notice="This extracted name is not suitable for exact search. Compare and correct it first.",status=400)
    return _reference(document_id,row["entry_id"],"auto",selected=row)


@medication_review_bp.post("/<document_id>/medications/<entry_id>/auto-concept")
@login_required
@role_required("patient")
def auto_concept(document_id,entry_id):
    current_app.extensions["csrf"].protect()
    return _reference(document_id,entry_id,"auto-concept")


def _serializer():
    return URLSafeTimedSerializer(current_app.secret_key,salt="arogya-medication-reference-v1")


def _ticket(kind,uid,document_id,row,**payload):
    # Only public reference IDs and opaque entry/version IDs in signed form values.
    return _serializer().dumps({"kind":kind,"uid":uid,"document":document_id,
                                "entry":row["entry_id"],"revision":row["revision"],**payload})


def _verify(kind,uid,document_id,row):
    try:
        value=_serializer().loads(request.form["ticket"],max_age=900)
        if not isinstance(value,dict) or any(value.get(k)!=x for k,x in {
            "kind":kind,"uid":uid,"document":document_id,"entry":row["entry_id"],
            "revision":row["revision"]}.items()):
            raise BadData("Wrong scope")
        return value
    except (BadData,ValueError,TypeError):
        raise MedicationConflict("Reference selection expired or changed.") from None


def _reference(document_id,entry_id,stage,*,selected=None):
    uid=owner()
    row=selected if selected is not None else store().get_reference_entry(uid,document_id,entry_id)
    fields=({"csrf_token","revision","medicine","consent"} if stage=="search" else
            {"csrf_token","ticket","consent"} if stage=="auto" else {"csrf_token","ticket"})
    if not form_is(fields):
        abort(400)
    client=runtime()["client"]
    if client is None:
        return page(document_id,notice="Public medicine lookup is disabled.",status=503)
    slot=runtime()["slot"]
    if not slot.acquire(blocking=False):
        return page(document_id,notice="Reference lookup is busy. Retry shortly.",status=409)
    try:
        store().get_reference_entry(uid,document_id,entry_id,revision=row["revision"])
        if stage in {"auto","auto-concept"}:
            if stage=="auto":
                _verify("auto",uid,document_id,row)
                raw=automatic_reference(client,reference_name(row))
            else:
                value=_verify("auto-concept",uid,document_id,row)
                raw=automatic_reference(client,None,concept=value["concept"])
            result=_reference_result(document_id,row,raw,automatic=True)
        elif stage=="search":
            if request.form["consent"]!="yes":
                abort(400)
            if row["revision"]!=request.form["revision"]:
                raise MedicationConflict("Entry changed.")
            try:
                name=query_name(request.form["medicine"])
            except ValueError:
                return page(document_id,notice="Enter only a single medicine or product name, without personal details.",status=400)
            concepts=client.search(name)
            result={"stage":"concepts","entry":row,"query":name,"concepts":[
                {**concept,"ticket":_ticket("concept",uid,document_id,row,concept=concept)} for concept in concepts]}
        elif stage=="labels":
            value=_verify("concept",uid,document_id,row)
            concept=value["concept"]
            labels=client.labels(concept)
            result={"stage":"labels","entry":row,"concept":concept,"labels":[
                {**label,"ticket":_ticket("label",uid,document_id,row,concept=concept,
                                         set_id=label["set_id"],version=label["version"])} for label in labels]}
        else:
            value=_verify("label",uid,document_id,row)
            result={"stage":"detail","entry":row,"concept":value["concept"],
                    "label":client.detail(value["concept"],value["set_id"],value["version"])}
        # If the entry was edited/deleted while the network request ran, do not present stale results.
        store().get_reference_entry(uid,document_id,entry_id,revision=row["revision"])
        return page(document_id,reference=result)
    except MedicationConflict:
        return page(document_id,notice="The entry or reference selection changed. Start a fresh lookup.",status=409)
    except ReferenceError as exc:
        return page(document_id,notice=MESSAGES.get(exc.code,"Reference unavailable."),status=503)
    finally:
        slot.release()


@medication_review_bp.post("/<document_id>/medications/<entry_id>/lookup")
@login_required
@role_required("patient")
def lookup(document_id,entry_id):
    current_app.extensions["csrf"].protect()
    return _reference(document_id,entry_id,"search")


@medication_review_bp.post("/<document_id>/medications/<entry_id>/labels")
@login_required
@role_required("patient")
def labels(document_id,entry_id):
    current_app.extensions["csrf"].protect()
    return _reference(document_id,entry_id,"labels")


@medication_review_bp.post("/<document_id>/medications/<entry_id>/label")
@login_required
@role_required("patient")
def label(document_id,entry_id):
    current_app.extensions["csrf"].protect()
    return _reference(document_id,entry_id,"detail")
