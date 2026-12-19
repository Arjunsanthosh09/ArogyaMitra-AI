"""Server-rendered, authenticated family reminder pages and CSRF-protected mutations."""
from __future__ import annotations
from datetime import datetime, time, timedelta
import math
from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, url_for
from flask_login import current_user, login_required
from ..utils.decorators import role_required
from ..models.family_profile import FamilyNotFound, FamilyConflict, FamilyStorageError, FamilyLimit
from ..models.family_reminder import FamilyReminderStore
from ..services.family_profile_service import owner_id, parse_version, valid_profile_id
from ..services.family_reminder_service import (
    KINDS, FREQUENCIES, STATUSES, FIELDS, MIN_DATE, MAX_DATE, MAX_SCHEDULES, IST,
    PAGE_SIZE, blank_form, parse_reminder, now_utc, today_ist, read_date,
    expand, weekly_analytics, schedule_state,
)

family_reminder_bp=Blueprint("family_reminder",__name__,url_prefix="/patient/family-health")
EXTENSION_KEY="arogya_family_reminders"
VIEWS=("today","upcoming","history","schedules")


def init_family_reminders(app, *, connection_factory=None):
    if EXTENSION_KEY in app.extensions:
        raise RuntimeError("Family reminders already initialized.")
    if not all(k in app.extensions for k in ("arogya_family_health","csrf")):
        raise RuntimeError("Initialize family profiles and CSRF first.")
    if app.config.get("WTF_CSRF_ENABLED",True) is not True or app.config.get("WTF_CSRF_CHECK_DEFAULT",True) is not True:
        raise RuntimeError("Family reminders require active CSRF protection.")
    factory=connection_factory or app.extensions["arogya_family_health"].connection_factory
    app.extensions[EXTENSION_KEY]=FamilyReminderStore(factory)
    app.register_blueprint(family_reminder_bp)
    return app.extensions[EXTENSION_KEY]


@family_reminder_bp.app_context_processor
def enabled():
    return {"family_reminders_enabled":True}


def owner():
    try:
        return owner_id(current_user.get_id())
    except ValueError:
        abort(403)


def store():
    return current_app.extensions[EXTENSION_KEY]


def view(page, **kwargs):
    return render_template("family/family_reminders.html",page=page,kinds=KINDS,frequencies=FREQUENCIES,
                           statuses=STATUSES,max_schedules=MAX_SCHEDULES,**kwargs)


def dashboard_url(profile_id=None, **args):
    if profile_id is None:
        return url_for("family_reminder.index",**args)
    return url_for("family_reminder.profile",profile_id=profile_id,**args)


def read_form(allowed):
    if set(request.form)-(set(allowed)|{"csrf_token"}) or any(len(request.form.getlist(k))!=1 for k in request.form):
        abort(400)
    return {k:request.form.get(k,"") for k in allowed}


@family_reminder_bp.before_request
def protect_posts():
    if request.method=="POST":
        if request.content_length is not None and request.content_length>16000:
            abort(413)
        if request.mimetype!="application/x-www-form-urlencoded":
            abort(415)
        current_app.extensions["csrf"].protect()


@family_reminder_bp.after_request
def private(response):
    response.headers["Cache-Control"]="no-store, private, max-age=0"
    response.headers["Pragma"]="no-cache"
    response.headers["Referrer-Policy"]="no-referrer"
    response.headers["X-Content-Type-Options"]="nosniff"
    response.headers["X-Frame-Options"]="DENY"
    return response


@family_reminder_bp.errorhandler(FamilyNotFound)
def missing(_):
    return view("error",error="Family profile or reminder not found."),404


@family_reminder_bp.errorhandler(FamilyConflict)
def conflict(_):
    return view("error",error="The reminder or completion changed, or the occurrence is not due. Return to the reminder dashboard and refresh."),409


@family_reminder_bp.errorhandler(FamilyLimit)
def limit(_):
    return view("error",error=f"This profile reached its limit of {MAX_SCHEDULES} saved schedules, including stopped schedules. No history has been deleted."),409


@family_reminder_bp.errorhandler(FamilyStorageError)
def storage(_):
    current_app.logger.warning("Family reminder storage unavailable.")
    return view("error",error="Family reminders are temporarily unavailable. Verify the MySQL tables and configuration."),503


def calendar(profile_id,start,end,now):
    profile,schedules,completions=store().calendar(owner(),profile_id,start,end)
    try:
        return profile,expand(schedules,completions,start,end,now=now)
    except (ValueError,TypeError,KeyError) as exc:
        raise FamilyStorageError("Invalid reminder calendar.") from exc


def dashboard(profile_id=None):
    if set(request.args)-{"view","p","history_end"} or any(len(request.args.getlist(k))!=1 for k in request.args):
        abort(400)
    tab=request.args.get("view","today")
    if tab not in VIEWS:
        abort(400)
    if tab!="history" and "history_end" in request.args:
        abort(400)
    raw_page=request.args.get("p","1")
    if not raw_page.isascii() or not raw_page.isdigit() or not 1<=len(raw_page)<=5 or int(raw_page)<1:
        abort(400)
    page_num=int(raw_page)
    # One clock snapshot for derived calendar state; no data is written by GET.
    now=now_utc()
    today=today_ist(now)
    try:
        hist_end=read_date(request.args.get("history_end",today.isoformat()))
        if hist_end>today:
            raise ValueError()
    except ValueError:
        abort(400)
    hist_start=max(MIN_DATE,hist_end-timedelta(days=29))
    week_start=max(MIN_DATE,today-timedelta(days=6))
    next_end=min(MAX_DATE,today+timedelta(days=7))
    profile, rows = calendar(profile_id,week_start,next_end,now)
    today_rows=[r for r in rows if r["day"]==today]
    upcoming=[r for r in rows if r["day"]>today]
    stats={"pending":sum(r["status"]=="pending" for r in today_rows),
           "overdue":sum(r["status"]=="overdue" for r in today_rows),
           "completed":sum(r["status"]=="completed" for r in today_rows),
           "missed":sum(r["status"]=="missed" for r in rows),
           "upcoming":len(upcoming)}
    analytics=weekly_analytics(rows,now=now)
    notification_slots=[]
    if tab=="today":
        items=today_rows
        # The client receives only opaque occurrence IDs and due timestamps, not labels or names.
        notification_slots=[{"key":r["reminder_id"]+":"+r["day"].isoformat(),"due":r["due_epoch"]}
                            for r in today_rows if r["status"] in ("pending","overdue")]
    elif tab=="upcoming":
        items=upcoming
    elif tab=="history":
        _,history=calendar(profile_id,hist_start,hist_end,now)
        items=list(reversed([r for r in history if r["status"] in ("completed","overdue","missed")]))
    else:
        _,schedules=store().list_schedules(owner(),profile_id)
        try:
            items=[dict(r,state=schedule_state(r,now=now)) for r in schedules]
        except (ValueError,TypeError,KeyError) as exc:
            raise FamilyStorageError("Invalid stored schedules.") from exc
    pages=max(1,math.ceil(len(items)/PAGE_SIZE))
    if page_num>pages:
        abort(404)
    def tab_url(which,p=1):
        kwargs={"view":which}
        if p>1:
            kwargs["p"]=p
        if which=="history":
            kwargs["history_end"]=hist_end.isoformat()
        return dashboard_url(profile_id,**kwargs)
    profiles=current_app.extensions["arogya_family_health"].list(owner()) if profile_id is None else []
    return view("dashboard",profile=profile,profiles=profiles,tab=tab,stats=stats,analytics=analytics,
                today=today,items=items[(page_num-1)*PAGE_SIZE:page_num*PAGE_SIZE],total=len(items),
                page_num=page_num,pages=pages,tab_url=tab_url,hist_start=hist_start,hist_end=hist_end,
                min_date=MIN_DATE,notification_slots=notification_slots,
                expires_epoch=int(datetime.combine(today+timedelta(days=1),time.min,tzinfo=IST).timestamp()),
                scope="profile" if profile_id else "all")


@family_reminder_bp.get("/reminders/")
@login_required
@role_required("patient")
def index():
    return dashboard()


@family_reminder_bp.get("/<profile_id>/reminders/")
@login_required
@role_required("patient")
def profile(profile_id):
    return dashboard(profile_id)


@family_reminder_bp.route("/<profile_id>/reminders/new",methods=["GET","POST"])
@login_required
@role_required("patient")
def create(profile_id):
    profile=current_app.extensions["arogya_family_health"].get(owner(),profile_id)
    now=now_utc()
    today=today_ist(now)
    if request.method=="GET":
        return view("form",profile=profile,form_data=blank_form(now),errors={},today=today)
    submitted=read_form(set(FIELDS)|{"simulated_consent"})
    raw={k:submitted[k] for k in FIELDS}
    reminder,errors=parse_reminder(raw,now=now)
    if submitted["simulated_consent"]!="yes":
        errors["simulated_consent"]="Confirm that this uses sample information and follows the existing schedule."
    if errors:
        return view("form",profile=profile,form_data=raw,errors=errors,today=today),400
    store().create(owner(),profile_id,reminder,now=now)
    flash("Family reminder scheduled.","success")
    return redirect(dashboard_url(profile_id,view="schedules"),code=303)


@family_reminder_bp.post("/<profile_id>/reminders/<reminder_id>/completion")
@login_required
@role_required("patient")
def completion(profile_id,reminder_id):
    form=read_form({"occurrence_date","action","scope"})
    try:
        day=read_date(form["occurrence_date"])
    except ValueError:
        abort(400)
    if form["action"] not in {"complete","undo"} or form["scope"] not in {"profile","all"}:
        abort(400)
    complete=form["action"]=="complete"
    now=now_utc()
    store().set_completion(owner(),profile_id,reminder_id,day,complete=complete,expected=not complete,now=now)
    flash("Completion recorded." if complete else "Completion mark removed.","success")
    target=profile_id if form["scope"]=="profile" else None
    if day==today_ist(now):
        return redirect(dashboard_url(target,view="today"),code=303)
    return redirect(dashboard_url(target,view="history",history_end=day.isoformat()),code=303)


@family_reminder_bp.post("/<profile_id>/reminders/<reminder_id>/stop")
@login_required
@role_required("patient")
def stop(profile_id,reminder_id):
    form=read_form({"version","confirm_stop","scope"})
    try:
        version=parse_version(form["version"])
    except ValueError:
        abort(400)
    if form["confirm_stop"]!="yes" or form["scope"] not in {"profile","all"}:
        abort(400)
    store().stop(owner(),profile_id,reminder_id,version,now=now_utc())
    flash("Future occurrences stopped. Past activity is retained.","success")
    return redirect(dashboard_url(profile_id if form["scope"]=="profile" else None,view="schedules"),code=303)
