"""Family reminder tests: SQLite adapter and Flask routes when installed.

No production database, actual medical records or ML model is accessed.
"""
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from functools import wraps
import importlib
import importlib.util
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
PKG = "_family_reminder_fixture"
package = types.ModuleType(PKG)
package.__path__ = [str(ROOT / "app")]
sys.modules[PKG] = package
svc = importlib.import_module(PKG + ".services.family_medical_history_service")
profile_svc = importlib.import_module(PKG + ".services.family_profile_service")
repo = importlib.import_module(PKG + ".models.family_medical_history_model")
parent_repo = importlib.import_module(PKG + ".models.family_profile")

reminders = importlib.import_module(PKG + ".models.family_reminder")
schedule = importlib.import_module(PKG + ".services.family_reminder_service")
NOW = datetime(2026,1,31,2,0,tzinfo=timezone.utc) # 07:30 IST
FORM = dict(kind="medication",title="Sample scheduled reminder",details="Sample notes",
            frequency="daily",start_date="2026-01-31",end_date="2026-04-30",reminder_time="08:00")




class Cursor:
    def __init__(self, cur):
        self.cur = cur

    @property
    def rowcount(self):
        return self.cur.rowcount

    def execute(self, sql, args=()):
        self.cur.execute(sql.replace("%s", "?").replace(" FOR UPDATE", ""),
                         tuple(x.isoformat() if isinstance(x, date) else x for x in args))

    def fetchone(self):
        row = self.cur.fetchone()
        return dict(row) if row is not None else None

    def fetchall(self):
        return [dict(row) for row in self.cur.fetchall()]

    def close(self):
        self.cur.close()


class Connection:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON").close()

    def cursor(self, dictionary=True):
        return Cursor(self.db.cursor())

    def commit(self):
        self.db.commit()

    def rollback(self):
        self.db.rollback()

    def close(self):
        self.db.close()


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db = Path(self.temp.name) / "family_history.sqlite"
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con:
                con.executescript("""
                    CREATE TABLE users(id INTEGER PRIMARY KEY);
                    INSERT INTO users VALUES (1),(2),(3);
                    CREATE TABLE family_health_profiles(
                        profile_id TEXT PRIMARY KEY,
                        owner_user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
                        display_name TEXT NOT NULL, relationship TEXT NOT NULL,
                        age_years INTEGER, gender TEXT, blood_group TEXT,
                        version INTEGER DEFAULT 1, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE family_medical_history(
                        record_id TEXT PRIMARY KEY,
                        profile_id TEXT NOT NULL REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                        title TEXT NOT NULL, category TEXT NOT NULL, status TEXT NOT NULL,
                        event_date TEXT, notes TEXT, version INTEGER DEFAULT 1,
                        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                        updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE family_medical_cards(
                        profile_id TEXT PRIMARY KEY REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                        primary_name TEXT, primary_relationship TEXT, primary_phone TEXT,
                        alternate_name TEXT, alternate_relationship TEXT, alternate_phone TEXT,
                        version INTEGER DEFAULT 1, updated_at TEXT DEFAULT CURRENT_TIMESTAMP
                    );
                    CREATE TABLE family_reminder_schedules(
                        reminder_id TEXT PRIMARY KEY,profile_id TEXT NOT NULL REFERENCES family_health_profiles(profile_id) ON DELETE CASCADE,
                        kind TEXT NOT NULL,title TEXT NOT NULL,details TEXT,frequency TEXT NOT NULL,
                        start_date TEXT NOT NULL,end_date TEXT NOT NULL,reminder_time TEXT NOT NULL,
                        created_at_utc TEXT NOT NULL,stopped_at_utc TEXT,version INTEGER DEFAULT 1
                    );
                    CREATE TABLE family_reminder_completions(
                        reminder_id TEXT NOT NULL REFERENCES family_reminder_schedules(reminder_id) ON DELETE CASCADE,
                        occurrence_date TEXT NOT NULL,completed_at_utc TEXT NOT NULL,
                        PRIMARY KEY(reminder_id,occurrence_date)
                    );
                    CREATE TABLE medical_history(id INTEGER PRIMARY KEY, description TEXT);
                    INSERT INTO medical_history VALUES (1, 'Personal fixture remains unchanged');
                """).close()
        self.parent = parent_repo.FamilyProfileStore(lambda: Connection(self.db))
        self.history = repo.FamilyHistoryStore(lambda: Connection(self.db))
        self.reminders = reminders.FamilyReminderStore(lambda: Connection(self.db))
        self.a = self.parent.create(1, profile_svc.ProfileInput("Demo Parent", "parent", 52, "not_specified", None))
        self.b = self.parent.create(1, profile_svc.ProfileInput("Demo Sibling", "sibling", 20, "not_specified", None))
        self.c = self.parent.create(2, profile_svc.ProfileInput("Other account demo", "parent", 45, "not_specified", None))

    def sql(self, query, params=()):
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con, closing(con.execute(query, params)) as cur:
                return cur.fetchall()

    def item(self, **changes):
        value,errors=schedule.parse_reminder(dict(FORM,**changes),now=NOW)
        self.assertEqual(errors,{})
        return value

    def create_reminder(self, profile=None, owner=1, **changes):
        return self.reminders.create(owner,profile or self.a,self.item(**changes),now=NOW)

    def rows(self, profile=None, start=date(2026,1,31),end=date(2026,2,2),now=NOW+timedelta(days=2)):
        _,rows,marks=self.reminders.calendar(1,profile,start,end)
        return schedule.expand(rows,marks,start,end,now=now)


class CalendarTests(unittest.TestCase):
    def parse(self, **changes):
        return schedule.parse_reminder(dict(FORM,**changes),now=NOW)

    def test_validation_and_one_time(self):
        value,errors=self.parse(frequency="once",end_date="")
        self.assertFalse(errors)
        self.assertEqual(value.start_date,value.end_date)
        for key,value in [
            ("kind","diagnosis"),("frequency","hourly"),("title",""),("title","x"*121),
            ("details","x"*501),("details","bad\u202etext"),("reminder_time","24:00"),
            ("start_date","2026-02-30"),("start_date","2026-01-30"),("end_date","2026-01-30"),
            ("end_date","2028-01-01"),("start_date","2028-01-01"),("end_date",""),
            ("reminder_time","07:29"),("title",123),("profile_id","forged")
        ]:
            with self.subTest(key=key,value=str(value)[:20]):
                self.assertIsNone(self.parse(**{key:value})[0])
        self.assertIsNone(self.parse(frequency="once")[0])

    def test_ist_utc_boundary(self):
        self.assertEqual(schedule.due_at(date(2026,2,1),"00:10"),
                         datetime(2026,1,31,18,40,tzinfo=timezone.utc))
        self.assertEqual(schedule.today_ist(datetime(2026,1,31,18,30,tzinfo=timezone.utc)),date(2026,2,1))
        self.assertEqual(schedule.due_at(date(2026,2,1),"23:59").hour,18)

    def test_monthly_anchor_short_month_and_leap(self):
        s=dict(start_date=date(2026,1,31),end_date=date(2026,4,30),frequency="monthly",reminder_time="08:00")
        self.assertTrue(schedule.matches_date(s,date(2026,2,28)))
        self.assertFalse(schedule.matches_date(s,date(2026,3,28)))
        self.assertTrue(schedule.matches_date(s,date(2026,3,31)))
        self.assertTrue(schedule.matches_date(s,date(2026,4,30)))
        s.update(start_date=date(2028,1,31),end_date=date(2028,3,31))
        self.assertTrue(schedule.matches_date(s,date(2028,2,29)))
        self.assertFalse(schedule.matches_date(s,date(2028,2,28)))

    def test_weekly_once_end_inclusive(self):
        s=dict(start_date=date(2026,1,31),end_date=date(2026,2,7),frequency="weekly",reminder_time="08:00")
        self.assertTrue(schedule.matches_date(s,date(2026,1,31)))
        self.assertFalse(schedule.matches_date(s,date(2026,2,1)))
        self.assertTrue(schedule.matches_date(s,date(2026,2,7)))
        self.assertFalse(schedule.matches_date(s,date(2026,2,14)))
        s.update(frequency="once")
        self.assertFalse(schedule.matches_date(s,date(2026,2,7)))

    def test_current_minute_and_long_window_rejected(self):
        item,errors=schedule.parse_reminder(dict(FORM,reminder_time="07:30"),now=NOW+timedelta(seconds=45))
        self.assertFalse(errors)
        self.assertIsNotNone(item)
        with self.assertRaises(ValueError):
            schedule.expand([],[],date(2026,1,1),date(2026,2,1),now=NOW)

    def test_analytics_due_only_and_zero(self):
        now=NOW+timedelta(minutes=60)
        d=schedule.today_ist(now)
        due=int((now-timedelta(minutes=30)).timestamp())
        data=[dict(day=d,kind="medication",status="completed",due_epoch=due),
              dict(day=d,kind="medication",status="overdue",due_epoch=due),
              dict(day=d,kind="medication",status="pending",due_epoch=due+7200),
              dict(day=d,kind="appointment",status="completed",due_epoch=due)]
        summary=schedule.weekly_analytics(data,now=now)
        self.assertEqual((summary["completed"],summary["due"],summary["rate"]),(1,2,50.0))
        self.assertEqual(len(summary["days"]),7)
        self.assertIsNone(schedule.weekly_analytics([],now=now)["rate"])
        self.assertIsNone(summary["days"][0]["rate"])


class StoreTests(Fixture):
    def test_per_occurrence_status_and_undo(self):
        key=self.create_reminder()
        d=date(2026,1,31)
        self.assertEqual(self.rows(self.a,now=NOW)[0]["status"],"pending")
        self.assertEqual(self.rows(self.a,now=NOW+timedelta(minutes=30))[0]["status"],"overdue")
        self.reminders.set_completion(1,self.a,key,d,complete=True,expected=False,now=NOW+timedelta(hours=1))
        self.assertEqual([r["status"] for r in self.rows(self.a)],["completed","missed","pending"])
        self.reminders.set_completion(1,self.a,key,d,complete=False,expected=True,now=NOW+timedelta(days=2))
        self.assertEqual(self.rows(self.a)[0]["status"],"missed")

    def test_no_future_or_off_schedule_completion(self):
        key=self.create_reminder(frequency="weekly")
        for day,now in [(date(2026,1,31),NOW),(date(2026,2,1),NOW+timedelta(days=5)),
                        (date(2026,2,7),NOW+timedelta(days=1)),(date(2026,1,30),NOW)]:
            with self.assertRaises(parent_repo.FamilyConflict):
                self.reminders.set_completion(1,self.a,key,day,complete=True,expected=False,now=now)
        self.assertEqual(self.sql("SELECT * FROM family_reminder_completions"),[])

    def test_stop_retains_past_and_does_not_make_future_missed(self):
        key=self.create_reminder()
        d=date(2026,1,31)
        self.reminders.set_completion(1,self.a,key,d,complete=True,expected=False,now=NOW+timedelta(hours=1))
        self.reminders.stop(1,self.a,key,1,now=NOW+timedelta(hours=10))
        self.assertEqual([r["status"] for r in self.rows(self.a)],["completed"])
        with self.assertRaises(parent_repo.FamilyConflict):
            self.reminders.set_completion(1,self.a,key,date(2026,2,1),complete=True,expected=False,now=NOW+timedelta(days=2))
        with self.assertRaises(parent_repo.FamilyConflict):
            self.reminders.stop(1,self.a,key,1,now=NOW+timedelta(days=2))

    def test_stop_before_due_excludes_today(self):
        key=self.create_reminder()
        self.reminders.stop(1,self.a,key,1,now=NOW+timedelta(minutes=1))
        self.assertFalse(self.rows(self.a))

    def test_stale_completion_and_independent_occurrence(self):
        key=self.create_reminder()
        first=date(2026,1,31)
        second=date(2026,2,1)
        marked=NOW+timedelta(days=2)
        self.reminders.set_completion(1,self.a,key,first,complete=True,expected=False,now=marked)
        self.reminders.set_completion(1,self.a,key,second,complete=True,expected=False,now=marked)
        with self.assertRaises(parent_repo.FamilyConflict):
            self.reminders.set_completion(1,self.a,key,first,complete=True,expected=False,now=marked)
        self.reminders.set_completion(1,self.a,key,first,complete=False,expected=True,now=marked)
        with self.assertRaises(parent_repo.FamilyConflict):
            self.reminders.set_completion(1,self.a,key,first,complete=False,expected=True,now=marked)
        self.assertEqual([r["status"] for r in self.rows(self.a)],["missed","completed","pending"])

    def test_owner_and_sibling_isolation(self):
        key=self.create_reminder(title="OWNER A ONLY")
        self.create_reminder(profile=self.b,title="SIBLING ONLY")
        self.create_reminder(profile=self.c,owner=2,title="OTHER OWNER")
        self.assertEqual({r["title"] for r in self.rows()},{"OWNER A ONLY","SIBLING ONLY"})
        self.assertEqual({r["title"] for r in self.rows(self.a)},{"OWNER A ONLY"})
        for wrong_owner,wrong_profile in [(2,self.a),(1,self.b)]:
            with self.subTest(owner=wrong_owner,profile=wrong_profile):
                for action in (
                    lambda:self.reminders.get(wrong_owner,wrong_profile,key),
                    lambda:self.reminders.stop(wrong_owner,wrong_profile,key,1,now=NOW),
                    lambda:self.reminders.set_completion(wrong_owner,wrong_profile,key,date(2026,1,31),
                                                   complete=True,expected=False,now=NOW+timedelta(hours=2))):
                    with self.assertRaises(parent_repo.FamilyNotFound):
                        action()
        with self.assertRaises(parent_repo.FamilyNotFound):
            self.reminders.calendar(2,self.a,date(2026,1,31),date(2026,2,1))
        with self.assertRaises(parent_repo.FamilyNotFound):
            self.reminders.create(2,self.a,self.item(),now=NOW)

    def test_cascade_and_existing_personal_health_unchanged(self):
        a=self.create_reminder()
        b=self.create_reminder(profile=self.b)
        self.reminders.set_completion(1,self.a,a,date(2026,1,31),complete=True,expected=False,now=NOW+timedelta(hours=2))
        self.parent.delete(1,self.a,1)
        self.assertEqual(self.sql("SELECT reminder_id FROM family_reminder_schedules WHERE reminder_id=?",(a,)),[])
        self.assertEqual(self.sql("SELECT reminder_id FROM family_reminder_completions WHERE reminder_id=?",(a,)),[])
        self.assertEqual(self.reminders.get(1,self.b,b)[1]["reminder_id"],b)
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Personal fixture remains unchanged",)])

    def test_limit_and_transaction_failure(self):
        from unittest.mock import patch
        with patch.object(reminders,"MAX_SCHEDULES",1):
            key=self.create_reminder()
            with self.assertRaises(parent_repo.FamilyLimit):
                self.create_reminder()
            self.create_reminder(profile=self.b)
        self.sql("""CREATE TRIGGER fail_mark BEFORE INSERT ON family_reminder_completions
                    BEGIN SELECT RAISE(ABORT,'fixture error'); END""")
        with self.assertRaises(parent_repo.FamilyStorageError):
            self.reminders.set_completion(1,self.a,key,date(2026,1,31),complete=True,expected=False,now=NOW+timedelta(hours=2))
        self.assertEqual(self.sql("SELECT * FROM family_reminder_completions"),[])


HAS_JINJA=importlib.util.find_spec("jinja2") is not None

@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class Templates(Fixture):
    def test_views_and_escaping(self):
        from jinja2 import Environment, ChoiceLoader, DictLoader, FileSystemLoader, select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block extra_css %}{% endblock %}{% block content %}{% endblock %}{% block extra_js %}{% endblock %}"}),
                     FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kwargs:"/"+endpoint,csrf_token=lambda:"fixture")
        t=env.get_template("family/family_reminders.html")
        self.create_reminder(title="Sample <script> & test")
        p=self.parent.get(1,self.a)
        rows=self.rows(self.a,now=NOW)
        analytics=schedule.weekly_analytics(rows,now=NOW)
        common=dict(profile=p,profiles=[],kinds=schedule.KINDS,frequencies=schedule.FREQUENCIES,statuses=schedule.STATUSES,
                    max_schedules=120,stats=dict(pending=1,overdue=0,completed=0,missed=0,upcoming=2),analytics=analytics,
                    today=date(2026,1,31),total=1,page_num=1,pages=1,tab_url=lambda key,p=1:"/"+key,
                    hist_start=date(2026,1,2),hist_end=date(2026,1,31),min_date=schedule.MIN_DATE,
                    notification_slots=[],scope="profile")
        for tab in ("today","upcoming","history","schedules"):
            items=rows[:1] if tab!="schedules" else [dict(self.reminders.list_schedules(1,self.a)[1][0],state="Scheduled")]
            html=t.render(page="dashboard",tab=tab,items=items,**common)
            self.assertIn("Sample &lt;script&gt; &amp; test",html)
            self.assertNotIn("Sample <script>",html)
            self.assertIn("Medication reminder completion",html)
            if tab=="today":
                self.assertIn('data-fr-pending',html)
                self.assertIn('disabled data-fr-wait',html)
                self.assertIn('fr-notification-data',html)
            if tab=="schedules":
                self.assertIn('confirm_stop',html)
        html=t.render(page="form",profile=p,form_data=FORM,errors={"title":"Bad title"},today=date(2026,1,31),
                      kinds=schedule.KINDS,frequencies=schedule.FREQUENCIES)
        self.assertIn("Bad title",html)
        self.assertIn('name="csrf_token"',html)
        self.assertIn("Reminders unavailable",t.render(page="error",error="Fixture"))
        profile_html=env.get_template("family/profiles.html").render(page="detail",profile=p,
            relationships=profile_svc.RELATIONSHIPS,genders=profile_svc.GENDERS,family_card_enabled=True,
            family_history_enabled=True,family_assessment_enabled=True,family_reminders_enabled=True)
        for name in ("family_card.index","family_history.index","family_assessment.index","family_reminder.profile"):
            self.assertIn(name,profile_html)


HAS_FLASK=all(importlib.util.find_spec(m) is not None for m in ("flask","flask_login","flask_wtf"))

@unittest.skipUnless(HAS_FLASK,"Flask, Flask-Login and Flask-WTF required")
class Routes(Fixture):
    def setUp(self):
        super().setUp()
        from flask import Flask, abort
        from flask_login import LoginManager,UserMixin,current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader,DictLoader
        from unittest.mock import patch
        def role_required(role):
            def decorator(fn):
                @wraps(fn)
                def wrapped(*args,**kwargs):
                    if not current_user.is_authenticated or current_user.role!=role:
                        abort(403)
                    return fn(*args,**kwargs)
                return wrapped
            return decorator
        utils=types.ModuleType(PKG+".utils")
        utils.__path__=[]
        sys.modules[utils.__name__]=utils
        dec=types.ModuleType(PKG+".utils.decorators")
        dec.role_required=role_required
        sys.modules[dec.__name__]=dec
        family=importlib.import_module(PKG+".routes.family_profiles")
        module=importlib.import_module(PKG+".routes.family_reminder_routes")
        app=Flask(__name__,template_folder=str(ROOT/"app/templates"))
        app.config.update(TESTING=True,SECRET_KEY="fixture-only-key")
        CSRFProtect(app)
        lm=LoginManager(app)
        lm.session_protection=None
        class User(UserMixin):
            def __init__(self,uid):
                self.id=str(uid)
                self.role="doctor" if self.id=="3" else "patient"
        @lm.user_loader
        def load(uid):
            return User(uid) if uid in {"1","2","3"} else None
        app.jinja_loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),app.jinja_loader])
        family.init_family_health(app,connection_factory=lambda:Connection(self.db))
        module.init_family_reminders(app)
        self.app=app
        self.module=module
        self.now=NOW
        mocked=patch.object(module,"now_utc",side_effect=lambda:self.now)
        mocked.start()
        self.addCleanup(mocked.stop)
        self.client=app.test_client()
        self.url="/patient/family-health/"+self.a+"/reminders/"
        self.hub="/patient/family-health/reminders/"

    def login(self,uid):
        with self.client.session_transaction() as session:
            session.clear()
            session["_user_id"]=str(uid)
            session["_fresh"]=True

    def token(self,url=None):
        import re
        r=self.client.get(url or self.url+"new")
        self.assertEqual(r.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',r.get_data(as_text=True)).group(1)

    def test_auth_csrf_sample_consent(self):
        self.assertEqual(self.client.get(self.hub).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.hub).status_code,403)
        self.login(1)
        self.assertEqual(self.client.post(self.url+"new",data=FORM).status_code,400)
        csrf=self.token()
        self.assertEqual(self.client.post(self.url+"new",data=dict(FORM,csrf_token=csrf)).status_code,400)
        self.assertEqual(self.client.post(self.url+"new",data=dict(FORM,csrf_token=csrf,simulated_consent="yes",owner_id="2")).status_code,400)
        self.assertEqual(self.reminders.list_schedules(1,self.a)[1],[])
        self.assertEqual(self.client.post(self.url+"new",data=dict(FORM,csrf_token=csrf,simulated_consent="yes")).status_code,303)

    def test_dashboard_filters_owner_and_private(self):
        self.create_reminder(title="OWNER ONE")
        self.create_reminder(profile=self.c,owner=2,title="OWNER TWO")
        self.login(1)
        for suffix in ("","?view=upcoming","?view=history","?view=schedules"):
            response=self.client.get(self.hub+suffix)
            self.assertEqual(response.status_code,200)
            self.assertIn("no-store",response.headers["Cache-Control"])
            self.assertNotIn(b"OWNER TWO",response.data)
        self.assertEqual(self.client.get(self.hub+"?view=bad").status_code,400)
        self.assertEqual(self.client.get(self.hub+"?view=today&history_end=2026-01-31").status_code,400)
        self.assertEqual(self.client.get(self.hub+"?view=history&history_end=2026-02-01").status_code,400)

    def test_completion_and_stop(self):
        key=self.create_reminder()
        self.login(1)
        token=self.token()
        payload={"csrf_token":token,"occurrence_date":"2026-01-31","action":"complete","scope":"profile"}
        url=self.url+key+"/completion"
        self.assertEqual(self.client.post(url,data=payload).status_code,409)
        self.now=NOW+timedelta(hours=2)
        self.assertEqual(self.client.post(url,data=payload).status_code,303)
        self.assertEqual(self.client.post(url,data=payload).status_code,409)
        self.assertIn(b"Marked completed",self.client.get(self.url).data)
        self.assertEqual(self.client.post(self.url+key+"/stop",data=dict(csrf_token=token,version="1",confirm_stop="yes",scope="profile")).status_code,303)
        self.assertEqual(self.client.post(url,data=dict(payload,action="undo")).status_code,303)
        self.assertEqual(self.client.get(url).status_code,405)

    def test_cross_owner_and_sibling_routes(self):
        key=self.create_reminder()
        self.login(1)
        token=self.token()
        sib="/patient/family-health/"+self.b+"/reminders/"+key+"/completion"
        self.assertEqual(self.client.post(sib,data=dict(csrf_token=token,occurrence_date="2026-01-31",action="complete",scope="profile")).status_code,404)
        self.login(2)
        own="/patient/family-health/"+self.c+"/reminders/new"
        token=self.token(own)
        self.assertEqual(self.client.get(self.url).status_code,404)
        self.assertEqual(self.client.get(self.url+"new").status_code,404)
        self.assertEqual(self.client.post(self.url+key+"/stop",data=dict(csrf_token=token,version="1",confirm_stop="yes",scope="all")).status_code,404)
        self.assertEqual(self.client.post(self.url+key+"/completion",data=dict(csrf_token=token,occurrence_date="2026-01-31",action="complete",scope="all")).status_code,404)

    def test_registration_and_navigation(self):
        self.login(1)
        response=self.client.get("/patient/family-health/"+self.a)
        self.assertIn(self.url.encode(),response.data)
        with self.assertRaises(RuntimeError):
            self.module.init_family_reminders(self.app)


if __name__=="__main__":
    unittest.main()
