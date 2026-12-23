"""Phase 23.1 synthetic file tests. No real prescriptions or production DB."""
from contextlib import closing
from datetime import datetime, timezone
from functools import wraps
import hashlib
import importlib
import importlib.util
import io
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
PKG="_prescription_upload_fixture"
pkg=types.ModuleType(PKG)
pkg.__path__=[str(ROOT/"app")]
sys.modules[PKG]=pkg
svc=importlib.import_module(PKG+".services.prescription_upload_service")
repo=importlib.import_module(PKG+".models.prescription_upload")
parent=importlib.import_module(PKG+".models.family_profile")
NOW=datetime(2026,1,31,21,0,tzinfo=timezone.utc)
HAS_PIL=importlib.util.find_spec("PIL") is not None
HAS_PDF=importlib.util.find_spec("pymupdf") is not None


def png():
    # Generated in memory; no real prescription.
    from PIL import Image
    with io.BytesIO() as buf:
        Image.new("RGB",(48,48),"white").save(buf,format="PNG")
        return buf.getvalue()


def image_bytes(kind):
    from PIL import Image
    with io.BytesIO() as buf:
        Image.new("RGB",(80,60),"white").save(buf,format=kind)
        return buf.getvalue()


def pdf_bytes(pages=1, *, encrypted=False, annotate=False, active=False, large=False):
    import pymupdf
    with pymupdf.open() as doc:
        for _ in range(pages):
            p=doc.new_page(width=2100 if large else 595,height=842)
            p.insert_text((30,35),"SAMPLE DOCUMENT ONLY")
            if annotate:
                p.add_text_annot((60,60),"Sample annotation")
        if active:
            # Benign action dictionary solely to verify rejection.
            doc.xref_set_key(doc.pdf_catalog(),"OpenAction","<< /S /Named /N /FirstPage >>")
        kwargs=dict(encryption=pymupdf.PDF_ENCRYPT_AES_256,owner_pw="fixture-owner",user_pw="fixture-user") if encrypted else {}
        return doc.tobytes(**kwargs)


class ValidationTests(unittest.TestCase):
    def test_label_and_name(self):
        self.assertEqual(svc.parse_label(""),"Prescription")
        self.assertEqual(svc.parse_label("  Sample 123 "),"Sample 123")
        self.assertEqual(svc.parse_label("പരിശോധന"),"പരിശോധന")
        for val in ("<script>", "a\u202eb", "a"*81, {}, "\n\t\n<", "///"):
            with self.subTest(val=val), self.assertRaises(svc.UploadValidationError):
                svc.parse_label(val)
        for val in ("demo.exe","demo.svg","demo.jpg.exe","../demo.png","C:\\demo.png","x\n.pdf",".","bad:pdf.pdf","a"*260+".pdf"):
            with self.subTest(val=val), self.assertRaises(svc.UploadValidationError):
                svc.filename_kind(val)
        self.assertEqual(svc.filename_kind("sample.JPG"),"jpeg")

    def test_bounded_stream(self):
        with patch.object(svc,"MAX_FILE_BYTES",10):
            self.assertEqual(svc.read_bounded(io.BytesIO(b"1234567890")),b"1234567890")
            with self.assertRaises(svc.UploadValidationError):
                svc.read_bounded(io.BytesIO(b"12345678901"))
            with self.assertRaises(svc.UploadValidationError):
                svc.read_bounded(io.BytesIO(b""))

    def test_metadata_projection_does_not_include_hash_or_content(self):
        raw=dict(document_id="a"*32,display_label="Sample",file_kind="png",size_bytes=2048,page_count=1,
                 uploaded_at_utc=NOW.replace(tzinfo=None),content_sha256="private",document_bytes=b"private")
        result=svc.display_record(raw)
        self.assertEqual(result["uploaded"],"01 Feb 2026, 02:30 AM IST")
        self.assertEqual(result["size"],"2.0 KiB")
        self.assertNotIn("document_bytes",result)
        self.assertNotIn("content_sha256",result)


@unittest.skipUnless(HAS_PIL,"Pillow required")
class ImageTests(unittest.TestCase):
    def test_valid_png_jpeg_and_spoofed_content(self):
        for ext,kind,pillow in (("png","png","PNG"),("jpeg","jpeg","JPEG")):
            raw=image_bytes(pillow)
            doc=svc.validate_document("sample."+ext,io.BytesIO(raw))
            self.assertEqual((doc.kind,doc.page_count,doc.data),(kind,1,raw))
            self.assertEqual(doc.sha256,hashlib.sha256(raw).hexdigest())
        for name,data in (("sample.png",b"<html>not an image</html>"),("sample.jpg",png()),
                          ("sample.png",png()[:25])):
            with self.subTest(name=name),self.assertRaises(svc.UploadValidationError):
                svc.validate_document(name,io.BytesIO(data))

    def test_image_limits_and_animation(self):
        from PIL import Image
        with patch.object(svc,"MAX_PIXELS",100):
            with self.assertRaises(svc.UploadValidationError):
                svc.validate_document("sample.png",io.BytesIO(png()))
        b=io.BytesIO()
        images=[Image.new("RGB",(10,10),c) for c in ("red","blue")]
        images[0].save(b,format="PNG",save_all=True,append_images=images[1:],duration=100,loop=0)
        with self.assertRaises(svc.UploadValidationError):
            svc.validate_document("sample.png",io.BytesIO(b.getvalue()))


@unittest.skipUnless(HAS_PDF,"PyMuPDF required")
class PDFTests(unittest.TestCase):
    def test_bounds_and_valid_roundtrip(self):
        raw=pdf_bytes(2)
        doc=svc.validate_document("sample.pdf",io.BytesIO(raw))
        self.assertEqual((doc.kind,doc.page_count,doc.data),("pdf",2,raw))
        for bad in (b"%PDF-1.7\ninvalid",pdf_bytes(11),pdf_bytes(1,large=True)):
            with self.assertRaises(svc.UploadValidationError):
                svc.validate_document("sample.pdf",io.BytesIO(bad))

    def test_encrypted_and_interactive_rejected(self):
        for raw in (pdf_bytes(encrypted=True),pdf_bytes(annotate=True),pdf_bytes(active=True)):
            with self.assertRaises(svc.UploadValidationError):
                svc.validate_document("sample.pdf",io.BytesIO(raw))
        self.assertIn("JavaScript",list(svc._pdf_names("<< /#4AavaScript (test) >>")))
        import pymupdf
        with pymupdf.open() as d:
            d.new_page()
            raw=d.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256,owner_pw="fixture-owner",user_pw="")
        with self.assertRaises(svc.UploadValidationError):
            svc.validate_document("sample.pdf",io.BytesIO(raw))

    def test_embedded_file_rejected(self):
        import pymupdf
        with pymupdf.open() as d:
            d.new_page()
            d.embfile_add("sample.txt",b"sample")
            data=d.tobytes()
        with self.assertRaises(svc.UploadValidationError):
            svc.validate_document("sample.pdf",io.BytesIO(data))


class Cursor:
    def __init__(self,cur): self.cur=cur
    @property
    def rowcount(self): return self.cur.rowcount
    def execute(self,sql,args=()):
        self.cur.execute(sql.replace("%s","?").replace(" FOR UPDATE",""),
            tuple(x.isoformat(sep=" ") if isinstance(x,datetime) else x for x in args))
    def fetchone(self):
        row=self.cur.fetchone()
        return dict(row) if row is not None else None
    def fetchall(self): return [dict(row) for row in self.cur.fetchall()]
    def close(self): self.cur.close()


class Connection:
    def __init__(self,path):
        self.db=sqlite3.connect(path)
        self.db.row_factory=sqlite3.Row
        self.db.execute("PRAGMA foreign_keys=ON").close()
    def cursor(self,dictionary=True): return Cursor(self.db.cursor())
    def commit(self): self.db.commit()
    def rollback(self): self.db.rollback()
    def close(self): self.db.close()


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.db=Path(self.temp.name)/"prescription.sqlite"
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con:
                con.executescript("""
                CREATE TABLE users(id INTEGER PRIMARY KEY);
                INSERT INTO users VALUES(1),(2),(3);
                CREATE TABLE prescription_documents(
                    document_id TEXT PRIMARY KEY,owner_user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    display_label TEXT NOT NULL,file_kind TEXT NOT NULL CHECK(file_kind IN ('jpeg','png','pdf')),
                    size_bytes INTEGER NOT NULL CHECK(size_bytes BETWEEN 1 AND 5242880),
                    page_count INTEGER NOT NULL CHECK(page_count BETWEEN 1 AND 10),
                    content_sha256 TEXT NOT NULL,uploaded_at_utc TEXT NOT NULL,document_bytes BLOB NOT NULL,
                    UNIQUE(owner_user_id,content_sha256), CHECK(length(document_bytes)=size_bytes)
                );
                CREATE TABLE medical_history(id INTEGER PRIMARY KEY, description TEXT);
                INSERT INTO medical_history VALUES(1,'Unchanged sample fixture');
                """).close()
        self.factory=lambda:Connection(self.db)
        self.store=repo.PrescriptionUploadStore(self.factory)

    def sql(self,sql,args=()):
        with closing(sqlite3.connect(self.db)) as con:
            con.execute("PRAGMA foreign_keys=ON").close()
            with con, closing(con.execute(sql,args)) as cur:
                return cur.fetchall()

    def document(self,suffix=b"test"):
        # Synthetic stand-in for a validated document, to isolate repository behavior.
        raw=b"fixture-"+suffix
        return svc.ValidatedDocument(raw,"png",1,hashlib.sha256(raw).hexdigest())


class StoreTests(Fixture):
    def test_owner_isolation_and_byte_integrity(self):
        doc=self.document()
        key=self.store.create_document(1,"Sample",doc,now=NOW)
        row,raw=self.store.get_document(1,key)
        self.assertEqual(raw,doc.data)
        self.assertEqual(row["file_kind"],"png")
        total,used,rows=self.store.list_documents(1)
        self.assertEqual((total,used),(1,doc.size_bytes))
        self.assertNotIn("document_bytes",rows[0])
        self.assertNotIn("content_sha256",rows[0])
        self.assertEqual(self.store.list_documents(2),(0,0,[]))
        for method in (self.store.get_metadata,self.store.get_document,self.store.delete_document):
            with self.assertRaises(repo.PrescriptionNotFound):
                method(2,key)
            with self.assertRaises(repo.PrescriptionNotFound):
                method(1,"../x")
        self.sql("UPDATE prescription_documents SET document_bytes=? WHERE document_id=?",
                 (b"x"*doc.size_bytes,key))
        with self.assertRaises(parent.FamilyStorageError):
            self.store.get_document(1,key)

    def test_duplicate_per_owner_and_quota(self):
        doc=self.document()
        self.store.create_document(1,"Sample",doc,now=NOW)
        with self.assertRaises(repo.PrescriptionDuplicate):
            self.store.create_document(1,"Different label",doc,now=NOW)
        self.store.create_document(2,"Sample",doc,now=NOW)
        with patch.object(repo,"MAX_DOCUMENTS",1):
            with self.assertRaises(repo.PrescriptionQuota):
                self.store.create_document(1,"Sample",self.document(b"other"),now=NOW)
        with patch.object(repo,"MAX_ACCOUNT_BYTES",doc.size_bytes+1):
            with self.assertRaises(repo.PrescriptionQuota):
                self.store.create_document(1,"Sample",self.document(b"other"),now=NOW)
        self.assertEqual(self.store.list_documents(1)[0],1)
        self.assertEqual(self.store.list_documents(2)[0],1)

    def test_delete_cascade_and_preserve_existing_records(self):
        doc=self.document()
        key=self.store.create_document(1,"Sample",doc,now=NOW)
        self.store.create_document(2,"Sample",doc,now=NOW)
        self.store.delete_document(1,key)
        self.assertEqual(self.store.list_documents(1),(0,0,[]))
        self.sql("DELETE FROM users WHERE id=2")
        self.assertEqual(self.sql("SELECT COUNT(*) FROM prescription_documents"),[(0,)])
        self.assertEqual(self.sql("SELECT description FROM medical_history"),[("Unchanged sample fixture",)])

    def test_atomic_failed_insert_and_forged_metadata(self):
        self.sql("CREATE TRIGGER reject_rx BEFORE INSERT ON prescription_documents BEGIN SELECT RAISE(ABORT,'fixture'); END")
        with self.assertRaises(parent.FamilyStorageError):
            self.store.create_document(1,"Sample",self.document(),now=NOW)
        self.assertEqual(self.store.list_documents(1),(0,0,[]))
        with self.assertRaises(svc.UploadValidationError):
            self.store.create_document(1,"Sample",svc.ValidatedDocument(b"bad","png",1,"0"*64))


HAS_JINJA=importlib.util.find_spec("jinja2") is not None
@unittest.skipUnless(HAS_JINJA,"Jinja2 required")
class TemplateTests(unittest.TestCase):
    def test_dashboard_states_no_source_preview(self):
        from jinja2 import Environment,ChoiceLoader,DictLoader,FileSystemLoader,select_autoescape
        env=Environment(loader=ChoiceLoader([DictLoader({"patient/base.html":
            "{% block extra_css %}{% endblock %}{% block content %}{% endblock %}{% block extra_js %}{% endblock %}"}),
            FileSystemLoader(str(ROOT/"app/templates"))]),autoescape=select_autoescape())
        env.globals.update(url_for=lambda endpoint,**kw:"/"+endpoint,csrf_token=lambda:"fixture")
        t=env.get_template("prescription/prescription_uploads.html")
        common=dict(error=None,max_documents=25,max_size=5242880,max_account="50 MiB",used="0 KiB",
                    used_pct=0,count=0,documents=[],full=False,form_error=None)
        s=t.render(**common)
        self.assertIn("No prescriptions stored yet",s)
        self.assertIn('enctype="multipart/form-data"',s)
        self.assertIn('name="csrf_token"',s)
        docs=[dict(document_id="a"*32,display_label="<script>unsafe</script>",file_type="PDF",
                   size="2 KiB",page_count=1,uploaded="Sample",reference="AAAAAAAA")]
        s=t.render(**dict(common,count=1,documents=docs))
        self.assertIn("&lt;script&gt;unsafe&lt;/script&gt;",s)
        self.assertNotIn("<script>unsafe",s)
        self.assertNotIn("<iframe",s)
        self.assertNotIn("document_bytes",s)
        self.assertIn("Confirm deletion",s)
        s=t.render(**dict(common,full=True))
        self.assertNotIn('id="rx-upload-form"',s)
        self.assertIn("Unable to continue",t.render(**dict(common,error="Fixture failure")))


HAS_FLASK=all(importlib.util.find_spec(m) is not None for m in ("flask","flask_login","flask_wtf"))
@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask, Flask-Login, Flask-WTF and Pillow required")
class RouteTests(Fixture):
    def setUp(self):
        super().setUp()
        from flask import Flask,abort
        from flask_login import LoginManager,UserMixin,current_user
        from flask_wtf import CSRFProtect
        from jinja2 import ChoiceLoader,DictLoader
        def role_required(role):
            def decorator(fn):
                @wraps(fn)
                def wrapped(*args,**kwargs):
                    if not current_user.is_authenticated or current_user.role!=role: abort(403)
                    return fn(*args,**kwargs)
                return wrapped
            return decorator
        utils=types.ModuleType(PKG+".utils");utils.__path__=[]
        sys.modules[utils.__name__]=utils
        dec=types.ModuleType(PKG+".utils.decorators");dec.role_required=role_required
        sys.modules[dec.__name__]=dec
        self.route=importlib.import_module(PKG+".routes.prescription_upload_routes")
        app=Flask(__name__,template_folder=str(ROOT/"app/templates"))
        app.config.update(TESTING=True,SECRET_KEY="fixture-only-key")
        self.route.configure_prescription_upload_limits(app)
        CSRFProtect(app)
        lm=LoginManager(app);lm.session_protection=None
        class User(UserMixin):
            def __init__(self,uid):
                self.id=str(uid);self.role="doctor" if self.id=="3" else "patient"
        @lm.user_loader
        def load(uid): return User(uid) if uid in {"1","2","3"} else None
        app.jinja_loader=ChoiceLoader([DictLoader({"patient/base.html":"{% block content %}{% endblock %}"}),app.jinja_loader])
        app.extensions["arogya_family_health"]=parent.FamilyProfileStore(self.factory)
        self.route.init_prescription_uploads(app)
        self.app,self.client=app,app.test_client()
        self.url="/patient/prescriptions/"

    def login(self,uid=1):
        with self.client.session_transaction() as session:
            session.clear()
            session["_user_id"]=str(uid)
            session["_fresh"]=True

    def token(self):
        r=self.client.get(self.url)
        self.assertEqual(r.status_code,200)
        return re.search(r'name="csrf_token" value="([^"]+)"',r.get_data(as_text=True)).group(1)

    def upload(self,**extra):
        values=dict(csrf_token=self.token(),label="Sample upload",consent="yes",document=(io.BytesIO(png()),"sample.PNG"))
        values.update(extra)
        return self.client.post(self.url+"upload",data=values,content_type="multipart/form-data")

    def test_auth_and_initialization(self):
        self.assertEqual(self.client.get(self.url).status_code,401)
        self.login(3)
        self.assertEqual(self.client.get(self.url).status_code,403)
        with self.assertRaises(RuntimeError):
            self.route.init_prescription_uploads(self.app)
        with self.assertRaises(RuntimeError):
            self.route.configure_prescription_upload_limits(self.app)

    def test_csrf_consent_and_type_validation(self):
        self.login()
        self.assertEqual(self.upload(csrf_token="invalid").status_code,400)
        self.assertEqual(self.upload(consent="no").status_code,400)
        self.assertEqual(self.upload(document=(io.BytesIO(png()),"fake.pdf")).status_code,400)
        self.assertEqual(self.upload(owner_user_id="2").status_code,400)
        self.assertEqual(self.store.list_documents(1)[0],0)

    def test_upload_duplicate_download_delete_and_ownership(self):
        self.login()
        self.assertEqual(self.upload().status_code,303)
        self.assertEqual(self.upload().status_code,409)
        key=self.store.list_documents(1)[2][0]["document_id"]
        response=self.client.get(self.url+key+"/download")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.data,png())
        self.assertIn("attachment",response.headers["Content-Disposition"])
        self.assertIn("application/octet-stream",response.headers["Content-Type"])
        self.assertIn("no-store",response.headers["Cache-Control"])
        self.login(2)
        self.assertEqual(self.client.get(self.url+key+"/download").status_code,404)
        self.assertEqual(self.client.post(self.url+key+"/delete",data=dict(csrf_token=self.token(),confirm_delete="yes")).status_code,404)
        self.login()
        self.assertEqual(self.client.get(self.url+key+"/delete").status_code,405)
        self.assertEqual(self.client.post(self.url+key+"/delete",data=dict(csrf_token=self.token(),confirm_delete="no")).status_code,400)
        self.assertEqual(self.client.post(self.url+key+"/delete",data=dict(csrf_token=self.token(),confirm_delete="yes")).status_code,303)
        self.assertEqual(self.store.list_documents(1),(0,0,[]))

    def test_early_body_limit_and_wrong_content_type(self):
        self.login()
        response=self.client.post(self.url+"upload",data=b"x"*(svc.MAX_UPLOAD_BODY_BYTES+1),
                                   content_type="multipart/form-data; boundary=fixture")
        # Must be rejected before CSRF attempts to read a missing token.
        self.assertEqual(response.status_code,413)
        self.assertEqual(self.client.post(self.url+"upload",data={"csrf_token":self.token()}).status_code,415)
        self.assertEqual(self.store.list_documents(1)[0],0)
