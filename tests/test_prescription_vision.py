"""Visual transcription tests using synthetic fixtures and a mocked cloud provider."""
import base64
from datetime import timedelta
import importlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import re

from test_prescription_uploads import Fixture as UploadFixture, RouteTests as UploadRoutes
from test_prescription_uploads import PKG, NOW, HAS_PIL, HAS_PDF, HAS_FLASK, png, pdf_bytes
from test_prescription_ocr import init_sql
upload = importlib.import_module(PKG+".services.prescription_upload_service")
svc = importlib.import_module(PKG+".services.prescription_vision_service")
repo = importlib.import_module(PKG+".models.prescription_vision")
parent = importlib.import_module(PKG+".models.prescription_upload")


def vision_sql(fixture):
    fixture.sql("""CREATE TABLE prescription_vision_results(
        document_id TEXT REFERENCES prescription_documents(document_id) ON DELETE CASCADE,
        page_number INTEGER NOT NULL,source_sha256 TEXT NOT NULL,preview_digest TEXT NOT NULL,
        job_token TEXT NOT NULL,model_name TEXT NOT NULL,consent_version TEXT NOT NULL,
        status TEXT NOT NULL,consented_at_utc TEXT NOT NULL,finished_at_utc TEXT,error_code TEXT,
        transcript TEXT,PRIMARY KEY(document_id,page_number))""")


class ServiceTests(unittest.TestCase):
    def test_strict_response(self):
        self.assertEqual(svc.decode_response('{"transcript":"Line 1\\n[unreadable]"}'),"Line 1\n[unreadable]")
        self.assertEqual(svc.decode_response('{"transcript":""}'),"")
        for raw in ('{"transcript":"ok","extra":1}', '{"transcript":"x","transcript":"y"}',
                    '{"transcript":null}', '{"transcript":4}', '{"transcript":"x\\u202ey"}',
                    '{"transcript":"'+("a"*8001)+'"}', '[]', 'not JSON'):
            with self.subTest(raw=raw[:100]), self.assertRaises(svc.VisionError):
                svc.decode_response(raw)

    def test_digest_binding(self):
        ref = svc.digest(b"image","a"*64,1)
        self.assertEqual(ref,svc.digest(b"image","a"*64,1))
        for args in ((b"other","a"*64,1),(b"image","b"*64,1),(b"image","a"*64,2)):
            self.assertNotEqual(ref,svc.digest(*args))
        self.assertNotEqual(ref,svc.digest(b"image","a"*64,1,"other"))

    def test_line_comparison(self):
        a,b="Name\nDEMO A\n0.5 units","Name\nDEMO B\n5 units"
        d=svc.compare(a,b)
        self.assertEqual(d["matching_lines"],1)
        self.assertEqual(d["changed_blocks"],1)
        self.assertIn("0.5 units",d["blocks"][-1]["local"])
        self.assertIn("5 units",d["blocks"][-1]["visual"])
        self.assertIsNone(svc.compare(None,b))
        self.assertTrue(svc.review_suggested(None))

    def test_mock_provider_exact_image_only(self):
        client=Mock()
        client.chat.completions.create.return_value=SimpleNamespace(choices=[
            SimpleNamespace(finish_reason="stop",message=SimpleNamespace(content='{"transcript":"[unreadable]"}'))])
        engine=svc.PrescriptionVisionEngine(client)
        image=b"\xff\xd8test"
        self.assertEqual(engine.run(image),"[unreadable]")
        kwargs=client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs["model"],svc.MODEL)
        url=kwargs["messages"][1]["content"][1]["image_url"]["url"]
        self.assertEqual(base64.b64decode(url.split(",",1)[1]),image)
        self.assertEqual(kwargs["response_format"],{"type":"json_object"})
        client.chat.completions.create.return_value.choices[0].finish_reason="length"
        with self.assertRaises(svc.VisionError): engine.run(image)
        err=RuntimeError("private provider body")
        err.status_code=429
        client.chat.completions.create.side_effect=err
        with self.assertRaisesRegex(svc.VisionError,"^rate_limited$"): engine.run(image)

    @unittest.skipUnless(HAS_PIL,"Pillow required")
    def test_image_preview(self):
        from PIL import Image
        data=png()
        doc=upload.validate_document("sample.png",io.BytesIO(data))
        row=dict(file_kind="png",content_sha256=doc.sha256,page_count=1)
        first=svc.render_preview(row,data,1)
        self.assertEqual(first,svc.render_preview(row,data,1))
        with Image.open(io.BytesIO(first)) as im:
            self.assertEqual(im.format,"JPEG")
            self.assertNotIn("exif",im.info)
            self.assertLessEqual(max(im.size),svc.MAX_SIDE)
        with self.assertRaises(ValueError): svc.render_preview(row,data,2)

    @unittest.skipUnless(HAS_PIL and HAS_PDF,"Pillow and PyMuPDF required")
    def test_pdf_preview(self):
        data=pdf_bytes(2)
        doc=upload.validate_document("sample.pdf",io.BytesIO(data))
        row=dict(file_kind="pdf",content_sha256=doc.sha256,page_count=2)
        self.assertTrue(svc.render_preview(row,data,2).startswith(b"\xff\xd8"))
        row["content_sha256"]="e"*64
        with self.assertRaises(ValueError): svc.render_preview(row,data,1)


class StoreTests(UploadFixture):
    def setUp(self):
        super().setUp()
        init_sql(self)
        vision_sql(self)
        self.vision=repo.PrescriptionVisionStore(self.factory)
        self.doc=self.document()
        self.key=self.store.create_document(1,"Sample",self.doc,now=NOW)

    def claim(self,now=NOW):
        return self.vision.claim_vision(1,self.key,1,self.doc.sha256,"d"*64,svc.MODEL,now=now)

    def test_lifecycle_and_ownership(self):
        token=self.claim()
        self.assertTrue(self.vision.get_vision(1,self.key,1,now=NOW)["active"])
        for action in (lambda:self.vision.get_vision(2,self.key,1),
                       lambda:self.vision.delete_vision(2,self.key,1),
                       lambda:self.vision.claim_vision(2,self.key,1,self.doc.sha256,"d"*64,svc.MODEL)):
            with self.assertRaises(parent.PrescriptionNotFound): action()
        self.assertEqual(self.vision.finish_vision(1,self.key,1,token,transcript="[unreadable]",now=NOW),"draft")
        self.assertEqual(self.vision.get_vision(1,self.key,1,now=NOW)["transcript"],"[unreadable]")
        self.assertIsNone(self.vision.get_result(1,self.key))
        self.vision.delete_vision(1,self.key,1)
        self.assertIsNone(self.vision.get_vision(1,self.key,1))
        self.assertEqual(self.store.get_document(1,self.key)[1],self.doc.data)

    def test_expiry_retry_and_no_resurrection(self):
        old=self.claim()
        with self.assertRaises(repo.VisionConflict): self.claim()
        later=NOW+timedelta(seconds=svc.LEASE_SECONDS+1)
        newest=self.claim(later)
        with self.assertRaises(repo.VisionConflict):
            self.vision.finish_vision(1,self.key,1,old,transcript="old",now=later)
        self.vision.delete_vision(1,self.key,1)
        with self.assertRaises(repo.VisionConflict):
            self.vision.finish_vision(1,self.key,1,newest,transcript="deleted",now=later)

    def test_failure_and_cascade(self):
        token=self.claim()
        self.vision.finish_vision(1,self.key,1,token,error="rate_limited",now=NOW)
        row=self.vision.get_vision(1,self.key,1,now=NOW)
        self.assertEqual(row["error"],"rate_limited")
        self.assertIsNone(row["transcript"])
        self.store.delete_document(1,self.key)
        self.assertEqual(self.sql("SELECT * FROM prescription_vision_results"),[])


@unittest.skipUnless(HAS_FLASK and HAS_PIL,"Flask, Flask-WTF, Flask-Login, Pillow required")
class RouteTests(UploadRoutes):
    # Extend the existing authenticated Flask fixture.
    def setUp(self):
        super().setUp()
        init_sql(self)
        vision_sql(self)
        from types import SimpleNamespace
        self.ocr=importlib.import_module(PKG+".routes.prescription_ocr_routes")
        self.ocr.init_prescription_ocr(self.app,engine=SimpleNamespace(available=True))
        self.routes=importlib.import_module(PKG+".routes.prescription_vision_routes")
        self.engine=Mock(model=svc.MODEL)
        self.engine.run.return_value="<script>not HTML</script>"
        self.routes.init_prescription_vision(self.app,engine=self.engine)

    def create_fixture(self):
        self.login()
        doc=upload.validate_document("sample.png",io.BytesIO(png()))
        self.key=self.store.create_document(1,"Sample",doc,now=NOW)
        self.path=self.url+self.key+"/vision/1/"

    def form(self):
        page=self.client.get(self.path)
        self.assertEqual(page.status_code,200)
        digest=re.search(r'name="preview_digest" value="([^"]+)"',page.get_data(as_text=True)).group(1)
        return dict(csrf_token=self.token(),preview_digest=digest,permission="yes",external_consent="yes")

    def test_csrf_consent_preview_and_save(self):
        self.create_fixture()
        f=self.form()
        p=self.client.get(self.path+"preview",query_string={"digest":f["preview_digest"]})
        self.assertEqual(p.status_code,200)
        image=p.data
        self.assertIn("no-store",p.headers["Cache-Control"])
        self.assertEqual(self.client.post(self.path+"transcribe",data=dict(f,permission="no")).status_code,400)
        self.assertEqual(self.client.post(self.path+"transcribe",data=dict(f,preview_digest="0"*64)).status_code,409)
        self.assertEqual(self.client.post(self.path+"transcribe",data=dict(f,csrf_token="no")).status_code,400)
        self.engine.run.assert_not_called()
        self.assertEqual(self.client.post(self.path+"transcribe",data=f).status_code,303)
        self.engine.run.assert_called_once_with(image)
        html=self.client.get(self.path).get_data(as_text=True)
        self.assertIn("&lt;script&gt;not HTML&lt;/script&gt;",html)
        self.assertNotIn("<script>not HTML</script>",html)
        self.assertEqual(self.client.post(self.path+"delete",data={"csrf_token":self.token(),"confirm_delete":"yes"}).status_code,303)

    def test_cross_account_and_role(self):
        self.create_fixture()
        self.login(2)
        self.assertEqual(self.client.get(self.path).status_code,404)
        self.assertEqual(self.client.get(self.path+"preview").status_code,404)
        self.login(3)
        self.assertEqual(self.client.get(self.path).status_code,403)
        self.engine.run.assert_not_called()


del UploadRoutes

if __name__ == "__main__":
    unittest.main()
