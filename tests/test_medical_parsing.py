"""Phase 18.2 tests on fictional local documents, no patient data or model."""
from __future__ import annotations
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import pymupdf

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from rag import inspect_medical_datasets as inspect
from rag.document_loader import load_inputs,checked_path,CorpusError
from rag.medical_text_cleaner import clean_text,summary_text,quality
from rag.xml_parser import parse_xml
from rag.ocr_service import OCRService
from rag.prepare_medical_corpus import build,mark_duplicates

TEXT="Fictional test content only. This sentence is not medical advice. "*5
def topic(tid,title,body,lang="English",url=None):
    url=url or f"https://medlineplus.gov/fixture{tid}.html"
    return f'<health-topic id="{tid}" title="{title}" language="{lang}" url="{url}"><full-summary>{body}</full-summary></health-topic>'

def fixture(root):
    for f in ("datasets/ddxplus","datasets/medlineplus","datasets/icmr","datasets/who","trained_models/runtime"):
        (root/f).mkdir(parents=True)
    names=[f"Fixture condition {n}" for n in range(49)]
    (root/"datasets/ddxplus/release_conditions.json").write_text(json.dumps({n:{"condition_name":n,"cond-name-eng":n} for n in names}))
    (root/"trained_models/runtime/prediction_manifest.json").write_text(json.dumps({"disease_names":names}))
    articles=[topic("1",names[0],"<h2>Fictional section</h2><p>"+TEXT+"</p>"),
              topic("2",names[1],"<p>"+TEXT+"</p>"),
              topic("3","Short","<p>Small</p>"),
              topic("4","Table","<table><tr><td>"+TEXT+"</td></tr></table>"),
              topic("5","Spanish","<p>"+TEXT+"</p>","Spanish")]
    data=('<?xml version="1.0"?><!DOCTYPE health-topics SYSTEM "https://medlineplus.gov/xml/mplus_topics_2012-06-01.dtd">'
          +f'<health-topics total="{len(articles)}" date-generated="12/10/2026 10:00:00">'
          +"".join(articles)+"</health-topics>").encode()
    with zipfile.ZipFile(root/"datasets/medlineplus/topics.zip","w") as z:z.writestr("topics.xml",data)
    for src in ("icmr","who"):
        doc=pymupdf.open()
        p=doc.new_page();p.insert_textbox(pymupdf.Rect(40,40,550,700),TEXT)
        if src=="icmr":doc.new_page()
        doc.save(root/f"datasets/{src}/fixture.pdf");doc.close()
    inspect.scan(root,root/"reports/medical_dataset_inspection")

def read_jsonl(root,manifest,name):
    path=root/"datasets/processed/medical_knowledge"/manifest["files"][name]["path"]
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();fixture(self.root)

    def test_conservative_cleaning(self):
        text="  Do not alter – signs.  ≤ 5 ± 2 mg/m²\r\n  Keep NOT.\n"
        out=clean_text(text)
        self.assertIn("≤ 5 ± 2 mg/m²",out)
        self.assertIn("Keep NOT.",out)
        self.assertNotIn("\r",out)
        self.assertIn("control_character",quality("a\x00b"))

    def test_xml_markup_preservation(self):
        elem=ET.fromstring("<full-summary><h2>Example</h2><p>Limit &lt; 5 and &gt; 2. Do <b>not</b> change.</p><ul><li>One</li><li>Two</li></ul></full-summary>")
        text,headings,issues=summary_text(elem)
        self.assertIn("Limit < 5 and > 2. Do not change.",text)
        self.assertIn("• One\n\n• Two",text);self.assertEqual(headings,["Example"]);self.assertEqual(issues,[])

    def test_escaped_html_and_hidden_markup(self):
        e=ET.fromstring("<full-summary>&lt;p&gt;Do not change &amp;lt; 5.&lt;/p&gt;&lt;script&gt;hidden&lt;/script&gt;</full-summary>")
        text,_,issues=summary_text(e)
        self.assertIn("Do not change < 5.",text);self.assertNotIn("hidden",text)
        self.assertIn("non_summary_markup_removed",issues)

    def test_verified_zipped_snapshot(self):
        i=load_inputs(self.root)
        self.assertEqual(len(i["conditions"]),49)
        self.assertEqual(len(i["all_topics"]),4)
        self.assertEqual(len(i["eligible_topics"]),3)
        self.assertEqual(i["selected"]["member"],"topics.xml")

    def test_path_escape_blocked(self):
        for path in ("../fixture.pdf","datasets/icmr/../../x.pdf","C:/x.pdf","datasets/who/x.pdf"):
            with self.subTest(path=path),self.assertRaises(CorpusError):checked_path(self.root,"icmr",path)

    def test_file_change_rejected(self):
        p=self.root/"datasets/medlineplus/topics.zip";p.write_bytes(p.read_bytes()+b"changed")
        with self.assertRaisesRegex(CorpusError,"Source changed"):load_inputs(self.root)

    def test_new_file_rejected(self):
        (self.root/"datasets/who/new.pdf").write_bytes(b"not PDF")
        with self.assertRaisesRegex(CorpusError,"inventory changed"):load_inputs(self.root)

    def test_changed_manifest_rejected(self):
        p=self.root/"trained_models/runtime/prediction_manifest.json"
        data=json.loads(p.read_text());data["disease_names"][0]="Wrong";p.write_text(json.dumps(data))
        with self.assertRaises(ValueError):load_inputs(self.root)

    def test_queue_auto_approval_rejected(self):
        p=self.root/"reports/medical_dataset_inspection/mapping_review_queue.json"
        d=json.loads(p.read_text());d["conditions"][0]["approved"]=True;p.write_text(json.dumps(d))
        with self.assertRaisesRegex(CorpusError,"Mapping queue"):load_inputs(self.root)

    def test_page_audit_tampering_rejected(self):
        p=self.root/"reports/medical_dataset_inspection/pdf_page_audit.csv"
        text=p.read_text(encoding="utf-8-sig").replace("no_extractable_text","text_present_unverified")
        p.write_text(text,encoding="utf-8-sig")
        with self.assertRaisesRegex(CorpusError,"PDF audit counts mismatch"):load_inputs(self.root)

    def test_ocr_unavailable_has_no_text(self):
        o=OCRService(True,tessdata=self.root/"missing_language_data")
        self.assertIsNotNone(o.problem)
        self.assertEqual(o.read(None),(None,"ocr_language_data_unavailable"))

    def test_xml_quarantine_and_original_metadata(self):
        accepted,review=parse_xml(load_inputs(self.root))
        self.assertEqual(len(accepted),2);self.assertEqual(len(review),2)
        self.assertEqual({r["status"] for r in review},{"inspection_excluded","extraction_review_required"})
        self.assertEqual(accepted[0]["topic_id"],"1")
        self.assertFalse(accepted[0]["approved_for_patient_use"])
        self.assertIn("MedlinePlus",accepted[0]["source_attribution"])

    def test_duplicate_marking_not_merging(self):
        rows=[{"source":"x","document_id":"1","sha":"a"},{"source":"x","document_id":"2","sha":"a"},
              {"source":"y","document_id":"3","sha":"a"}]
        self.assertEqual(mark_duplicates(rows,"sha"),1);self.assertEqual(rows[1]["duplicate_of"],"1")
        self.assertIsNone(rows[2]["duplicate_of"]);self.assertEqual(len(rows),3)

    def test_ocr_disabled_and_budget(self):
        o=OCRService(False);self.assertEqual(o.read(None),(None,"ocr_disabled"))
        with self.assertRaises(ValueError):OCRService(False,max_pages=999)

    def test_default_metadata_only_and_manifest(self):
        s,m=build(self.root)
        self.assertEqual(s["medlineplus_documents"],2);self.assertEqual(s["pdf_pages_processed"],3)
        self.assertEqual(s["pdf_extraction_review_pages"],1)
        self.assertEqual(s["approved_patient_care_documents"],0)
        self.assertEqual(s["guideline_index_eligible_pages"],0)
        self.assertFalse(s["guideline_text_retained"])
        pdf=read_jsonl(self.root,m,"icmr_documents.jsonl")
        self.assertEqual(len(pdf),2)
        self.assertNotIn("native_text",pdf[0]);self.assertNotIn("ocr_text",pdf[0])
        self.assertFalse(pdf[0]["eligible_for_research_index"])
        self.assertEqual(pdf[1]["ocr_status"],"ocr_disabled")
        for entry in m["files"].values():
            path=self.root/"datasets/processed/medical_knowledge"/entry["path"]
            self.assertEqual(inspect.digest(path),entry["sha256"])
        current=json.loads((self.root/"datasets/processed/medical_knowledge/corpus_manifest.json").read_text())
        self.assertEqual(current,m)

    def test_opt_in_private_pdf_text_unapproved(self):
        _,m=build(self.root,retain_text=True)
        pdf=read_jsonl(self.root,m,"who_documents.jsonl")
        self.assertIn("Fictional test content",pdf[0]["native_text"])
        self.assertIsNone(pdf[0]["ocr_text"])
        self.assertFalse(pdf[0]["eligible_for_research_index"])
        self.assertFalse(pdf[0]["approved_for_patient_use"])

    def test_immutable_builds_and_failed_build_pointer(self):
        _,m1=build(self.root);_,m2=build(self.root)
        self.assertNotEqual(m1["build_id"],m2["build_id"])
        pointer=self.root/"datasets/processed/medical_knowledge/corpus_manifest.json"
        saved=pointer.read_bytes()
        (self.root/"datasets/who/new.pdf").write_bytes(b"changed")
        with self.assertRaises(CorpusError):build(self.root)
        self.assertEqual(pointer.read_bytes(),saved)
        self.assertTrue((self.root/"datasets/processed/medical_knowledge"/m1["files"]["medlineplus_documents.jsonl"]["path"]).is_file())

    def test_actual_optional_ocr(self):
        o=OCRService(True,max_pages=1,dpi=200)
        if o.problem:self.skipTest(o.problem)
        doc=pymupdf.open();p=doc.new_page()
        p.insert_textbox(pymupdf.Rect(35,35,540,650),TEXT,fontsize=15)
        pix=p.get_pixmap(dpi=150)
        scanned=pymupdf.open();page=scanned.new_page(width=p.rect.width,height=p.rect.height)
        page.insert_image(page.rect,pixmap=pix)
        text,status=o.read(page)
        self.assertEqual(status,"ocr_text_unverified")
        self.assertIn("Fictional",text)
        self.assertEqual(o.read(page),(None,"ocr_budget_exhausted"))
        doc.close();scanned.close()

if __name__=="__main__":unittest.main()
