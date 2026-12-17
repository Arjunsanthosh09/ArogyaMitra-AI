"""Offline unit/integration tests with invented medical-document fixtures only.

Run: python -m unittest discover -s tests -p test_medical_dataset_inspection.py
No real documents, patient records, model, database, network or deployment.
"""
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import pymupdf
from defusedxml.common import EntitiesForbidden

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("phase18_inspector",ROOT/"rag/inspect_medical_datasets.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

TEXT="A long fictional summary with no medical advice. " * 5

def topic(tid,title,alias="",language="English",url=None,summary=TEXT):
    url=url or f"https://medlineplus.gov/toy{tid}.html"
    return f'<health-topic id="{tid}" title="{title}" language="{language}" url="{url}"><also-called>{alias}</also-called><full-summary><p>{summary}</p></full-summary></health-topic>'

def xml(items, date="12/10/2026 10:12:00", total=None):
    return (f'<?xml version="1.0"?><!DOCTYPE health-topics SYSTEM "https://medlineplus.gov/xml/mplus_topics_2012-06-01.dtd"><health-topics total="{len(items) if total is None else total}" date-generated="{date}">'+''.join(items)+"</health-topics>").encode()

def snapshot(src,data):
    return dict(m.read_medline(data),source=src,xml_sha256=__import__("hashlib").sha256(data).hexdigest())

class Tests(unittest.TestCase):
    def test_normalization_preserves_qualifiers(self):
        self.assertEqual(m.norm("  Toy  ACUTE "), "toy acute")
        self.assertNotEqual(m.norm("Acute toy"),m.norm("Chronic toy"))
        self.assertNotEqual(m.norm("Toy (initial infection)"),m.norm("Toy"))

    def test_xml_language_and_summary(self):
        doc=m.read_medline(xml([topic("1","Toy One","Alias One"),topic("2","Spanish toy",language="Spanish")]))
        self.assertTrue(doc["valid_snapshot"])
        self.assertEqual(doc["counts"]["observed"],2)
        self.assertEqual(len(doc["topics"]),1)
        self.assertGreater(doc["topics"][0]["summary_characters"],80)
        self.assertEqual(doc["topics"][0]["aliases"],["Alias One"])

    def test_escaped_html(self):
        doc=m.read_medline(xml([topic("1","Toy One",summary="&lt;h2&gt;Heading&lt;/h2&gt; "+TEXT)]))
        self.assertTrue(doc["topics"][0]["eligible_for_mapping_review"])

    def test_xml_entity_block(self):
        evil=b'<!DOCTYPE health-topics [<!ENTITY x SYSTEM "file:///etc/passwd">]><health-topics total="1">&x;</health-topics>'
        with self.assertRaises(EntitiesForbidden):m.read_medline(evil)

    def test_invalid_xml_group(self):
        with self.assertRaises(ValueError):m.read_medline(b"<health-topic-groups/>")

    def test_count_mismatch_and_duplicate_ids(self):
        bad=m.read_medline(xml([topic("1","Toy One"),topic("1","Toy Two")],total=3))
        self.assertFalse(bad["valid_snapshot"])
        self.assertIn("declared_topic_count_missing_or_mismatch",bad["issues"])
        self.assertIn("duplicate_english_topic_ids",bad["issues"])
        self.assertFalse(bad["topics"][0]["eligible_for_mapping_review"])

    def test_bad_url_and_short_summary(self):
        doc=m.read_medline(xml([topic("1","Toy One",url="https://medlineplus.gov.evil.test/a",summary="Short")]))
        self.assertFalse(doc["topics"][0]["eligible_for_mapping_review"])
        self.assertFalse(m.valid_url("https://medlineplus.gov@evil.test/a"))
        self.assertFalse(m.valid_url("https://medlineplus.gov/spanish/a.html"))

    def test_latest_and_duplicate_snapshot(self):
        a=xml([topic("1","Toy One")],date="12/09/2026 00:00:00")
        b=xml([topic("1","Toy Two")],date="12/10/2026 00:00:00")
        s,reason=m.choose_snapshot([snapshot("old",a),snapshot("new",b),snapshot("copy",b)])
        self.assertEqual(s["xml_sha256"],snapshot("new",b)["xml_sha256"])
        self.assertEqual(reason,"latest_declared_generation_date")

    def test_ambiguous_snapshot_fail_closed(self):
        a=snapshot("a",xml([topic("1","Toy One")]))
        b=snapshot("b",xml([topic("1","Toy Two")]))
        self.assertEqual(m.choose_snapshot([a,b]),(None,"conflicting_latest_snapshots"))
        self.assertEqual(m.choose_snapshot([a,b],"b")[0]["source"],"b")
        self.assertEqual(m.choose_snapshot([a,b],"unknown")[0],None)

    def test_exact_alias_fuzzy_separation(self):
        doc=m.read_medline(xml([topic("1","Toy condition","Toy alias"),topic("2","Toy chronic problem")]))
        names=[{"condition":s} for s in ("Toy condition","Toy alias","Toy acute problem","zzzzzzzz")]
        res=m.map_conditions(names,doc["topics"])
        self.assertEqual(res[0]["candidates"][0]["method"],"exact_title")
        self.assertEqual(res[1]["candidates"][0]["method"],"exact_medlineplus_alias")
        self.assertEqual(res[2]["mapping_status"],"lexical_suggestions_review")
        self.assertEqual(res[3]["mapping_status"],"no_candidate_found")
        self.assertFalse(any(r["approved"] for r in res))

    def test_ambiguous_exact_not_auto_approved(self):
        doc=m.read_medline(xml([topic("1","Toy name"),topic("2","Toy other","Toy name")]))
        row=m.map_conditions([{"condition":"Toy name"}],doc["topics"])[0]
        self.assertEqual(row["mapping_status"],"ambiguous_exact_candidates")
        self.assertEqual(len(row["candidates"]),2)
        self.assertFalse(row["approved"])

    def test_zip_paths_not_extracted(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"bundle.zip"
            with zipfile.ZipFile(p,"w") as z:z.writestr("../outside.xml",xml([topic("1","Toy")]))
            items=list(m.xml_items(p))
            self.assertEqual(items[0][0],"../outside.xml")
            self.assertFalse((Path(d).parent/"outside.xml").exists())

    def test_csv_formula_injection_guard(self):
        self.assertEqual(m.safe_csv_cell(" =1+1"),"' =1+1")
        self.assertEqual(m.safe_csv_cell("Normal"),"Normal")

    def test_manifest_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for folder in ("datasets/ddxplus","datasets/medlineplus","datasets/icmr","datasets/who","trained_models/runtime"):
                (root/folder).mkdir(parents=True)
            names=["Toy condition","Toy alias","Unmapped"]+[f"Fixture condition {i}" for i in range(46)]
            (root/"datasets/ddxplus/release_conditions.json").write_text(json.dumps(
                {n:{"condition_name":n,"cond-name-eng":n,"icd10-id":"Z00"} for n in names}))
            mf=root/"trained_models/runtime/prediction_manifest.json"
            mf.write_text(json.dumps({"disease_names":names}))
            p=root/"datasets/medlineplus/topics.xml"
            p.write_bytes(xml([topic("1","Toy condition","Toy alias")]))
            with zipfile.ZipFile(p.with_suffix(".zip"),"w") as z:z.writestr("topics.xml",p.read_bytes())
            doc=pymupdf.open();page=doc.new_page()
            page.insert_textbox(pymupdf.Rect(50,50,550,700),"Toy condition. "+TEXT)
            doc.new_page()
            doc.save(root/"datasets/icmr/toy.pdf");doc.close()
            (root/"datasets/who/bad.pdf").write_text("Not a PDF")
            out=root/"reports/medical_dataset_inspection"
            summary=m.scan(root,out)
            self.assertEqual(summary["condition_count"],49)
            self.assertTrue(summary["locked_manifest_classes_verified"])
            self.assertEqual(summary["english_topics"],1)
            self.assertEqual(summary["approved_condition_mappings"],0)
            self.assertEqual(summary["pdf_page_status_counts"]["no_extractable_text"],1)
            self.assertEqual(summary["pdf_literal_mention_count"],1)
            self.assertFalse(summary["patient_care_content_approved"])
            self.assertEqual(len(list(out.glob("*"))),7)
            self.assertNotIn(TEXT,(out/"mapping_review_queue.json").read_text())
            mf.write_text(json.dumps({"disease_names":names[:-1]+["Wrong"]}))
            with self.assertRaises(ValueError):m.load_conditions(root)

if __name__=="__main__":unittest.main()
