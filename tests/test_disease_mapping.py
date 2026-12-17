"""Offline tests using fictional topic records and the earlier Phase 18.2 fixture."""
import csv
import json
import sys
import tempfile
import unittest
import zipfile
import pymupdf
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.condition_mapper import load_terminology, map_conditions, lexical_score
from rag.corpus_loader import load_verified_corpus
from rag.build_disease_mapping import build, apply_reviews, review_rows, COLUMNS
from rag.document_loader import CorpusError
from rag.prepare_medical_corpus import build as build_corpus
from rag.inspect_medical_datasets import digest
from rag import inspect_medical_datasets as inspect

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



TERMS = ROOT / "datasets/custom/medical_terminology.json"


def doc(title, aliases=(), n=1, source="medlineplus"):
    return dict(document_id=f"medlineplus:{n}", title=title, aliases=list(aliases),
                url=f"https://medlineplus.gov/fixture{n}.html", source=source,
                eligible_for_research_index=True, approved_for_patient_use=False,
                text_sha256="a" * 64)


class MappingTests(unittest.TestCase):
    def setUp(self):
        raw = json.loads(TERMS.read_text(encoding="utf-8"))
        self.terms = load_terminology(TERMS, raw["condition_rules"])
        self.assertEqual(len(self.terms["condition_rules"]), 49)

    def match(self, name, docs):
        return map_conditions([name], docs, self.terms,
            corpus_build_id="fixture", terminology_sha256=digest(TERMS))[0]

    def test_exact_is_review_only(self):
        r = self.match("Anemia", [doc("Anemia")])
        self.assertEqual(r["status"], "specific_candidate_review")
        self.assertFalse(r["candidates"][0]["approved_for_patient_use"])
        self.assertFalse(r["candidates"][0]["clinical_equivalence_verified"])

    def test_abbreviation_expansion(self):
        r = self.match("PSVT", [doc("Paroxysmal supraventricular tachycardia"), doc("Arrhythmia", n=2)])
        self.assertEqual((r["specific_candidates"], r["context_candidates"]), (1, 1))

    def test_misspelling(self):
        r = self.match("Larygospasm", [doc("Laryngospasm")])
        self.assertEqual(r["specific_candidates"], 1)

    def test_subtype_not_general(self):
        r = self.match("Acute rhinosinusitis", [doc("Sinusitis")])
        self.assertEqual(r["specific_candidates"], 0)
        self.assertEqual(r["context_candidates"], 1)

    def test_broad_alias_conflict_downgrade(self):
        r = self.match("PSVT", [doc("Arrhythmia", ("PSVT",))])
        self.assertEqual(r["context_candidates"], 1)

    def test_neoplasm_not_cancer_equivalence(self):
        r = self.match("Pancreatic neoplasm", [doc("Pancreatic Cancer", ("Pancreatic neoplasm",))])
        self.assertEqual(r["context_candidates"], 1)
        self.assertEqual(r["specific_candidates"], 0)

    def test_compound_label_context_only(self):
        name = "Possible NSTEMI / STEMI"
        r = self.match(name, [doc(name)])
        self.assertEqual(r["context_candidates"], 1)

    def test_conflicting_qualifiers(self):
        self.assertEqual(lexical_score("Acute rhinosinusitis", "Chronic rhinosinusitis"), 0)
        self.assertEqual(lexical_score("Stable angina", "Unstable angina"), 0)

    def test_lexical_not_specific(self):
        r = self.match("Anemia", [doc("Anemia anemia")])
        self.assertEqual(r["specific_candidates"], 0)
        self.assertEqual(r["lexical_candidates"], 1)

    def test_no_forced_match(self):
        self.assertEqual(self.match("Anemia", [doc("zzzzzzzzz")])["status"], "unmatched")

    def test_ambiguous_topics(self):
        r = self.match("Anemia", [doc("Anemia"), doc("Other topic", ("Anemia","Anemia"), n=2)])
        self.assertEqual(r["status"], "multiple_specific_candidates_review")
        self.assertEqual(len(r["candidates"]), 2)

    def test_pdf_rejected(self):
        with self.assertRaises(CorpusError):
            self.match("Anemia", [doc("Anemia", source="icmr")])

    def test_stable_fingerprint(self):
        d = [doc("Anemia", ("Anemia",))]
        self.assertEqual(self.match("Anemia", d), self.match("Anemia", d))

    def test_review_validation(self):
        results = [self.match("PSVT", [doc("Arrhythmia")])]
        rows = review_rows(results, "fixture", digest(TERMS))
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp) / "review.csv"
            def save(decision, **extra):
                with p.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=COLUMNS)
                    w.writeheader()
                    w.writerow(dict(rows[0], decision=decision, **extra))
            save("accept_specific_for_research", reviewer="Fixture reviewer",
                 review_date="2026-12-16", rationale="Fictional example only")
            with self.assertRaises(CorpusError):
                apply_reviews(rows, p)
            save("accept_context_for_research", reviewer="Fixture reviewer",
                 review_date="2026-12-16", rationale="Fictional example only")
            self.assertEqual(apply_reviews(rows, p)[0]["decision"], "accept_context_for_research")
            save("reject")
            with self.assertRaises(CorpusError):
                apply_reviews(rows, p)


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        fixture(self.root)
        build_corpus(self.root)
        terms = self.root / "datasets/custom/medical_terminology.json"
        terms.parent.mkdir()
        terms.write_text(json.dumps(dict(schema_version=1, version="fixture",
            status="research_candidates_only", condition_rules={
                f"Fixture condition {n}": dict(scope="condition_specific_review", terms=[])
                for n in range(49)})), encoding="utf-8")

    def test_default_build_and_review_acceptance(self):
        summary = build(self.root)
        self.assertEqual(summary["condition_count"], 49)
        self.assertEqual(summary["research_specific_conditions"], 0)
        self.assertEqual(summary["clinically_approved_mappings"], 0)
        self.assertEqual(summary["guideline_pages_indexed"], 0)
        base = self.root / "datasets/processed/medical_knowledge/mappings"
        pointer = json.loads((base / "mapping_manifest.json").read_text())
        for entry in pointer["files"].values():
            self.assertEqual(digest(base / entry["path"]), entry["sha256"])
        report = self.root / "reports/disease_mapping/mapping_review.csv"
        with report.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        first = next(r for r in rows if r["tier"] == "specific_candidate")
        first.update(decision="accept_specific_for_research", reviewer="Fixture reviewer",
                     review_date="2026-12-16", rationale="Fictional review example only")
        copied = self.root / "review.csv"
        with copied.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        summary2 = build(self.root, review_path=copied)
        self.assertEqual(summary2["research_specific_conditions"], 1)
        self.assertFalse(summary2["approved_for_patient_use"])
        self.assertNotEqual(summary["mapping_id"], summary2["mapping_id"])

    def test_corpus_tampering_rejected(self):
        c = load_verified_corpus(self.root)
        base = c["pointer"].parent
        path = base / c["manifest"]["files"]["medlineplus_documents.jsonl"]["path"]
        with path.open("a") as f:
            f.write("tamper\n")
        with self.assertRaises(CorpusError):
            load_verified_corpus(self.root)

    def test_stale_source_rejected(self):
        path = self.root / "datasets/icmr/fixture.pdf"
        with path.open("ab") as f:
            f.write(b"tamper")
        with self.assertRaises(CorpusError):
            load_verified_corpus(self.root)


if __name__ == "__main__":
    unittest.main()
