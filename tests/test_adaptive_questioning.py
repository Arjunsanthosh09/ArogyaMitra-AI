"""Offline unit tests using fake DDXPlus-like metadata, training rows and model.

Requires the Phase 14/15 files previously installed. No real dataset records,
Flask application startup, MySQL or model artifacts loaded.
"""
from __future__ import annotations
import csv
import hashlib
import importlib
import importlib.util
import json
import math
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PREFIX="_arogya_question_tests"
for name,path in ((PREFIX,ROOT/"app"),(PREFIX+".services",ROOT/"app/services")):
    pkg=types.ModuleType(name);pkg.__path__=[str(path)];sys.modules[name]=pkg
rank=importlib.import_module(PREFIX+".services.question_ranking")
adaptive=importlib.import_module(PREFIX+".services.adaptive_questioning")
triage=importlib.import_module(PREFIX+".services.triage_service")
redflags=importlib.import_module(PREFIX+".services.red_flag_engine")
ext=importlib.import_module(PREFIX+".services.symptom_extractor")

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
prior=load("phase15_test_fixture",ROOT/"tests/test_symptom_extractor.py")
build=load("phase16_stats_builder",ROOT/"ml/build_evidence_statistics.py")

class FakeModel:
    def __init__(self,status="abstained"):
        self.status=status
        self.calls=[]
    def predict(self,**kwargs):
        self.calls.append(kwargs)
        result={"status":self.status,"clinical_use_permitted":False,"research_only":True}
        if self.status=="research_rule_satisfied":
            result["research_candidates"]=[{"condition":"Toy condition","model_score":0.95}]
        return result

def fixture(folder):
    md,mf=prior.fixture(folder)
    meta=json.loads(md.read_text());manifest=json.loads(mf.read_text())
    # Add a generic pain question and location options to the invented fixture.
    meta["E_9"]["question_en"]="Do you feel pain somewhere?"
    manifest["evidence_catalog"]["E_9"]["label"]=meta["E_9"]["question_en"]
    meta["E_209"]["question_en"]="Where is the pain located?"
    meta["E_209"]["code_question"]="E_9"
    meta["E_209"]["value_meaning"]["V_1"]["en"]="head"
    meta["E_209"]["value_meaning"]["V_2"]["en"]="lower back"
    manifest["evidence_catalog"]["E_209"]["label"]=meta["E_209"]["question_en"]
    # Remove direct headache question in this fixture to test location review.
    meta["E_0"]["question_en"]="Toy symptom zero?"
    manifest["evidence_catalog"]["E_0"]["label"]=meta["E_0"]["question_en"]
    md.write_text(json.dumps(meta),encoding="utf-8")
    names=[f"Toy condition {i}" for i in range(49)]
    manifest["disease_names"]=names
    manifest["evidence_metadata_sha256"]=hashlib.sha256(md.read_bytes()).hexdigest()
    mf.write_text(json.dumps(manifest),encoding="utf-8")
    extractor=ext.SymptomExtractor(md,mf)
    assert extractor.available
    catalog={q["id"]:q for q in extractor.catalog()}
    train=Path(folder)/"release_train_patients.csv"
    with train.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["PATHOLOGY","EVIDENCES"])
        writer.writeheader()
        for i,name in enumerate(names):
            for j in range(4):
                tokens=["E_3","E_208_@_V_1","E_218_@_V_1","E_218_@_V_2"]
                if i<20:tokens+=["E_0","E_1"]
                if i>=20:tokens+=["E_2","E_7"]
                if j%2==0:tokens+=["E_9","E_209_@_V_1"]
                writer.writerow({"PATHOLOGY":name,"EVIDENCES":str(tokens)})
    data=build.build_statistics(train,catalog,mf,expected_rows=196)
    stats=Path(folder)/"stats.json"
    build.save(stats,data)
    return extractor,md,mf,stats,train,data

class Tests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.ex,self.md,self.mf,self.stats,self.train,self.data=fixture(self.temp.name)
        self.model=FakeModel()
        self.triage=triage.TriageService()
        self.service=adaptive.AdaptiveQuestioningService(
            self.ex,self.triage,self.model,stats_path=self.stats,manifest_path=self.mf,expected_rows=196)
        self.assertTrue(self.service.available)
        self.no={eid:"no" for eid in redflags.EXPECTED_IDS}
        self.five={"E_0":"yes","E_1":"yes","E_2":"yes","E_3":"yes","E_7":"yes"}

    def step(self,**kwargs):
        p=dict(age=35,sex="F",emergency_answers=self.no,evidence_answers={},
               simulated_input=True,confirmed=True)
        p.update(kwargs)
        return self.service.next_step(**p)

    def test_builder_counts(self):
        self.assertEqual(self.data["training_rows"],196)
        self.assertEqual(len(self.data["groups"]),223)
        self.assertEqual(self.data["class_counts"],[4]*49)
        self.assertEqual(self.data["groups"]["E_1"]["recorded"][:20],[4]*20)
        self.assertEqual(self.data["groups"]["E_1"]["recorded"][20:],[0]*29)
        self.assertEqual(self.data["groups"]["E_218"]["recorded"],[4]*49)
        self.assertEqual(self.data["groups"]["E_218"]["values"]["V_2"],[4]*49)
        self.assertFalse(self.data["reserved_test_data_read"])

    def test_information_gain(self):
        self.assertAlmostEqual(rank.entropy([.5,.5]),1)
        self.assertAlmostEqual(rank.information_gain([.5,.5],[[1,0],[0,1]]),1)
        self.assertAlmostEqual(rank.information_gain([.5,.5],[[.5,.5],[.5,.5]]),0)

    def test_information_gain_nonnegative_and_bounded(self):
        for q in self.service.ranker.rank({},limit=223):
            self.assertGreaterEqual(q["information_gain_bits"],0)
            self.assertLessEqual(q["information_gain_bits"],math.log2(49)+1e-8)

    def test_direct_question_priority(self):
        out=self.step(text="I have cough")
        self.assertEqual(out["next_question"]["id"],"E_2")
        self.assertEqual(out["next_question"]["text_review_priority"],3)
        self.assertEqual(self.model.calls,[])

    def test_location_review_and_parent(self):
        r=self.service.mapping_review()["headache"]
        self.assertTrue(any(m["id"]=="E_209" and m["match"]=="pain_location_option" for m in r))
        out=self.step(text="I have a headache")
        self.assertEqual(out["next_question"]["id"],"E_9")
        out=self.step(text="I have a headache",evidence_answers={"E_9":"yes"})
        self.assertEqual(out["next_question"]["id"],"E_209")
        self.assertEqual(self.model.calls,[])

    def test_unknown_denied_skipped(self):
        self.assertNotIn("E_1",{r["id"] for r in self.service.ranker.rank({"E_1":"no"},limit=223)})
        self.assertNotIn("E_2",{r["id"] for r in self.service.ranker.rank({"E_2":"unknown"},limit=223)})
        self.assertEqual(self.service.ranker._weights({"E_1":"no","E_2":"unknown"}),self.service.ranker._weights({}))

    def test_parent_no_blocks_child(self):
        ids={q["id"] for q in self.service.ranker.rank({"E_9":"no"},limit=223)}
        self.assertNotIn("E_209",ids)
        out=self.step(evidence_answers={"E_209":"V_1"})
        self.assertEqual(out["status"],"parent_confirmation_required")

    def test_emergency_priority(self):
        out=self.step(emergency_answers={"choking":"yes"},evidence_answers=self.five,
                      simulated_input=False,finish=True,age=5)
        self.assertEqual(out["status"],"emergency_warning_reported")
        self.assertIsNone(out["prediction"]);self.assertEqual(self.model.calls,[])

    def test_incomplete_screening(self):
        out=self.step(emergency_answers={"breathing_difficulty":"unknown"})
        self.assertEqual(out["status"],"screening_incomplete")
        self.assertIsNone(out["next_question"]);self.assertEqual(self.model.calls,[])

    def test_real_input_block(self):
        self.assertEqual(self.step(simulated_input=False)["status"],"research_input_required")
        self.assertEqual(self.model.calls,[])

    def test_invalid_demographics(self):
        for age,sex in ((17,"F"),(True,"F"),(110,"M"),(35,"X")):
            self.assertEqual(self.step(age=age,sex=sex)["status"],"unsupported_input")

    def test_unconfirmed_answers(self):
        self.assertEqual(self.step(evidence_answers=self.five,confirmed=False)["status"],"confirmation_required")

    def test_invalid_answers(self):
        self.assertEqual(self.step(evidence_answers={"E_999":"yes"})["status"],"invalid_answers")
        self.assertEqual(self.step(evidence_answers={"E_2":True})["status"],"invalid_answers")

    def test_no_model_below_five(self):
        out=self.step(evidence_answers={"E_1":"yes"})
        self.assertEqual(out["status"],"question_available")
        self.assertEqual(out["progress"]["recorded_evidence_groups"],1)
        self.assertEqual(self.model.calls,[])

    def test_abstaining_model_continues(self):
        out=self.step(evidence_answers=self.five)
        self.assertEqual(out["status"],"question_available")
        self.assertEqual(out["model_gate_status"],"abstained")
        self.assertTrue(out["model_invoked"])
        self.assertIsNone(out["prediction"])
        self.assertEqual(len(self.model.calls),1)

    def test_locked_gate_stops(self):
        self.model.status="research_rule_satisfied"
        out=self.step(evidence_answers=self.five,explain=True)
        self.assertEqual(out["status"],"research_assessment_ready")
        self.assertTrue(out["model_invoked"])
        self.assertIsNone(out["next_question"])
        self.assertTrue(self.model.calls[0]["explain"])
        self.assertFalse(out["clinical_use_permitted"])

    def test_text_never_auto_encoded(self):
        out=self.step(evidence_answers=self.five,text="I have fever",finish=True)
        self.assertEqual(out["status"],"text_review_required")
        self.assertEqual(self.model.calls,[])
        out=self.step(evidence_answers=self.five,text="I have fever",text_reviewed=True,finish=True)
        self.assertEqual(out["status"],"research_abstained")
        self.assertEqual(set(self.model.calls[0]["evidences"]),set(self.five))

    def test_finish_incomplete(self):
        r=self.step(finish=True)
        self.assertEqual(r["status"],"research_abstained")
        self.assertEqual(self.model.calls,[])

    def test_budget_limit(self):
        answers={eid:"unknown" for eid in list(self.service.ranker.catalog)[:25]}
        self.assertEqual(self.step(evidence_answers=answers)["reason"],"question_budget_exhausted")
        answers["E_99"]="unknown"
        self.assertEqual(self.step(evidence_answers=answers)["status"],"invalid_answers")

    def test_model_unavailable(self):
        self.model.status="model_unavailable"
        out=self.step(evidence_answers=self.five)
        self.assertEqual(out["status"],"model_unavailable")
        self.assertIsNone(out["prediction"])

    def test_statistics_tamper(self):
        data=json.loads(self.stats.read_text())
        data["groups"]["E_1"]["recorded"][0]=999
        self.stats.write_text(json.dumps(data))
        service=adaptive.AdaptiveQuestioningService(self.ex,self.triage,self.model,
            stats_path=self.stats,manifest_path=self.mf,expected_rows=196)
        self.assertFalse(service.available)
        out=service.next_step(age=35,sex="F",emergency_answers=self.no,simulated_input=True)
        self.assertEqual(out["status"],"questioning_unavailable")
        self.assertEqual(self.model.calls,[])

    def test_manifest_mismatch(self):
        self.mf.write_bytes(self.mf.read_bytes()+b" ")
        other=rank.QuestionRanker(self.ex,self.stats,self.mf,expected_rows=196)
        self.assertFalse(other.available)

    def test_builder_reject_wrong_split_filename(self):
        with self.assertRaises(ValueError):
            build.build_statistics(self.train.with_name("release_test_patients.csv"),
                self.service.ranker.catalog,self.mf,expected_rows=196)

    def test_registration_missing_statistics_fails_closed(self):
        app=types.SimpleNamespace(extensions={"arogya_symptom_extractor":self.ex,
            "arogya_triage_service":self.triage,"arogya_prediction_service":self.model},
            config={"PREDICTION_MANIFEST_PATH":self.mf,"EVIDENCE_STATISTICS_PATH":self.stats})
        s=adaptive.init_adaptive_questioning(app)
        self.assertIs(s,adaptive.init_adaptive_questioning(app))
        self.assertFalse(s.available) # production row count cannot accept synthetic fixture.

if __name__=="__main__":unittest.main()
