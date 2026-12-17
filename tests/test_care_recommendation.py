"""Standard-library-only tests of the Phase 17 -> Phase 18.8 research adapter."""
import importlib.util
import unittest
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("care_information_adapter_test",
    ROOT/"app/services/care_recommendation.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
build = module.build_care_information


class FakeEngine:
    def __init__(self):
        self.calls = []
    def describe(self):
        return dict(conditions=["Anemia", "Pneumonia"], research_only=True, approved_for_patient_use=False)
    def build_packet(self, name, **kw):
        self.calls.append((name,kw))
        return dict(condition=name,intent=kw["intent"],research_only=True,
                    approved_for_patient_use=False,treatment_recommendations=[],generated_medical_advice=False)


def accepted():
    return dict(stage="result", case_id="fictional-only", state=dict(stage="result", age=99, sex="F",
        text="Never pass this text to retrieval", result=dict(status="research_assessment_ready",
        warning_labels=[], prediction=dict(candidates=[dict(condition="Anemia",score=.8),
                                                       dict(condition="Pneumonia",score=.2)]))))


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.engine = FakeEngine()
        self.record = accepted()

    def call(self, record=None, **kw):
        return build(self.record if record is None else record,self.engine,confirmed_simulated_input=True,**kw)

    def test_only_canonical_labels_cross_boundary(self):
        result=self.call()
        self.assertEqual(result["status"],"research_information_packet_ready")
        self.assertEqual(len(self.engine.calls),4)
        self.assertEqual(self.engine.calls[0],("Anemia",{"intent":"overview","research_only":True,"previews":False}))
        self.assertNotIn("fictional-only",str(result))
        self.assertNotIn("Never pass",str(result))
        self.assertFalse(result["condition_information"][0]["score_is_clinical_probability"])

    def test_blocked_abstained_and_unavailable_no_calls(self):
        for stage in ("screening","blocked","abstained","unavailable"):
            r=deepcopy(self.record);r["state"]["stage"]=stage
            self.assertTrue(self.call(r)["status"].startswith("blocked"))
        r=deepcopy(self.record);r["state"]["result"]["warning_labels"]=["warning"]
        self.assertTrue(self.call(r)["status"].startswith("blocked"))
        self.assertEqual(self.engine.calls,[])

    def test_malformed_and_unsupported_labels(self):
        for change in (dict(score=float("nan")),dict(score=True),dict(score=2),
                       dict(condition="Unknown condition"),dict(condition="Pneumonia")):
            r=deepcopy(self.record)
            r["state"]["result"]["prediction"]["candidates"][0].update(change)
            self.assertTrue(self.call(r)["status"].startswith("blocked"))
        self.assertEqual(self.engine.calls,[])

    def test_requires_simulated_confirmation_and_intent_allowlist(self):
        with self.assertRaises(ValueError):
            build(self.record,self.engine)
        with self.assertRaises(ValueError):
            self.call(intents=("prescribe",))
        self.assertEqual(self.engine.calls,[])

    def test_unapproved_packet_fails_closed(self):
        old=self.engine.build_packet
        self.engine.build_packet=lambda *a,**kw:dict(old(*a,**kw),approved_for_patient_use=True)
        result=self.call()
        self.assertEqual(result["status"],"blocked_invalid_information_packet")
        self.assertEqual(result["condition_information"],[])

if __name__=="__main__":
    unittest.main()
