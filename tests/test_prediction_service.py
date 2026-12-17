"""Run: python -m unittest discover -s tests -p test_prediction_service.py

Offline unit tests with mock models. Does not initialize Flask or MySQL.
"""
import sys,types,unittest,importlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
PACKAGE="_arogya_prediction_tests"
for n,p in ((PACKAGE,ROOT/"app"),(PACKAGE+".services",ROOT/"app"/"services"),
            (PACKAGE+".utils",ROOT/"app"/"utils")):
    m=types.ModuleType(n);m.__path__=[str(p)];sys.modules[n]=m
enc=importlib.import_module(PACKAGE+".services.evidence_encoder")
svc=importlib.import_module(PACKAGE+".services.prediction_service")
val=importlib.import_module(PACKAGE+".utils.prediction_validators")


def toy_catalog():
    # 208 binary and 15 categorical groups, exactly 990 feature columns.
    names=["AGE","SEX_M","SEX_F"];groups=[-1,-1,-1];mapping={};meta={}
    for i in range(223):
        e=f"E_{i}";mapping[e]=i
        if i<208:
            names.append(e+"__PRESENT");groups.append(i)
            meta[e]={"data_type":"B","name":e}
        else:
            values=[f"V_{v}" for v in range(51 if i<222 else 50)]
            kind="C" if i<218 else "M"
            names.append(e+"__OBSERVED");groups.append(i)
            names.extend(e+"__VALUE__"+v for v in values);groups.extend([i]*len(values))
            meta[e]={"data_type":kind,"possible_values":values,"default_value":"V_0","name":e}
    cat=enc.build_catalog(names,groups,mapping,meta)
    return names,groups,cat


class FakeLoader:
    def __init__(self,score=.98):
        names,groups,cat=toy_catalog()
        self.encoder=enc.EvidenceEncoder(names,cat)
        self.feature_to_group=np.asarray(groups)
        self.disease_names=[f"Simulated condition {i}" for i in range(49)]
        self.score=score;self.calls=0
        r={"enabled":True,"min_confidence":.9,"min_margin":.1,"max_entropy":.6,"min_votes":3}
        self.policy={"rules":{k:(r.copy() if k not in ("1_2","3_4") else {"enabled":False})
                              for k in ("1_2","3_4","5_9","10_14","15_plus")}}
    def ensure_loaded(self):
        self.calls+=1;return self
    def source_model(self,b):return "lr_unweighted"
    def probabilities(self,k,x,b):
        p=np.full((x.shape[0],49),(1-self.score)/48)
        p[:,0]=self.score;return p


class Tests(unittest.TestCase):
    def setUp(self):
        self.loader=FakeLoader()
        self.service=svc.PredictionService(self.loader)
        self.tokens=["E_1","E_2","E_3","E_4","E_5"]

    def test_full_catalog(self):
        self.assertEqual(len(self.loader.encoder.catalog),223)
        self.assertEqual(len(self.loader.encoder.feature_names),990)

    def test_encoder_preserves_categorical_values(self):
        x,n=self.loader.encoder.encode(40,"M",["E_1","E_208_@_V_2","E_220_@_V_3","E_220_@_V_4"],simulated_input=True)
        self.assertEqual(n,3);self.assertEqual(x.shape,(1,990))
        i=self.loader.encoder.index
        self.assertEqual(x[0,i["E_220__OBSERVED"]],1)
        self.assertEqual(x[0,i["E_220__VALUE__V_3"]],1)
        self.assertEqual(x[0,i["E_220__VALUE__V_4"]],1)

    def test_nonresearch_block_before_loading(self):
        out=self.service.predict(age=40,sex="M",evidences=self.tokens)
        self.assertEqual(out["reason"],"research_only")
        self.assertEqual(self.loader.calls,0)
        self.assertNotIn("research_candidates",out)

    def test_unknown_token(self):
        out=self.service.predict(age=40,sex="M",evidences=["E_999"],simulated_input=True)
        self.assertEqual(out["reason"],"unknown_evidence")

    def test_invalid_category_conflicts(self):
        for tokens in (["E_208_@_V_1","E_208_@_V_2"],["E_220_@_V_0","E_220_@_V_1"]):
            with self.assertRaises(val.PredictionInputError):
                self.loader.encoder.encode(40,"M",tokens,simulated_input=True)

    def test_invalid_primitives(self):
        for age,sex,ev in ((True,"M",self.tokens),(110,"M",self.tokens),(40,"X",self.tokens),
                           (40,"M",["E_1","E_1"]),(40,"M","E_1")):
            out=self.service.predict(age=age,sex=sex,evidences=ev,simulated_input=True)
            self.assertEqual(out["status"],"unsupported_input")

    def test_insufficient_evidence(self):
        out=self.service.predict(age=40,sex="M",evidences=["E_1"],simulated_input=True)
        self.assertEqual(out["status"],"insufficient_evidence")
        self.assertNotIn("research_candidates",out)

    def test_uncertainty_abstains_and_hides_candidates(self):
        s=svc.PredictionService(FakeLoader(.50))
        out=s.predict(age=40,sex="M",evidences=self.tokens,simulated_input=True,explain=True)
        self.assertEqual(out["status"],"abstained")
        self.assertNotIn("research_candidates",out);self.assertNotIn("explanation",out)
        self.assertNotIn("model_confidence",out)

    def test_research_output_and_explanation(self):
        out=self.service.predict(age=40,sex="M",evidences=self.tokens,simulated_input=True,explain=True)
        self.assertEqual(out["status"],"research_rule_satisfied")
        self.assertFalse(out["clinical_use_permitted"])
        self.assertFalse(out["emergency_screening_performed"])
        self.assertEqual(len(out["research_candidates"]),3)
        self.assertEqual(out["explanation"]["status"],"available_research_only")

    def test_flask_registration_is_lazy(self):
        app=types.SimpleNamespace(extensions={})
        one=svc.init_prediction_service(app);two=svc.init_prediction_service(app)
        self.assertIs(one,two)


if __name__=="__main__":unittest.main()
