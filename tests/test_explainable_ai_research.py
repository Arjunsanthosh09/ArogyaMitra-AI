"""Run: python -m unittest discover -s tests -p test_explainable_ai_research.py"""
import importlib
import sys
import types
import unittest
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix

pkg=types.ModuleType("_arogya_xai_test")
pkg.__path__=[str(Path(__file__).resolve().parent.parent/"app"/"services")]
sys.modules[pkg.__name__]=pkg
xai=importlib.import_module("_arogya_xai_test.explainable_ai")


class ExplanationTests(unittest.TestCase):
    def setUp(self):
        # Two demographic columns; group 0 has an observed flag + category.
        self.x=csr_matrix([[30,1,1,1,1,0]],dtype=np.float32)
        self.groups=np.array([-1,-1,0,0,1,2])

    def predict(self,x):
        z=x.toarray()[:,2]+x.toarray()[:,3]+.5*x.toarray()[:,4]
        p=1/(1+np.exp(-z))
        return np.column_stack([p,1-p])

    def test_group_removal_preserves_demographics_and_whole_group(self):
        r=xai.remove_groups(self.x,self.groups,[0]).toarray()
        np.testing.assert_array_equal(r,[[30,1,0,0,1,0]])

    def test_unobserved_or_demographic_removal_rejected(self):
        for g in (-1,2,3):
            with self.assertRaises(ValueError):
                xai.remove_groups(self.x,self.groups,[g])

    def test_expected_observed_groups(self):
        np.testing.assert_array_equal(xai.observed_groups(self.x,self.groups),[0,1])

    def test_ablation_ranks_supporting_group(self):
        e=xai.group_ablation(self.x,self.groups,self.predict)
        self.assertEqual(e["target_class_id"],0)
        self.assertEqual(e["contributions"][0]["group_id"],0)
        self.assertGreater(e["contributions"][0]["score_delta"],0)

    def test_deletion_check_deterministic(self):
        e=xai.group_ablation(self.x,self.groups,self.predict)
        a=xai.deletion_check(self.x,self.groups,self.predict,e,123)
        b=xai.deletion_check(self.x,self.groups,self.predict,e,123)
        self.assertEqual(a,b)
        self.assertTrue(a)

    def test_linear_logit_reconstruction(self):
        co=np.array([[0,1,2,3,4,5],[0,0,1,1,0,0]],dtype=float)
        bias=np.array([.3,-.2])
        decision=self.x.toarray()@co.T+bias
        e=xai.linear_logit_explanation(self.x,co,bias,decision,0,1,self.groups,
                                       ["AGE","SEX_M","E0_OBS","E0_VAL","E1","E2"])
        self.assertAlmostEqual(e["residual"],0.0)
        group0=next(r for r in e["contributions"] if r["component"]=="group:0")
        self.assertAlmostEqual(group0["raw_logit_gap_contribution"],3.0)

    def test_bad_prediction_rejected(self):
        with self.assertRaises(ValueError):
            xai.group_ablation(self.x,self.groups,lambda x: np.ones((x.shape[0],2)))

    def test_direction_label_neutral(self):
        e=xai.group_ablation(self.x,self.groups,self.predict)
        messages=xai.describe_effects(e,{0:"Group A",1:"Group B"})
        self.assertTrue(all("model score" in s for s in messages))


if __name__=="__main__":
    unittest.main()
