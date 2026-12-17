"""Run: python -m unittest discover -s tests -p test_uncertainty_research.py"""
import sys
import types
import unittest
from pathlib import Path
import numpy as np

package = types.ModuleType("_arogya_test_services")
package.__path__ = [str(Path(__file__).resolve().parent.parent / "app" / "services")]
sys.modules[package.__name__] = package
from importlib import import_module

confidence_module = import_module(
    "_arogya_test_services.confidence_service"
)

uncertainty_module = import_module(
    "_arogya_test_services.uncertainty_detection"
)

probability_signals = confidence_module.probability_signals
model_agreement = confidence_module.model_agreement

evaluate_research_case = uncertainty_module.evaluate_research_case
evidence_bucket = uncertainty_module.evidence_bucket

RULE = {"enabled": True, "min_confidence": .8, "min_margin": .1,
        "max_entropy": .6, "min_votes": 3}
RULES = {k: RULE for k in ("1_2","3_4","5_9","10_14","15_plus")}


class UncertaintyTests(unittest.TestCase):
    def test_entropy(self):
        signals = probability_signals([[1, 0], [.5, .5]])
        np.testing.assert_allclose(signals["normalized_entropy"], [0, 1])
        np.testing.assert_allclose(signals["margin"], [1, 0])

    def test_invalid_probability(self):
        for p in ([[.4, .4]], [[np.nan, 0]], [[-.1, 1.1]]):
            with self.assertRaises(ValueError):
                probability_signals(p)

    def test_votes(self):
        votes = np.array([[0,1],[1,1],[0,1],[0,0],[0,1],[1,1]])
        np.testing.assert_array_equal(model_agreement(votes, [0,1]), [4,5])

    def test_buckets(self):
        np.testing.assert_array_equal(evidence_bucket([1,2,3,4,5,9,10,14,15,223]),
                                      [0,0,1,1,2,2,3,3,4,4])
        with self.assertRaises(ValueError):
            evidence_bucket([224])

    def test_insufficient_evidence(self):
        r = evaluate_research_case([.99,.01], 2, 6, input_supported=True, rules=RULES)
        self.assertEqual(r["research_status"], "abstained")
        self.assertIn("insufficient_evidence", r["reasons"])

    def test_unsupported_input(self):
        r = evaluate_research_case([.99,.01], 8, 6, input_supported=False, rules=RULES)
        self.assertEqual(r["research_status"], "abstained")
        self.assertIn("unsupported_or_unrecognized_input", r["reasons"])

    def test_model_disagreement(self):
        r = evaluate_research_case([.99,.01], 10, 1, input_supported=True, rules=RULES)
        self.assertEqual(r["research_status"], "abstained")
        self.assertIn("model_disagreement", r["reasons"])

    def test_research_acceptance_only(self):
        r = evaluate_research_case([.99,.01], 10, 6, input_supported=True, rules=RULES)
        self.assertEqual(r["research_status"], "rule_satisfied")
        self.assertFalse(r["clinical_use_permitted"])

    def test_no_rule(self):
        r = evaluate_research_case([.99,.01], 10, 6, input_supported=True, rules={})
        self.assertEqual(r["research_status"], "abstained")


if __name__ == "__main__":
    unittest.main()
