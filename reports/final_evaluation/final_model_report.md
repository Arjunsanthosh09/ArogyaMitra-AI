# ArogyaMitra AI — Final reserved test evaluation

Research candidate: `hybrid_evidence_routed`

**Academic simulated-data evaluation only. Not for clinical use.**

## Dataset and leakage audit

- Original test rows: 134,529
- Exact full-feature overlap with training or validation: 5,270
- Overlap-controlled primary test rows: 129,259
- Rows beyond unique test signatures: 270 (retained)

## Primary and original benchmark results

| Scenario | Cohort | Cases | Forced accuracy | Balanced accuracy | Macro F1 | Top 3 | Top 5 | Coverage | Accepted accuracy | Accepted error |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full_evidence | original_test | 134,529 | 99.75% | 99.66% | 99.69% | 100.00% | 100.00% | 99.44% | 99.77% | 0.23% |
| full_evidence | overlap_controlled | 129,259 | 99.74% | 99.66% | 99.69% | 100.00% | 100.00% | 99.63% | 99.76% | 0.24% |
| mixed_evidence | original_test | 134,529 | 70.45% | 72.95% | 70.27% | 77.61% | 79.42% | 49.83% | 98.69% | 1.31% |
| mixed_evidence | overlap_controlled | 129,259 | 69.50% | 72.95% | 69.06% | 76.82% | 78.67% | 49.47% | 98.63% | 1.37% |

Forced accuracy is calculated on every row before abstention. Accepted accuracy is conditional on passing the frozen rule; coverage is the fraction accepted.

## Calibration and abstention

| Scenario | Cohort | Log loss | ECE | Brier score | Accepted | Abstained | Accepted errors |
|---|---|---:|---:|---:|---:|---:|---:|
| full_evidence | original_test | 0.0077 | 0.0011 | 0.0042 | 133,772 | 757 | 311 |
| full_evidence | overlap_controlled | 0.0080 | 0.0011 | 0.0044 | 128,786 | 473 | 311 |
| mixed_evidence | original_test | 1.2637 | 0.0217 | 0.3682 | 67,030 | 67,499 | 879 |
| mixed_evidence | overlap_controlled | 1.3026 | 0.0222 | 0.3792 | 63,940 | 65,319 | 879 |

## Primary cohort by retained evidence group count

| Scenario | Evidence groups | Cases | Coverage | Accepted accuracy | Accepted error |
|---|---|---:|---:|---:|---:|
| full_evidence | 1_2 | 9 | 0.00% | N/A | N/A |
| full_evidence | 3_4 | 405 | 0.00% | N/A | N/A |
| full_evidence | 5_9 | 13,991 | 99.96% | 100.00% | 0.00% |
| full_evidence | 10_14 | 39,388 | 99.87% | 99.93% | 0.07% |
| full_evidence | 15_plus | 75,466 | 100.00% | 99.62% | 0.38% |
| mixed_evidence | 1_2 | 32,331 | 0.00% | N/A | N/A |
| mixed_evidence | 3_4 | 16,399 | 0.00% | N/A | N/A |
| mixed_evidence | 5_9 | 37,440 | 59.27% | 98.27% | 1.73% |
| mixed_evidence | 10_14 | 24,354 | 94.57% | 98.62% | 1.38% |
| mixed_evidence | 15_plus | 18,735 | 99.91% | 99.05% | 0.95% |

## Frozen research target check

No populated enabled primary evidence range was flagged by the experimental check.

This is descriptive, not a safety guarantee. Thresholds and candidate were not changed. No additional model selection should be made from these test results.

## Limitations

DDXPlus is simulated, covers a fixed set of 49 conditions, and has no patient identifiers. Exact feature-signature separation does not guarantee independent real patients or external clinical validity. No diagnostic, care or safety decision is established by this evaluation.

The simulated test split is not an independent clinical population. Full and mixed scenarios use the same test rows; the mixed scenario allocates one randomized evidence budget per row. Exact full-feature overlap filtering does not eliminate near-duplicates or all forms of leakage. Unrepresented conditions and genuine out-of-distribution performance were not evaluated.

## Supporting figures

- final_metric_comparison.png
- evidence_coverage_risk.png
- full_evidence/overlap_controlled/confusion_matrix.png
- mixed_evidence/overlap_controlled/confusion_matrix.png
