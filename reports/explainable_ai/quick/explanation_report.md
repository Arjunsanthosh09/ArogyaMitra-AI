# ArogyaMitra AI — Explanation evaluation

**Research model sensitivity only; not medical causation or diagnostic evidence.**

- Explained validation scenarios: 48
- Recorded-group perturbations: 616
- LR raw-logit reconstructions: 39
- Maximum absolute reconstruction residual: 9.748041989610101e-06
- Top-vs-random deletion checks: 123
- Fraction with larger score drop after top-group removal: 0.943089430894309

Group-level score effects are conditional on the originally routed model and original temperature. Removing evidence can create unrealistic inputs. Do not interpret deletion effects as causation or present offline candidate labels from abstained cases to a patient.

The importance report aggregates observed groups in the sampled validation cases; it is not population-level medical feature importance. Deletion comparison is descriptive and uses the same perturbation method as the ranking; it is not independent clinical validation.

Explanation of a statistical model on an encoded input. Removing an evidence group is a mathematical perturbation that may create an implausible record. Scores, attributions and directions are not clinical evidence, causation, diagnosis, or treatment recommendations. Validation records are simulated and were used in prior model development. Explanations for abstained cases are offline research artifacts only.
