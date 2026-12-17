# ArogyaMitra AI — Phase 12.8

Academic uncertainty detection, intelligent abstention, hybrid candidate comparison and provisional research model selection.

## Installation (Windows PowerShell)

Copy the contents of this ZIP into D:\Arogyamitra, preserving the ml, app/services and tests folders. Back up any existing nonempty files with the same names first. Do not replace the existing app package, routes, database, or trained models.

Prerequisites: previously working ml/calibrate_model.py, ml/evaluate_models.py, ml/evaluate_partial_symptoms.py, all six trained models, and full calibration reports and JSONs. No additional packages beyond the previous ML environment. Do not change the processed validation dataset or its row order.

```powershell
cd D:\Arogyamitra
.\env1\Scripts\Activate.ps1
python -m unittest discover -s tests -p test_uncertainty_research.py
python ml/evaluate_uncertainty.py --quick
python ml/evaluate_hybrid_model.py --quick
```

Once the quick run finishes, run:
```powershell
python ml/evaluate_uncertainty.py
python ml/evaluate_hybrid_model.py
python ml/select_final_model.py
```

The last command exports a **provisional research candidate only**. A flagged check bucket requires review, not automatic threshold retuning or model reselection.

## Files included

- ml/evaluate_uncertainty.py: verifies saved calibration manifests, preserves the calibration-fit partition, splits the earlier assessment partition by exact full-feature groups, one randomized evidence budget per row, reuses calibrated model inference, develops and checks policies.
- ml/evaluate_hybrid_model.py: fixed evidence-routed hybrid and report printer. The hybrid's component probabilities are calibrated; the hybrid is not separately calibrated.
- ml/select_final_model.py: validates report and artifact hashes and writes a provisional research candidate; never accesses test data.
- app/services/confidence_service.py: reusable confidence, margin, normalized entropy and model-agreement computations.
- app/services/uncertainty_detection.py: numerical research gate and input validity contract; not connected to Flask routes.
- tests/test_uncertainty_research.py: unit tests that do not connect to MySQL.

## Design

- Group-disjoint split of the 51,192 prior calibration-assessment rows, 60% rule development / 40% check, approximately 30,715 / 20,477.
- No exact full encoded feature signatures are shared with calibration fitting or across policy partitions. Similar partial signatures can overlap; no actual patient identifiers exist.
- One randomly allocated budget per row (1, 2, 3, 5, 7, 10, 15, full) with different mask seeds per partition; actual retained evidence count selects a calibration bucket.
- Five evidence buckets. The research gate always abstains below five groups, independently of model confidence.
- Threshold grid combines confidence, normalized entropy, probability margin and number of models voting for the top class.
- Candidate policy maximizes development-set coverage subject to at least 200 accepted development rows and observed error <= 2% per enabled bucket. Quick mode uses 30 as a smoke-test minimum and is never eligible for provisional export.
- Candidate ranking uses development results only. A predeclared hybrid routes 1–2 to XGB weighted, 3–4 to XGB unweighted and 5+ to LR unweighted. Low evidence remains abstained under every candidate. Since the hybrid uses LR unweighted for all potentially accepted buckets, its accepted cases may be identical to LR unweighted; all-case accuracy can differ.
- The 40% check is retrospective, not independent external validation: the previous calibration report already included these records.
- Input validity flag is a required upstream contract; this is not a validated out-of-distribution detector. Unknown text and unknown disease conditions are not necessarily detected.

## Reports

reports/uncertainty/quick or full contains:
- uncertainty_summary.json
- policy_split_summary.json and policy_split_indices.npz
- locked_research_policy.json
- candidate_comparison.csv (dev and check accuracy, coverage, accepted error)
- bucket_performance.csv
- disease_performance.csv (by true label; check support before interpreting)
- threshold_selection.csv
- confidence_threshold_curves.csv (confidence-only descriptive curves, without policy gates)
- candidate_comparison.png and selected_policy.png

trained_models/uncertainty/provisional_research_candidate.json is produced only after the full report and explicit selection command.

```powershell
Get-Content reports\uncertainty\full\uncertainty_summary.json
Import-Csv reports\uncertainty\full\candidate_comparison.csv | Format-Table candidate,partition,coverage,accepted_accuracy,risk,accepted -AutoSize
Import-Csv reports\uncertainty\full\bucket_performance.csv | Format-Table candidate,partition,evidence,coverage,accepted_accuracy,risk -AutoSize
Get-Content trained_models\uncertainty\provisional_research_candidate.json
```

## Limitations

The 2% development error target and five-group floor are experimental settings; they are NOT clinical thresholds or safety guarantees. Validation data are simulated. A high score or passed numerical gate is not a diagnosis or emergency clearance. A separate clinically reviewed red-flag pathway must override any model predictions. No actual out-of-distribution validation is performed. No model training, REST endpoints, migrations, or database changes. Reserved test data are untouched. This module was smoke-tested with mocked project helpers; actual DDXPlus integration must be verified by the quick run.
