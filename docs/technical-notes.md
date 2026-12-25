# Technical notes and provenance

## Original artifacts

Source repository: https://github.com/Sahmey2004/Machine-Fault-Detection  
Snapshot commit: `3c816b56cc352a581b5b606c1edaca4e7abeaa0a`.

All original Python scripts, CSV outputs, charts, license and nested README are preserved unchanged. A copy of the original root README is retained at [original-repository-readme.md](original-repository-readme.md). The replacement root README, dependency lists and portfolio analytics scripts were prepared for this portfolio copy. The supplemental script uses the original saved scores, not the original raw audio.

## Evidence map

| Evidence | Source |
|---|---|
| 9,755 total recordings and split sizes | Original `eda_features.csv`; grouped counts regenerated in `portfolio/dataset_inventory.csv` |
| 102 feature definitions, splits, preprocessing, models | Original `pipeline.py` |
| ROC-AUC and F1 | Original `results.csv` |
| Five-fold validation | Original `crossval_results.csv` and `generate_charts.py` |
| Feature significance | Original `feature_pvalues.csv` |
| Cross-machine feature importance | Original `shap_crossmachine_comparison.csv` |
| Red Gold cost scenario | BUSA 310 group report, Tables 6–7; not independently measured |

## Reconciliation and caution

- The academic report states a fan XGBoost cross-validation standard deviation of 0.014. The saved CSV records **0.0218** (mean 0.9533); the portfolio uses the CSV.
- The report and some original chart labels describe class imbalance inconsistently. The actual EDA CSV counts show 1,475 anomalous versus 400 normal labeled fan clips (about 3.69:1). The model uses SMOTE on the minority class, regardless of label. The 7,024 official training clips are all normal.
- The saved feature table reports the strongest raw p-value as about 3.31e-12 and the Bonferroni-adjusted value as about 3.38e-10 for mfcc_37_mean. The corrected result is used in the README.
- The original project summary names three contributors; the academic report title page names four, including Quan Tran. Both are acknowledged, without assigning original tasks to individuals.
- Financial scenario totals reconcile at the headline level: 1,055,000 − 294,350 = 760,650; 760,650 − 25,800 = 734,850. The component-level avoided-cost figures in the academic report do not consistently follow its described detection and repair assumptions. Treat the reported scenario as illustrative, not a validated cost forecast. The supplemental sensitivity table varies the reported gross benefit as a single input, not an independent engineering/finance model.
- No actual factory deployment, remaining useful life estimate, calibrated probability, or realized savings are claimed.
- Original code has not been modified or re-executed end to end. Raw audio is omitted. The supplementary Python script has been run against the included CSVs to regenerate output figures and tables.

## What the validation does and does not establish

A random split asks whether a model can classify held-out recordings from machine units already represented in training. A group holdout asks a more deployment-relevant question: can learned patterns transfer to unfamiliar machine units? With only two units held out per machine type, neither result establishes generalization across factories. A larger, genuinely external benchmark plus pilot data would be needed to quantify uncertainty and select thresholds.

SMOTE is applied to training data prior to scaling in the existing supervised pipeline. That prevents held-out data contamination, but distance-based resampling can be affected by heterogeneous feature scales. Evaluating scaling before SMOTE inside a training-only pipeline is a useful follow-up.

For a production pilot, track missed faults, false alerts per asset-day, time between alert and verified failure, technician workload, downtime and maintenance cost. Estimate savings only after measuring these effects and accounting for installation, recurring costs, and operational changes.

## Supplemental script

The portfolio extension was prepared with AI assistance for the portfolio copy, using published outputs supplied by the team. It checks the expected model/split keys and metric ranges, computes the exact ROC-AUC change for each model, verifies dataset counts, and plots the result and a simple cost sensitivity scenario. Re-run with `python portfolio/analyze_results.py` after installing `portfolio/requirements.txt`. It does not produce new model performance evidence.

## Data and citations

- DCASE 2020 Task 2: https://dcase.community/challenge2020/task2-unsupervised-detection-of-anomalous-sounds
- Original project: https://github.com/Sahmey2004/Machine-Fault-Detection
- BUSA 310 team report, *Acoustic Machine Learning for Industrial Fault Detection: Business Value, Market Opportunity, and Deployment Economics*, Spring 2026.
