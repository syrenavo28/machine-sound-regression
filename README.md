# Industrial Machine Fault Detection
### Python · Logistic Regression · Statistical Modeling · Predictive Maintenance

**Syrena Vo · Sahmey Raiyan Khan · Aditya Yogesh**  
DePauw University | Business Analytics III (BUSA 310) | Academic project, Spring 2026

[Technical workflow](#our-python-and-statistical-workflow) · [Results](#results-when-models-meet-unfamiliar-machines) · [Business case](#turning-model-outputs-into-operational-decisions) · [Reproduce the analysis](#reproduce-the-analysis) · [Acknowledgments](#acknowledgments)

## From machine sounds to better maintenance decisions

In a manufacturing environment, a single failing pump or fan can affect production schedules, material flow, labor allocation and customer deliveries. Maintenance teams may have limited warning before a failure becomes a costly interruption. We wanted to investigate whether something as accessible as machine audio could help detect signs of abnormal operation.

Our objective was not simply to build the model with the highest score. We wanted to understand whether a statistical model trained on one set of machines could be useful on other physical units, and what that would mean for a manufacturer considering predictive maintenance.

We built a Python-based binary classification pipeline using acoustic data, compared Logistic Regression with two supervised tree ensembles and an unsupervised baseline, and evaluated the models under two distinct validation designs. We also examined feature-level evidence and translated our findings into an illustrative manufacturing cost scenario.

| Data analyzed | Engineered inputs | Models evaluated | Strongest unseen-machine result |
|:---:|:---:|:---:|:---:|
| 9,755 recordings | 102 acoustic features | 4 classifiers | 0.862 ROC-AUC on fans |

**Our key finding:** XGBoost performed best on familiar fan and pump recordings, but Logistic Regression surpassed it on unseen pumps (0.706 vs. 0.571 ROC-AUC). This changed our view of model selection: complexity is only useful if it improves reliability under the conditions in which the model will actually operate.

![ROC-AUC comparison for familiar and unseen fans and pumps](portfolio/figures/generalization.png)

## Questions we wanted to answer

1. Can measurable sound characteristics distinguish normal from abnormal operation?
2. Does a nonlinear model improve classification compared with a simpler regression model?
3. How much performance is lost when we evaluate on previously unseen physical machine units?
4. Which acoustic variables help explain predictions, and do those variables differ across equipment types?
5. How could a maintenance team use the findings to prioritize inspections and evaluate the potential value of a pilot?

## Data and exploratory analysis

We used the [DCASE 2020 Task 2](https://dcase.community/challenge2020/task2-unsupervised-detection-of-anomalous-sounds) industrial acoustic dataset, focusing on fans and pumps. The recordings are approximately ten seconds long, mono, sampled at 16 kHz. Each filename encodes the machine ID and normal/anomalous label.

The original dataset was organized for unsupervised detection: the official training folders contain only normal clips. For our supervised experiments, we used labeled clips from the official test folders and partitioned them into our own training and evaluation subsets. This is a different protocol from the original challenge; the scores should not be treated as directly comparable with the official unsupervised leaderboard.

| Machine | Original train: normal | Original test: normal | Original test: anomaly | Total |
|---|---:|---:|---:|---:|
| Fan | 3,675 | 400 | 1,475 | 5,550 |
| Pump | 3,349 | 400 | 456 | 4,205 |
| **Total** | **7,024** | **800** | **1,931** | **9,755** |

We first investigated class distributions, acoustic waveforms, mel spectrograms and sound energy across individual machines. The labeled fan subset contains substantially more anomaly clips than normal clips (1,475 vs. 400), while the pump subset is closer to balanced. The benchmark sampling proportions are not estimates of a factory's actual fault prevalence.

![Distribution of recorded classes by machine](dcase-fault-detection/eda_charts/01_class_distribution.png)

![Normal and anomalous machine sound spectrograms](dcase-fault-detection/eda_charts/03_mel_spectrograms.png)

## Our Python and statistical workflow

```mermaid
flowchart TD
    A[WAV recordings and machine IDs] --> B[Python acoustic feature extraction]
    B --> C[Exploratory analysis and statistical tests]
    B --> D[Random split or held-out machine units]
    D --> E[Training-only SMOTE and scaling]
    E --> F[Logistic Regression, Random Forest, XGBoost]
    D --> G[Normal-only Isolation Forest baseline]
    F --> H[Held-out metrics: ROC-AUC and F1]
    G --> H
    H --> I[SHAP and model comparison]
    I --> J[Maintenance pilot recommendations]
```

### 1. Feature engineering and data preparation

We used **Librosa, NumPy and Pandas** to convert raw audio into a numerical feature matrix. Regular expressions extract machine identifiers from filenames.

| Feature group | Variables | What it describes |
|---|---:|---|
| MFCCs | 80 | Mean and standard deviation of 40 cepstral coefficients; spectral shape |
| Spectral centroid | 2 | Frequency center of mass |
| Spectral rolloff | 2 | Frequency below a specified share of spectral energy |
| Spectral bandwidth | 2 | Distribution of spectral frequencies |
| Zero-crossing rate | 2 | Signal sign changes over time |
| RMS energy | 2 | Amplitude and its variation |
| Chroma | 12 | Relative pitch-class energies |
| **Total** | **102** | One feature vector per recording |

The supervised pipeline uses SMOTE to balance only the training partition, then fits StandardScaler to the resampled training features. Evaluation examples are transformed with those training-derived parameters but are never oversampled. We kept the original workflow intact; in a future experiment, we would compare scaling before SMOTE because its neighbor calculations depend on feature scale.

Explore the original [feature extraction and model code](dcase-fault-detection/pipeline.py) and [EDA script](dcase-fault-detection/eda_report.py).

### 2. Logistic Regression and inference

We chose Logistic Regression because it offers a transparent starting point for binary classification. Let Y=1 indicate a recorded anomaly and Y=0 normal operation. For a standardized feature vector x:

$$
P(Y=1\mid x)=\frac{1}{1+\exp[-(\beta_0+\beta^Tx)]}
$$

Each coefficient represents the change in modeled log-odds associated with a one-unit change in its standardized input, conditional on the other inputs. Exponentiating the coefficient gives the corresponding modeled odds ratio. The interpretation is associational, not causal; correlated acoustic variables, regularization, and resampling affect coefficient estimates. The resulting scores also should not be interpreted as calibrated factory-failure probabilities without separate validation.

We used a regularized scikit-learn LogisticRegression classifier as a baseline, then tested whether nonlinear interactions improved generalization.

In addition, our fan-data analysis applied Mann-Whitney U tests across all 102 features, using Bonferroni correction to control the family-wise error rate. Fourteen features passed the corrected significance threshold in the saved output. The strongest corrected p-value was approximately 3.38 × 10⁻¹⁰ for `mfcc_37_mean`. Statistical significance does not guarantee predictive usefulness, particularly with recordings clustered by machine ID. A more rigorous next step would use machine-level resampling or hierarchical analysis.

[Feature significance results](dcase-fault-detection/feature_pvalues.csv) · [Original significance chart](dcase-fault-detection/report_charts/07_pvalues_features.png)

### 3. Model comparison and validation design

| Model | Learning approach | Why we included it |
|---|---|---|
| Logistic Regression | Supervised linear classifier | Interpretable statistical baseline; test a simpler boundary |
| Random Forest | Supervised bagged trees | Capture nonlinear effects and interactions |
| XGBoost | Supervised boosted trees | Assess a more flexible predictive model |
| Isolation Forest | Unsupervised | Benchmark learning from normal recordings without labeled faults |

We evaluated the models with two experimental designs:

- **Random split:** a 70/30 stratified partition of the labeled subset. This assesses performance on recordings from machine units represented during training.
- **Cross-machine split:** supervised training on machine IDs 00 and 02 and evaluation on IDs 04 and 06. Isolation Forest uses the corresponding normal-only training data. No clips from the held-out physical machines are used to fit these models.

We chose ROC-AUC to assess ranking quality independently of a particular alert threshold, and also tracked macro F1 and anomaly-class F1. Precision and recall are important for real maintenance decisions because false alarms consume technician time and missed faults can disrupt production.

## Results: when models meet unfamiliar machines

| Model | Fan: random | Fan: unseen | Pump: random | Pump: unseen |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.787 | 0.491 | 0.938 | **0.706** |
| Random Forest | 0.914 | 0.836 | 0.944 | 0.563 |
| XGBoost | **0.962** | **0.862** | **0.966** | 0.571 |
| Isolation Forest | 0.497 | 0.442 | 0.605 | 0.409 |

Source: [original results.csv](dcase-fault-detection/results.csv); ROC-AUC values rounded to three decimals. AUC around 0.5 indicates chance-level ranking.

**Fans.** XGBoost retained a strong 0.862 AUC on unseen fans, although its AUC declined by 0.100. Logistic Regression fell close to chance, so a linear boundary was not a suitable choice for these held-out fan units.

**Pumps.** Logistic Regression achieved 0.706 AUC on unfamiliar pumps, 0.135 points above XGBoost. XGBoost fell by about 0.394 AUC points, despite scoring nearly 0.966 on randomly held-out familiar units. This reversal is consistent with flexible tree models learning some machine-specific patterns. It is not proof of the underlying cause.

**Operational interpretation.** We would prioritize XGBoost for a fan pilot and Logistic Regression as an initial pump baseline, but neither result is sufficient to claim production readiness. In particular, 0.706 AUC is moderate discrimination; threshold selection, monitoring, and validation at a real facility are necessary.

### Validation and model explainability

Five-fold stratified cross-validation of the fan labeled data provides a second check on familiar-machine performance. SMOTE and scaling occur within each training fold.

| Model | Mean ROC-AUC | Fold SD |
|---|---:|---:|
| Logistic Regression | 0.8166 | 0.0241 |
| Random Forest | 0.9199 | 0.0326 |
| XGBoost | 0.9533 | 0.0218 |

Source: [saved cross-validation outputs](dcase-fault-detection/crossval_results.csv). Fold SD is not a confidence interval. Randomly stratified folds do not establish transfer to unseen machines; the cross-machine experiment is the appropriate additional check.

SHAP analysis gave us a way to examine what each model relies on. In the cross-machine comparison, the leading fan feature was mean RMS energy, while pump Logistic Regression depended on a wider range of spectral and energy features. This suggests that portable fault signatures may vary across equipment types. SHAP feature importance describes model behavior; it does not identify a causal physical failure mechanism.

[Cross-machine SHAP comparison](dcase-fault-detection/shap_crossmachine_comparison.csv)

The following original chart shows XGBoost's **random-split fan** feature importance; it is separate from the cross-machine analysis.

![Random split XGBoost fan SHAP importance](dcase-fault-detection/shap_importance_fan.png)

Additional evidence: [fan ROC curve](dcase-fault-detection/report_charts/03_roc_fan.png) · [pump ROC curve](dcase-fault-detection/report_charts/03_roc_pump.png) · [fan precision and recall](dcase-fault-detection/report_charts/09_precision_recall_fan.png) · [pump precision and recall](dcase-fault-detection/report_charts/10_precision_recall_pump.png).

## Turning model outputs into operational decisions

We wanted the analysis to extend beyond a benchmark. Our academic report used Red Gold, Inc., a food manufacturer, as an illustrative business scenario to explore the potential value of earlier fault detection.

| Scenario input from our report | Amount |
|---|---:|
| Annual failure-related cost before deployment | $1,055,000 |
| Modeled annual failure-related cost after deployment | $294,350 |
| Modeled gross annual savings | $760,650 |
| Estimated deployment cost | $25,800 |
| **Modeled first-year net savings** | **$734,850** |

These amounts are academic scenario assumptions, not actual Red Gold financial data, verified realized savings, or a commercial deployment forecast. The headline arithmetic is gross savings minus deployment cost; the underlying per-event cost and avoided-loss assumptions require validation and reconciliation with a real facility. AUC cannot be converted directly into a fault avoidance percentage.

A supplemental portfolio analysis varies the fraction of the report's gross savings actually realized, retaining its fixed deployment cost. For example, realizing 25% of the assumed gross savings would produce approximately $164,363 net in this simplified scenario. The sensitivity exercise is illustrative only and excludes additional recurring costs.

![Illustrative sensitivity of net savings to realized gross benefits](portfolio/figures/business_sensitivity.png)

### What a practical pilot would look like

1. **Start with a small group of assets.** Partner with maintenance and production teams to confirm equipment IDs, failure types, baseline sounds and local operating conditions.
2. **Validate on future time periods and new machine units.** Select alert thresholds using validation data—not the final test set. Track missed events, false alerts per asset-day, and alert lead time.
3. **Connect alerts to existing workflows.** An alert should initiate technician review, not automatically stop equipment. Link confirmed faults to work orders, production constraints and spare-parts requirements.
4. **Evaluate the business outcome.** Compare unplanned downtime hours, emergency repair costs, maintenance workload, schedule adherence and total cost across an agreed pilot period before scaling.

## Limitations and next steps

- The benchmark covers only eight physical units (four fans and four pumps). Generalization to other makes, sites or operating conditions remains untested.
- Clips are snapshots labeled normal/anomalous, not longitudinal degradation records. The study does not measure remaining useful life or prove how early a warning arrives.
- The supervised protocol uses labeled fault examples; in production, such examples may be difficult to obtain.
- Class proportions and microphone conditions may differ from deployment; probability calibration and site-specific thresholds need independent validation.
- Future comparisons should evaluate group-aware and time-aware splits, threshold trade-offs, uncertainty intervals, and regularized feature selection. We would also test whether the observed reversal persists across additional machine units.
- The financial scenario should be rebuilt with actual maintenance records and deployment costs before any business decision.

Our main takeaway was that a high score is not the same thing as a dependable solution. The most useful result was identifying a situation where our more complex model lost much of its advantage, and where a simpler statistical approach was a better starting point.

## Technical skills demonstrated

| Capability | Evidence in the project |
|---|---|
| Python and data wrangling | Feature extraction, regular expressions, Pandas, NumPy |
| Statistical modeling | Logistic Regression, regularization, standardized predictors |
| Statistical inference | Mann-Whitney U tests, multiple-testing correction, effect size |
| Machine learning | Random Forest, XGBoost, Isolation Forest, class imbalance |
| Experimental design | Held-out machine units, stratified cross-validation, leakage controls |
| Visualization and interpretation | Matplotlib, ROC and precision/recall plots, SHAP |
| Business analytics | Scenario analysis, maintenance KPIs, production risk and implementation trade-offs |

## Reproduce the analysis

### Option A — Review published results without raw audio

All original benchmark outputs are included. The supplemental portfolio script recreates the generalization comparison, dataset inventory, and business sensitivity charts from the saved files; it does **not** retrain models.

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r portfolio/requirements.txt
python portfolio/analyze_results.py
```

On Windows, activate with `.venv\Scripts\activate` instead.

### Option B — Run the original acoustic pipeline

Download the fan and pump development data from the [DCASE challenge page](https://dcase.community/challenge2020/task2-unsupervised-detection-of-anomalous-sounds), following its terms. Place the extracted folders inside `dcase-fault-detection/dc2020task2/` so that `fan/train`, `fan/test`, `pump/train` and `pump/test` exist. Do not upload the raw audio or feature caches to GitHub.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cd dcase-fault-detection
python pipeline.py
python eda_report.py
python generate_charts.py
python precision_recall_charts.py
python build_report.py
```

The original scripts rely on relative paths, so run them from that subfolder. `generate_charts.py` creates the feature cache used by the precision/recall script. The full environment dependencies are listed in `requirements.txt`; apart from librosa, original versions were not pinned. Different machine setups or package versions may produce different outputs. On macOS, XGBoost may require OpenMP (`brew install libomp` if you use Homebrew).

See [technical notes and result provenance](docs/technical-notes.md) for implementation and source details.

## Repository guide

| Path | Contents |
|---|---|
| [dcase-fault-detection/pipeline.py](dcase-fault-detection/pipeline.py) | Original end-to-end acoustic classification pipeline |
| [dcase-fault-detection/eda_report.py](dcase-fault-detection/eda_report.py) | Exploratory visualization and dataset inventory |
| [dcase-fault-detection/generate_charts.py](dcase-fault-detection/generate_charts.py) | Original statistical analysis, validation, and report charts |
| [dcase-fault-detection/precision_recall_charts.py](dcase-fault-detection/precision_recall_charts.py) | Threshold-oriented metrics and plots |
| [dcase-fault-detection/build_report.py](dcase-fault-detection/build_report.py) | Automated PDF report builder |
| [dcase-fault-detection/results.csv](dcase-fault-detection/results.csv) | Original benchmark model metrics |
| [portfolio/analyze_results.py](portfolio/analyze_results.py) | Supplemental reproducible analysis of saved results |
| [portfolio/](portfolio/) | Supplemental figures and CSV summaries |
| [docs/technical-notes.md](docs/technical-notes.md) | Reproducibility, limitations, and source reconciliation |

## Acknowledgments

This was a collaborative project with **Sahmey Raiyan Khan and Aditya Yogesh**. The BUSA 310 academic report also credits **Quan Tran**. We are grateful for the opportunity to explore industrial data in Business Analytics III at DePauw University and to the DCASE and MIMII research communities for making the benchmark available.

The original collaborative code, charts and saved metrics are from [Sahmey's repository](https://github.com/Sahmey2004/Machine-Fault-Detection). The portfolio presentation and supplemental saved-results analysis were prepared for this personal portfolio copy with AI assistance; they do not represent newly trained models or evidence of individual authorship of the original team's code.

## License

The original code is distributed under the [MIT License](LICENSE), preserving its copyright notice. The DCASE audio dataset is not included and is governed by its own distribution terms.
