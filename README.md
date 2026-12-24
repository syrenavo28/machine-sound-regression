# Machine Sound Regression

**Can a simple loudness reading tell a maintenance team that a fan or pump is failing?** We use OLS and logistic regression in Python on 9,755 factory sound recordings to find out.

| Key result | Fans | Pumps |
|---|---|---|
| Average change in loudness when faulty | +2.3% | +14.0% |
| Range across the four units | -2.4% to +8.7% | +2.0% to +26.4% |
| AUC on unseen units, raw loudness | 0.56 | 0.69 |
| AUC on unseen units, drift from healthy baseline | **0.94** | **0.78** |
| Faulty clips flagged at about 5% false alarms | **85%** | **51%** |

*AUC measures how well a model ranks faulty clips above healthy ones: 0.5 is a coin flip, 1.0 is perfect.*

**Takeaway:** a fixed "too loud" alarm would miss faulty fans that get quieter. Comparing each machine with its own healthy sound works well for fans, but is not reliable enough for pumps.

## Motivation

Unplanned equipment failures stop production, delay orders and force rushed repairs. Checking every machine by hand takes labor, and complex models can be hard for a maintenance team to maintain or explain.

We wanted to know how far one cheap, explainable measurement could go. Three questions guided the work:

1. Does a fault change how loud a machine is, and by how much?
2. Is that change the same across machines of the same type?
3. Can it predict faults on a machine the model has never seen?

## Data

Each row is one recording of about 10 seconds from the DCASE 2020 Task 2 dataset. Loudness is measured as RMS energy.

| Machine | Units | Healthy baseline clips | Healthy test clips | Faulty test clips |
|---|---|---|---|---|
| Fan | 4 | 3,675 | 400 | 1,475 |
| Pump | 4 | 3,349 | 400 | 456 |

The regressions use the 2,731 labeled test clips. The 7,024 baseline clips only define what "healthy" sounds like for each unit.

![Recordings by unit](figures/01_sample_sizes.png)

Healthy clips stay close to their unit's average, while faulty clips spread out in both directions.

![Loudness distribution by unit](figures/02_loudness_distribution.png)

## Method

| Step | Model | Purpose |
|---|---|---|
| 1 | `log(loudness) ~ fault` | Average effect of a fault |
| 2 | `log(loudness) ~ fault + unit` | Remove fixed differences between units |
| 3 | `log(loudness) ~ fault * unit` | Let the effect differ by unit, then F-test whether it does |
| 4 | `fault ~ log(loudness)` (logit) | Predict faults from raw loudness |
| 5 | `fault ~ drift` (logit) | Predict faults from distance to the healthy baseline |

- **Robust errors:** the Breusch-Pagan test rejects constant variance (p < 0.001 for both machines), so all OLS models use HC3 standard errors.
- **Drift:** `log(1 + |z|)`, where `z` is how many standard deviations a clip sits from its own unit's healthy average. It ignores direction, so quieter counts as much as louder.
- **Validation:** we fit on three units and test on the fourth, repeating for every unit. The alarm threshold is also set on the three training units.

## Findings

### 1. The average effect hides opposite patterns in fans

The pooled model says faulty fans are 2.3% louder, but it explains only 1.3% of the variation. Letting the effect differ by unit raises R² to 14.9%. The F-test rejects equal effects for fans (F = 400.7) and pumps (F = 46.3), both with p < 0.001.

| Unit | Fan effect (95% CI) | Pump effect (95% CI) |
|---|---|---|
| id_00 | +8.7% (7.5 to 9.9) | +26.4% (21.9 to 31.1) |
| id_02 | -2.4% (-2.7 to -2.1) | +11.5% (8.7 to 14.4) |
| id_04 | +4.8% (4.5 to 5.2) | +2.0% (0.4 to 3.5) |
| id_06 | -2.2% (-3.3 to -1.0) | +13.6% (9.5 to 17.8) |

![Fault effect by unit](figures/03_fault_effect_by_unit.png)

### 2. Drift explains faults far better than raw loudness

| Logit model | Fan pseudo R² | Fan AIC | Pump pseudo R² | Pump AIC |
|---|---|---|---|---|
| Raw loudness | 0.014 | 1,921 | 0.186 | 967 |
| Drift | **0.533** | **912** | **0.265** | **873** |

When `1 + |z|` doubles, the odds of a fault rise about 12 times for fans (95% CI: 9.2 to 16.4) and 5 times for pumps (3.7 to 6.6).

![Fault probability by distance from baseline](figures/04_fault_probability.png)

### 3. The fan result holds on unseen units

Drift scored between 0.89 and 1.00 AUC on every held-out fan. Raw loudness fell below a coin flip on two of them, the same two that get quieter when faulty. For pumps, drift ranged from 0.70 to 0.95 and lost to raw loudness on two of four units.

![AUC on held-out units](figures/05_held_out_auc.png)

### 4. One variable is competitive with larger models

We compared drift with the machine learning results from our earlier team project, using the same train and test units.

| Model | Inputs | Fan AUC | Pump AUC |
|---|---|---|---|
| Isolation Forest | 102 features | 0.442 | 0.409 |
| Logistic Regression | 102 features | 0.491 | **0.706** |
| Random Forest | 102 features | 0.836 | 0.563 |
| XGBoost | 102 features | 0.862 | 0.571 |
| Drift logit | 1 variable + healthy baseline | **0.952** | 0.697 |

This is not a like-for-like contest. Drift uses healthy recordings from the test units to set a baseline, and the team models did not.

![Model comparison](figures/07_model_comparison.png)

## Business implications

![Alarm performance](figures/06_alarm_performance.png)

- **Fans are a reasonable pilot.** The rule flagged 73% to 100% of faulty clips per unit, with false alarms between 3% and 8%.
- **Pumps need more than loudness.** The rule flagged only 20% of faulty clips on one pump.
- **Record each machine while it is healthy.** The method depends on that baseline, so recording should start at installation or after service.
- **Use alarms to prioritize inspections, not to stop a line.** If 5% of clips came from faulty machines, about 46% of fan alarms and 33% of pump alarms would be real. The 5% is our assumption, and [other rates](results/alarm_value.csv) are in the results folder.

## Limitations

- **Few machines.** Four units per type is a small base for claims about other fans or pumps.
- **Related clips.** Recordings from one unit are not fully independent, so p-values and confidence intervals are likely too optimistic.
- **Feature chosen on the same data.** We designed drift after seeing the unit-level effects. It should be confirmed on new machines.
- **Unusual fault rate.** Faulty clips make up 79% of fan and 53% of pump test data, far more than a plant would normally see. Predicted probabilities should not be read as real-world failure rates.
- **Detection, not forecasting.** The data labels clips as healthy or faulty. It does not show how early a fault could be caught.
- **No cost data.** We did not estimate savings, which would need a plant's own downtime and inspection costs.

## Repository

| Path | Contents |
|---|---|
| `loudness_regression.ipynb` | Full analysis with output |
| `loudness.py` | Python functions for features, regressions and validation |
| `data/` | Loudness by clip, and the team project's model scores |
| `figures/` | Seven charts |
| `results/` | 7 tables with regression estimates and test results |

## Run it

```bash
pip install -r requirements.txt
jupyter notebook loudness_regression.ipynb
```

**Tools:** Python, pandas, statsmodels, scikit-learn, matplotlib

## Credits

This study builds on [Machine-Fault-Detection](https://github.com/Sahmey2004/Machine-Fault-Detection) (MIT License), a team project by Sahmey Raiyan Khan, Syrena Vo and Aditya Yogesh. The loudness data and the four 102-feature model scores come from that project. The regression analysis here is a separate follow-up by Syrena Vo.

Audio source: [DCASE 2020 Challenge Task 2](https://dcase.community/challenge2020/task2-unsupervised-detection-of-anomalous-sounds).
