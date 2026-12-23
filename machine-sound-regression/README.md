# Machine Sound Regression

This project uses regression in Python to study whether factory fans and pumps change in loudness when they develop a fault. The data covers 2,731 labeled recordings from eight machines.

Faulty pumps were louder on all four units. Fans were mixed: two units got louder and two got quieter.

![Fault effect on loudness by unit](figures/fault_effect_by_unit.png)

## Effect of faults on loudness

I ran OLS on log loudness with robust standard errors. On average, faulty fans were 2.3% louder and faulty pumps 14.0% louder.

Then I let the effect differ by unit. For fans it ran from -2.4% to +8.7%.

## Predicting faults

Raw loudness barely works for fans. So I measured **drift**: how far a machine is from its own healthy sound, in either direction.

I fit a logistic regression on three units and tested it on the fourth, then repeated for each unit.

| Average AUC on the held-out unit | Raw loudness | Drift |
|---|---|---|
| Fans | 0.56 | **0.94** |
| Pumps | 0.69 | **0.78** |

AUC of 0.5 is a coin flip. 1.0 is perfect.

![AUC on held-out units](figures/leave_one_unit_out_auc.png)

## Limits

- Only four units per machine type, and clips from one unit are not fully independent.
- Drift needs healthy recordings from each unit first.
- I chose drift after seeing the patterns in this data, so it needs confirming on new data.
- For pumps, drift did worse than raw loudness on two of four units.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook loudness_regression.ipynb
```

## Credits

The loudness data comes from [Machine-Fault-Detection](https://github.com/Sahmey2004/Machine-Fault-Detection) (MIT License), a team project by Sahmey Raiyan Khan, Syrena Vo and Aditya Yogesh. That project compared machine learning models on 102 audio features. This one is a separate regression study of loudness.

Original audio: [DCASE 2020 Challenge Task 2](https://dcase.community/challenge2020/task2-unsupervised-detection-of-anomalous-sounds).
