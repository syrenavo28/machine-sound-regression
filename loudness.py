"""Regression helpers for the machine loudness study."""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score


def load_clips(path="data/rms_by_clip.csv"):
    """Return (healthy baseline clips, labeled test clips) with log loudness and drift."""
    df = pd.read_csv(path)
    df["log_rms"] = np.log(df["rms"])
    healthy = df[df["split"] == "train"].copy()
    base = (healthy.groupby(["machine", "machine_id"])["log_rms"]
            .agg(base_mean="mean", base_std="std").reset_index())
    test = df[df["split"] == "test"].merge(base, on=["machine", "machine_id"])
    test["z"] = (test["log_rms"] - test["base_mean"]) / test["base_std"]
    test["drift"] = np.log1p(test["z"].abs())
    return healthy, test


def pct(b):
    """Convert a log-outcome coefficient to a percent change."""
    return 100 * (np.exp(b) - 1)


def ols_specs(g):
    """Pooled, unit fixed effects, and interaction OLS with HC3 errors."""
    formulas = {"Pooled": "log_rms ~ label",
                "Unit fixed effects": "log_rms ~ label + C(machine_id)",
                "Fault x unit interaction": "log_rms ~ label * C(machine_id)"}
    return {name: smf.ols(f, data=g).fit(cov_type="HC3") for name, f in formulas.items()}


def interaction_test(model):
    """F-test that the fault effect is the same in every unit."""
    terms = [t for t in model.params.index if t.startswith("label:")]
    f = model.f_test(", ".join(f"{t} = 0" for t in terms))
    return float(f.fvalue), float(f.pvalue)


def effect_by_unit(test):
    rows = []
    for (machine, unit), g in test.groupby(["machine", "machine_id"]):
        m = smf.ols("log_rms ~ label", data=g).fit(cov_type="HC3")
        low, high = m.conf_int().loc["label"]
        rows.append([machine, unit, len(g), pct(m.params["label"]), pct(low), pct(high), m.pvalues["label"]])
    return pd.DataFrame(rows, columns=["machine", "unit", "clips", "effect_pct", "ci_low", "ci_high", "p_value"])


def leave_one_unit_out(test, target_false_alarm=0.05):
    """Fit on three units, score the fourth. The alarm threshold also comes from the three."""
    rows = []
    for machine, g in test.groupby("machine"):
        for unit in sorted(g["machine_id"].unique()):
            train, held = g[g["machine_id"] != unit], g[g["machine_id"] == unit]
            raw = smf.logit("label ~ log_rms", data=train).fit(disp=0)
            drift = smf.logit("label ~ drift", data=train).fit(disp=0)
            p = drift.predict(held)
            cut = drift.predict(train[train["label"] == 0]).quantile(1 - target_false_alarm)
            rows.append([machine, unit,
                         roc_auc_score(held["label"], raw.predict(held)),
                         roc_auc_score(held["label"], p),
                         (p[held["label"] == 1] > cut).mean(),
                         (p[held["label"] == 0] > cut).mean()])
    return pd.DataFrame(rows, columns=["machine", "unit", "auc_raw_loudness", "auc_drift",
                                       "faults_caught", "false_alarm_rate"])
