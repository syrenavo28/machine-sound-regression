"""Portfolio extension: audit published metrics, visualize transfer, model cost scenarios.

Run from any working directory: python portfolio/analyze_results.py
Uses only the original team's saved CSV outputs; no model is retrained.
"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "dcase-fault-detection"
FIGURES = HERE / "figures"
FIGURES.mkdir(exist_ok=True)
MODELS = ["Logistic Regression", "Random Forest", "XGBoost", "Isolation Forest (unsup.)"]
MACHINES = ["fan", "pump"]
SPLITS = ["random_split", "cross_machine"]

def load_results():
    df = pd.read_csv(SOURCE / "results.csv")
    keys = ["Machine", "Experiment", "Model"]
    expected = pd.MultiIndex.from_product([MACHINES, SPLITS, MODELS], names=keys)
    if df.duplicated(keys).any() or set(df.set_index(keys).index) != set(expected):
        raise ValueError("Expected one result per machine, split, and model.")
    metrics = ["AUC-ROC", "Macro F1", "Anomaly F1"]
    if not df[metrics].apply(lambda col: col.between(0, 1).all()).all():
        raise ValueError("Missing or invalid metric.")
    return df

def summarize(df):
    wide = df.pivot(index=["Machine", "Model"], columns="Experiment", values="AUC-ROC").reset_index()
    wide.columns.name = None
    wide["auc_change"] = wide["cross_machine"] - wide["random_split"]
    wide["auc_drop"] = -wide["auc_change"]
    wide = wide.sort_values(["Machine", "cross_machine"], ascending=[True, False])
    wide.to_csv(HERE / "generalization_summary.csv", index=False, float_format="%.4f")
    return wide

def plot_generalization(wide):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
    colors = ["#187B77", "#456A9E", "#D5743B", "#9199A5"]
    labels = ["Logistic regression", "Random forest", "XGBoost", "Isolation forest"]
    for ax, machine in zip(axes, MACHINES):
        data = wide[wide.Machine.eq(machine)].set_index("Model").loc[MODELS]
        for i, (model, row) in enumerate(data.iterrows()):
            ax.plot([0, 1], [row.random_split, row.cross_machine], "o-", lw=2.5, color=colors[i], label=labels[i], markersize=6)
        ax.axhline(.5, ls="--", lw=1, color="#777777")
        winner = data.cross_machine.idxmax()
        value = data.loc[winner, "cross_machine"]
        ax.set(title=f"{machine.capitalize()} | Best on unseen: {value:.3f}", xticks=[0, 1], xticklabels=["Random split", "Unseen units"], xlim=(-.15, 1.18), ylim=(.35, 1.04))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.15)
    axes[0].set_ylabel("ROC-AUC")
    fig.suptitle("Model performance changes when equipment is unfamiliar", fontsize=16, weight="bold", y=.98)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5,.045))
    fig.text(.5,.012,"Original team results.csv | Dashed line: chance ranking at 0.50 AUC", ha="center", fontsize=9, color="#555555")
    fig.tight_layout(rect=(0,.13,1,.92))
    fig.savefig(FIGURES / "generalization.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

def audit_dataset():
    eda = pd.read_csv(SOURCE / "eda_features.csv")
    if not set(eda.label.unique()).issubset({0, 1}):
        raise ValueError("Unexpected label.")
    counts = eda.groupby(["machine", "split", "label"]).size().rename("recordings").reset_index()
    counts.to_csv(HERE / "dataset_inventory.csv", index=False)
    assert counts.recordings.sum() == len(eda)

def sensitivity():
    # Gross savings and deployment cost are scenario inputs from the academic report.
    # Realization is a hypothetical fraction of the reported gross savings, NOT a probability
    # forecast or a function of measured ROC-AUC.
    gross, deployment = 760_650, 25_800
    fractions = [0, .05, .10, .25, .50, .75, 1]
    table = pd.DataFrame({"realized_fraction": fractions})
    table["gross_savings_usd"] = table.realized_fraction * gross
    table["deployment_cost_usd"] = deployment
    table["net_savings_usd"] = table.gross_savings_usd - deployment
    table.to_csv(HERE / "business_sensitivity.csv", index=False, float_format="%.2f")
    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.plot(table.realized_fraction * 100, table.net_savings_usd / 1000, "o-", color="#187B77", lw=2.5)
    ax.axhline(0, color="#777777", lw=1, ls="--")
    ax.set(xlabel="Share of reported gross savings realized (%)", ylabel="First-year net savings ($ thousands)")
    ax.set_title("Business case sensitivity: illustrative, not a forecast", weight="bold", fontsize=14)
    ax.text(.03, .96, "$734.9k net at 100% realization", transform=ax.transAxes, va="top", weight="bold", color="#187B77")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.15)
    fig.text(.5,.01,"Assumes fixed $25,800 deployment cost; no additional operating costs modeled.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(FIGURES / "business_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

def main():
    df = load_results()
    summary = summarize(df)
    plot_generalization(summary)
    audit_dataset()
    sensitivity()
    print(summary.to_string(index=False))
    print("Portfolio CSV summaries and figures regenerated successfully.")

if __name__ == "__main__":
    main()
