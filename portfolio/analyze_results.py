# Extra analysis of the team's saved results (not a new model training run).
# Portfolio extension prepared with AI assistance.
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
data_folder = folder.parent / "dcase-fault-detection"
fig_folder = folder / "figures"
fig_folder.mkdir(exist_ok=True)

# Compare the random split results with the cross-machine split
df = pd.read_csv(data_folder / "results.csv")
cols = ["Machine", "Experiment", "Model"]
assert len(df) == 16 and not df.duplicated(cols).any()
assert df["AUC-ROC"].between(0, 1).all()

results = df.pivot(index=["Machine", "Model"],
                   columns="Experiment", values="AUC-ROC").reset_index()
results.columns.name = None
results["auc_change"] = results["cross_machine"] - results["random_split"]
results["auc_drop"] = -results["auc_change"]
results = results.sort_values(["Machine", "cross_machine"], ascending=[True, False])
print(results.to_string(index=False))
results.to_csv(folder / "generalization_summary.csv", index=False, float_format="%.4f")

models = ["Logistic Regression", "Random Forest", "XGBoost", "Isolation Forest (unsup.)"]
colors = ["#187B77", "#456A9E", "#D5743B", "#9199A5"]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)

for ax, machine in zip(axes, ["fan", "pump"]):
    sub = results[results["Machine"] == machine].set_index("Model")
    for model, color in zip(models, colors):
        row = sub.loc[model]
        ax.plot([0, 1], [row["random_split"], row["cross_machine"]],
                marker="o", label=model, color=color, linewidth=2.5)
    best_auc = sub["cross_machine"].max()
    ax.set_title(f"{machine.capitalize()} | Best on unseen: {best_auc:.3f}")
    ax.axhline(.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks([0, 1], ["Random split", "Unseen units"])
    ax.set_ylim(.35, 1.04)
    ax.set_xlim(-.15, 1.15)
    ax.grid(axis="y", alpha=.15)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_ylabel("ROC-AUC")
fig.suptitle("Model performance changes when equipment is unfamiliar",
             fontsize=16, fontweight="bold")
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center",
           ncol=4, frameon=False, bbox_to_anchor=(.5, .045))
fig.text(.5, .012, "Original team results.csv | Dashed line: chance ranking at 0.50 AUC",
         ha="center", fontsize=9, color="#555555")
plt.tight_layout(rect=[0, .13, 1, .92])
plt.savefig(fig_folder / "generalization.png", dpi=180, bbox_inches="tight")
plt.close()

# Check the total and the number of files in each group
eda = pd.read_csv(data_folder / "eda_features.csv")
counts = eda.groupby(["machine", "split", "label"]).size().reset_index(name="recordings")
print("Total recordings:", counts["recordings"].sum())
counts.to_csv(folder / "dataset_inventory.csv", index=False)
assert counts["recordings"].sum() == len(eda)

# What happens if only part of the team's estimated gross savings is realized?
# These are scenario assumptions, not measured savings or AUC-based forecasts.
gross = 760650
deployment = 25800
savings = pd.DataFrame({"realized_fraction": [0, .05, .1, .25, .5, .75, 1]})
savings["gross_savings_usd"] = gross * savings["realized_fraction"]
savings["deployment_cost_usd"] = deployment
savings["net_savings_usd"] = savings["gross_savings_usd"] - deployment

print(savings)
savings.to_csv(folder / "business_sensitivity.csv", index=False, float_format="%.2f")

fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(savings["realized_fraction"] * 100, savings["net_savings_usd"] / 1000,
        "o-", color="#187B77", linewidth=2.5)
ax.axhline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Share of reported gross savings realized (%)")
ax.set_ylabel("First-year net savings ($ thousands)")
ax.set_title("Business case sensitivity: illustrative, not a forecast", fontweight="bold")
ax.text(.03, .96, "$734.9k net at 100% realization", transform=ax.transAxes,
        va="top", color="#187B77", fontweight="bold")
ax.grid(axis="y", alpha=.15)
ax.spines[["top", "right"]].set_visible(False)
fig.text(.5, .01, "Assumes fixed $25,800 deployment cost; no additional operating costs modeled.",
         ha="center", fontsize=9)
plt.tight_layout(rect=[0, .06, 1, 1])
plt.savefig(fig_folder / "business_sensitivity.png", dpi=180, bbox_inches="tight")
plt.close()
