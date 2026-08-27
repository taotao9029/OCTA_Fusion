from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

out_dir = Path("./output")

modes = ["full", "wo_frame", "wo_stat"]
labels = {
    "full": "Full (3DCNN + Stat)",
    "wo_frame": "Stat only",
    "wo_stat": "3DCNN only",
}

summary = pd.read_csv(
    out_dir.parent / "ablation_pooled_outer_test_metrics.csv"
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for mode in modes:
    roc_file = out_dir / f"{mode}_roc_curve.csv"
    pr_file = out_dir / f"{mode}_pr_curve.csv"

    roc = pd.read_csv(roc_file)
    pr = pd.read_csv(pr_file)

    row = summary[summary["ablation"] == mode].iloc[0]
    auc = row["auc"]
    prauc = row["prauc"]

    axes[0].plot(
        roc["fpr"],
        roc["tpr"],
        linewidth=2,
        label=f"{labels[mode]} (AUC={auc:.3f})"
    )

    axes[1].plot(
        pr["recall"],
        pr["precision"],
        linewidth=2,
        label=f"{labels[mode]} (PR-AUC={prauc:.3f})"
    )

axes[0].plot([0, 1], [0, 1], "--", color="gray")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].set_title("ROC Curves")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].set_title("Precision-Recall Curves")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(out_dir/"ablation_roc_pr_replot1.png", dpi=300)
plt.savefig( out_dir/"ablation_roc_pr_replot1.pdf")
plt.show()