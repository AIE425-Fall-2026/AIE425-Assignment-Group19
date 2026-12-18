# Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "section2" / "case3"
LABELS = {
    "RawCosine": "Raw Cosine",
    "MeanCenteredCosine": "Mean-Centered Cosine",
    "Pearson": "Pearson"
}
K_VALUES = [5, 10, 20, 40]

def main(results_dir=RESULTS_DIR):
    figures = results_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(results_dir / "neighborhood_metrics.csv")
    evidence = pd.read_csv(results_dir / "neighbor_evidence_summary.csv")
    worsened = pd.read_csv(results_dir / "worsened_user_examples.csv")
    predictions = pd.read_csv(results_dir / "neighborhood_predictions.csv")
    files = []

    def save(fig, filename):
        fig.tight_layout()
        fig.savefig(figures / filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
        files.append(filename)

    def line_chart(data, column, title, ylabel, filename):
        fig, ax = plt.subplots(figsize=(9, 5))
        for method, label in LABELS.items():
            group = data[data["Method"] == method].sort_values("K")
            ax.plot(group["K"], group[column], marker="o", label=label)
        ax.set_xticks(K_VALUES)
        ax.set_xlabel("Neighborhood size (k)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if column.endswith("Percent"):
            ax.set_ylim(0, 105)
        ax.grid(alpha=0.3)
        ax.legend()
        save(fig, filename)

    for split in ["Validation", "Test"]:
        data = metrics[metrics["Split"] == split]
        for metric in ["MAE", "RMSE", "CoveragePercent"]:
            ylabel = "Coverage (%)" if metric == "CoveragePercent" else metric
            line_chart(data, metric, f"{split}: {ylabel} vs. neighborhood size",
                       ylabel, f"{split.lower()}_{metric}.png")

    test_evidence = evidence[evidence["Split"] == "Test"]
    line_chart(test_evidence, "MeanUsedNeighbors",
               "Actual contributing neighbors vs. neighborhood size",
               "Mean contributing neighbors", "neighbor_evidence.png")
    line_chart(test_evidence, "FullNeighborhoodPercent",
               "Test predictions using all k neighbors",
               "Full neighborhoods (%)", "full_neighborhood.png")

    x = np.arange(len(worsened))
    fig, ax = plt.subplots(figsize=(10, 5))
    a = ax.bar(x - .18, worsened["MAE_Small"], .36, label="Smaller k")
    b = ax.bar(x + .18, worsened["MAE_Large"], .36, label="Larger k")
    ax.bar_label(a, fmt="%.3f", padding=3)
    ax.bar_label(b, fmt="%.3f", padding=3)
    ax.set_xticks(x, [f"User {u}\n{k1} to {k2}" for u,k1,k2 in
                     zip(worsened.UserID,worsened.SmallK,worsened.LargeK)])
    ax.set_ylabel("User-level MAE")
    ax.set_title("Users whose prediction accuracy worsened")
    ax.legend()
    ax.margins(y=.18)
    save(fig, "worsened_users.png")

    # Select one film with the largest error increase for each user example.
    test = predictions[predictions["Split"] == "Test"].copy()
    test["AbsoluteError"] = (test.ActualRating-test.PredictedRating).abs()
    rows = []
    for row in worsened.itertuples():
        group = test[(test.Method == row.Method) & (test.UserID == row.UserID)]
        small = group[group.K == row.SmallK]
        large = group[group.K == row.LargeK]
        paired = small.merge(large, on=["UserID","MovieID","Method","ActualRating"],
                             suffixes=("_Small","_Large"))
        paired["ErrorIncrease"] = paired.AbsoluteError_Large-paired.AbsoluteError_Small
        paired = paired[paired.ErrorIncrease > 0].sort_values(
            ["ErrorIncrease","MovieID"], ascending=[False,True])
        if not paired.empty:
            rows.append(paired.iloc[0])
    if rows:
        examples = pd.DataFrame(rows)
        columns = ["UserID","MovieID","Method","ActualRating","K_Small","K_Large",
                   "PredictedRating_Small","PredictedRating_Large","UsedNeighbors_Small",
                   "UsedNeighbors_Large","AbsoluteError_Small","AbsoluteError_Large","ErrorIncrease"]
        examples[columns].to_csv(results_dir / "detailed_rating_examples.csv", index=False)
        fig, ax = plt.subplots(figsize=(10, 5))
        x = np.arange(len(examples))
        for offset, col, label in [(-.25,"ActualRating","Actual"),
                                   (0,"PredictedRating_Small","Smaller k"),
                                   (.25,"PredictedRating_Large","Larger k")]:
            ax.bar(x+offset, examples[col], .25, label=label)
        ax.set_xticks(x, [f"User {u}\nMovie {i}" for u,i in zip(examples.UserID,examples.MovieID)])
        ax.set_ylim(0, 5.5)
        ax.set_ylabel("Rating")
        ax.set_title("Individual prediction failures as k increases")
        ax.legend()
        save(fig,"detailed_rating_examples.png")

    print("="*60)
    print("CASE STUDY 3 - VISUALIZATION")
    print("="*60)
    for name in files:
        print(name)
    print("Total figures:", len(files))
    print("Figures saved to:", figures)
    print("CASE STUDY 3 - VISUALIZATION COMPLETED")

if __name__ == "__main__":
    main()
