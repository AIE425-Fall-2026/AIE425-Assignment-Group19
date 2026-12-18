# Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    ROOT / "results" / "section2" / "case1"
)

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. LOAD ACTUAL RESULTS
# =====================================

metrics = pd.read_csv(
    RESULTS_DIR / "evaluation_metrics.csv"
)

common = pd.read_csv(
    RESULTS_DIR / "common_evaluation.csv"
)

rankings = pd.read_csv(
    RESULTS_DIR / "ranking_comparison.csv"
)

similarities = pd.read_csv(
    RESULTS_DIR / "all_similarities.csv"
)

labels = {
    "RawCosine": "Raw Cosine",
    "MeanCenteredCosine": "Mean-Centered",
    "Pearson": "Pearson"
}

# =====================================
# 3. REUSABLE BAR CHART FUNCTION
# =====================================

def save_bar(data, column, title,
             ylabel, filename):

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        data["Method"].map(labels),
        data[column]
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=4
    )

    ax.set_title(title)
    ax.set_xlabel("Similarity Method")
    ax.set_ylabel(ylabel)

    ax.grid(axis="y", alpha=0.3)
    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 4. OVERALL MAE
# =====================================

save_bar(
    metrics,
    "MAE",
    "Overall MAE Comparison",
    "Mean Absolute Error",
    "01_mae_comparison.png"
)

# =====================================
# 5. OVERALL RMSE
# =====================================

save_bar(
    metrics,
    "RMSE",
    "Overall RMSE Comparison",
    "Root Mean Squared Error",
    "02_rmse_comparison.png"
)

# =====================================
# 6. PREDICTION COVERAGE
# =====================================

save_bar(
    metrics,
    "CoveragePercent",
    "Prediction Coverage Comparison",
    "Coverage (%)",
    "03_coverage_comparison.png"
)

# =====================================
# 7. NEIGHBOR REPLACEMENT
# =====================================

replacement = rankings.groupby(
    ["MethodA", "MethodB"]
)["ReplacementPercent"].mean().reset_index()

comparison_labels = [
    labels[a] + "\nvs.\n" + labels[b]
    for a, b in zip(
        replacement["MethodA"],
        replacement["MethodB"]
    )
]

fig, ax = plt.subplots(figsize=(9, 6))

bars = ax.bar(
    comparison_labels,
    replacement["ReplacementPercent"]
)

ax.bar_label(
    bars,
    fmt="%.2f%%",
    padding=4
)

ax.set_ylim(0, 110)
ax.set_ylabel("Neighbor Replacement (%)")
ax.set_title("Average Top-10 Neighbor Replacement")

ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "04_neighbor_replacement.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# =====================================
# 8. COMMON TEST PAIR COMPARISON
# =====================================

x = np.arange(len(common))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))

bars1 = ax.bar(
    x - width / 2,
    common["MAE"],
    width,
    label="MAE"
)

bars2 = ax.bar(
    x + width / 2,
    common["RMSE"],
    width,
    label="RMSE"
)

ax.bar_label(bars1, fmt="%.3f", padding=3)
ax.bar_label(bars2, fmt="%.3f", padding=3)

ax.set_xticks(
    x,
    common["Method"].map(labels)
)

ax.set_title("Accuracy on Common Test Pairs")
ax.set_ylabel("Prediction Error")
ax.legend()
ax.margins(y=0.15)
ax.grid(axis="y", alpha=0.3)

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "05_common_pair_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# =====================================
# 9. SIMILARITY VS COMMON RATINGS
# =====================================

for method in labels:

    valid = similarities.dropna(
        subset=[method]
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.scatter(
        valid["CommonRatings"],
        valid[method],
        alpha=0.15,
        s=5
    )

    ax.set_xscale("log")
    ax.set_xlabel("Number of Common Ratings (Log Scale)")
    ax.set_ylabel("Similarity Score")

    ax.set_title(
        labels[method] + " vs. Co-Rating Overlap"
    )

    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"06_{method}_overlap.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

# =====================================
# 10. FINAL MESSAGE
# =====================================

print("=" * 60)
print("CASE STUDY 1 VISUALIZATION")
print("=" * 60)

for file in sorted(FIGURES_DIR.glob("*.png")):
    print(file.name)

print("\nFigures saved to:", FIGURES_DIR)

print("=" * 60)
print("VISUALIZATION COMPLETED")
print("=" * 60)
