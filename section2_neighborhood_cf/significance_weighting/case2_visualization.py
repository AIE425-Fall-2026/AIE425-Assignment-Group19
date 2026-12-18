#Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =====================================
# 1. PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "section2" / "case2"

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# =====================================
# 2. LOAD RESULTS
# =====================================

metrics = pd.read_csv(
    RESULTS_DIR / "discount_metrics.csv"
)

replacement = pd.read_csv(
    RESULTS_DIR / "replacement_summary.csv"
)

overlap = pd.read_csv(
    RESULTS_DIR / "neighbor_overlap_summary.csv"
)

negative = pd.read_csv(
    RESULTS_DIR / "negative_similarity_analysis.csv"
)

changes = pd.read_csv(
    RESULTS_DIR / "prediction_change_summary.csv"
)

selected = pd.read_csv(
    RESULTS_DIR / "selected_beta_test_results.csv"
)

labels = {
    "RawCosine": "Raw Cosine",
    "MeanCenteredCosine": "Mean-Centered Cosine",
    "Pearson": "Pearson"
}

BETAS = [0, 5, 10, 20, 40]

# =====================================
# 3. REUSABLE LINE CHART
# =====================================

def line_chart(data, column, title, ylabel, filename):

    fig, ax = plt.subplots(figsize=(9, 5))

    for method, label in labels.items():

        group = data[
            data["Method"] == method
        ].sort_values("Beta")

        group = group.dropna(subset=[column])

        if group.empty:
            continue

        ax.plot(
            group["Beta"],
            group[column],
            marker="o",
            label=label
        )

    ax.set_xticks(BETAS)

    ax.set_xlabel("Discount Threshold (Beta)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)

    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 4. VALIDATION AND TEST METRICS
# =====================================

for split in ["Validation", "Test"]:

    data = metrics[
        metrics["Split"] == split
    ]

    for column in [
        "MAE",
        "RMSE",
        "CoveragePercent"
    ]:

        ylabel = (
            "Coverage (%)"
            if column == "CoveragePercent"
            else column
        )

        line_chart(
            data,
            column,
            f"{split} {ylabel} vs. Beta",
            ylabel,
            f"{split.lower()}_{column}.png"
        )


# =====================================
# 5. NEIGHBOR REPLACEMENT
# =====================================

baseline_rows = pd.DataFrame({
    "Method": list(labels.keys()),
    "Beta": [0, 0, 0],
    "ReplacementPercent": [0, 0, 0]
})

replacement = pd.concat(
    [baseline_rows, replacement],
    ignore_index=True
)

line_chart(
    replacement,
    "ReplacementPercent",
    "Global Top-10 Neighbor Replacement",
    "Replacement (%)",
    "neighbor_replacement.png"
)


# =====================================
# 6. MEAN CO-RATING OVERLAP
# =====================================

line_chart(
    overlap,
    "MeanCommonRatings",
    "Global Top-10 Mean Co-Rating Overlap",
    "Mean Common Ratings",
    "neighbor_overlap.png"
)


# =====================================
# 7. NEGATIVE SIMILARITY MAGNITUDE
# =====================================

negative = negative[
    negative["NegativePairs"] > 0
].copy()

baseline_negative = (
    negative.groupby("Method", as_index=False)
    ["MeanOriginalMagnitude"].first()
)

baseline_negative["Beta"] = 0

baseline_negative = baseline_negative.rename(
    columns={
        "MeanOriginalMagnitude":
            "MeanDiscountedMagnitude"
    }
)

negative = pd.concat(
    [baseline_negative, negative],
    ignore_index=True
)

line_chart(
    negative,
    "MeanDiscountedMagnitude",
    "Effect of Discounting on Negative Similarities",
    "Mean Absolute Similarity",
    "negative_similarity.png"
)


# =====================================
# 8. BEFORE AND AFTER ACCURACY
# =====================================

for metric in ["MAE", "RMSE"]:

    x = np.arange(len(selected))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5))

    bars1 = ax.bar(
        x - width / 2,
        selected["Baseline" + metric],
        width,
        label="Before Discounting"
    )

    bars2 = ax.bar(
        x + width / 2,
        selected[metric],
        width,
        label="After Discounting"
    )

    ax.bar_label(
        bars1,
        fmt="%.3f",
        padding=3
    )

    ax.bar_label(
        bars2,
        fmt="%.3f",
        padding=3
    )

    ax.set_xticks(
        x,
        selected["Method"].map(labels)
    )

    ax.set_ylabel(metric)

    ax.set_title(
        f"Test {metric}: Before and After Discounting"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / f"before_after_{metric}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# =====================================
# 9. PREDICTION CHANGE DISTRIBUTION
# =====================================

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(changes))

total = changes["TotalComparedPredictions"]

improved = (
    changes["ImprovedPredictions"] / total * 100
)

worsened = (
    changes["WorsenedPredictions"] / total * 100
)

unchanged = (
    changes["UnchangedPredictions"] / total * 100
)

ax.bar(
    x,
    improved,
    label="Improved",
    color="seagreen"
)

ax.bar(
    x,
    worsened,
    bottom=improved,
    label="Worsened",
    color="indianred"
)

ax.bar(
    x,
    unchanged,
    bottom=improved + worsened,
    label="Unchanged",
    color="lightgray"
)

ax.set_xticks(
    x,
    changes["Method"].map(labels)
)

ax.set_ylabel("Percentage of Predictions (%)")
ax.set_title("Prediction Changes After Discounting")
ax.set_ylim(0, 110)
ax.legend()

fig.tight_layout()

fig.savefig(
    FIGURES_DIR / "prediction_change_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

# =====================================
# 10. FINAL OUTPUT
# =====================================

print("=" * 60)
print("CASE STUDY 2 - VISUALIZATION")
print("=" * 60)

files = sorted(FIGURES_DIR.glob("*.png"))

for file in files:
    print(file.name)

print("\nTotal figures:", len(files))
print("Figures saved to:", FIGURES_DIR)

print("=" * 60)
print("CASE STUDY 2 - VISUALIZATION COMPLETED")
print("=" * 60)
