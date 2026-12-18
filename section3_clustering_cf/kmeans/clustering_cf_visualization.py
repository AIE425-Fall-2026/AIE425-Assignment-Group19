# Toaa Kilany 223106085
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "section3" / "part1"

FIGURES_DIR = RESULTS_DIR / "cf_figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_K = 5

# ==========================================
# 2. LOAD RESULTS
# ==========================================

metrics = pd.read_csv(
    RESULTS_DIR / "clustering_cf_metrics.csv"
)

quality = pd.read_csv(
    RESULTS_DIR / "clustering_vs_recommendation_quality.csv"
)

search = pd.read_csv(
    RESULTS_DIR / "cluster_search_space_summary.csv"
)

runtime = pd.read_csv(
    RESULTS_DIR / "clustering_cf_runtime.csv"
)

performance = pd.read_csv(
    RESULTS_DIR / "selected_cluster_performance.csv"
)

matched = pd.read_csv(
    RESULTS_DIR / "global_cluster_matched_metrics.csv"
)

K_VALUES = sorted(
    metrics.loc[
        metrics["Model"] == "ClusterCF",
        "K"
    ].unique()
)

# ==========================================
# 3. REUSABLE FUNCTIONS
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def comparison_chart(split, column, ylabel):

    data = metrics[
        metrics["Split"] == split
    ]

    global_value = data.loc[
        data["Model"] == "GlobalCF",
        column
    ].iloc[0]

    clustered = data[
        data["Model"] == "ClusterCF"
    ].sort_values("K")

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        clustered["K"],
        clustered[column],
        marker="o",
        linewidth=2,
        label="Cluster CF"
    )

    ax.axhline(
        global_value,
        linestyle="--",
        color="red",
        label="Global CF"
    )

    ax.set_xticks(K_VALUES)

    ax.set_xlabel("Number of Clusters (K)")

    ax.set_ylabel(ylabel)

    ax.set_title(
        f"{split} {ylabel}: Global vs. Cluster CF"
    )

    ax.legend()

    ax.grid(alpha=0.3)

    save_figure(
        fig,
        f"{split.lower()}_{column}.png"
    )


# ==========================================
# 4. ACCURACY AND COVERAGE
# ==========================================

for split in ["Validation", "Test"]:

    for column, ylabel in [

        ("MAE", "MAE"),

        ("RMSE", "RMSE"),

        ("CoveragePercent", "Coverage (%)")

    ]:

        comparison_chart(
            split,
            column,
            ylabel
        )


# ==========================================
# 5. SEARCH SPACE REDUCTION
# ==========================================

search = search.sort_values("K")

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(

    search["K"],

    search["MeanPotentialReductionPercent"],

    marker="o",

    label="Potential candidates"

)

ax.plot(

    search["K"],

    search["MeanEligiblePairReductionPercent"],

    marker="s",

    label="Overlap-eligible pairs"

)

ax.set_xticks(K_VALUES)

ax.set_xlabel("Number of Clusters (K)")

ax.set_ylabel("Search Space Reduction (%)")

ax.set_title("Search Space Reduction by Clustering")

ax.legend()

ax.grid(alpha=0.3)

save_figure(
    fig,
    "search_space_reduction.png"
)


# ==========================================
# 6. CANDIDATE COUNT COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.bar(

    search["K"].astype(str),

    search["MeanClusterCandidates"],

    label="Cluster CF"

)

ax.axhline(

    search["MeanGlobalCandidates"].iloc[0],

    color="red",

    linestyle="--",

    label="Global CF"

)

ax.set_xlabel("Number of Clusters (K)")

ax.set_ylabel("Mean Potential Candidates")

ax.set_title("Candidate Search Space Comparison")

ax.legend()

save_figure(
    fig,
    "candidate_comparison.png"
)


# ==========================================
# 7. PREDICTION RUNTIME
# ==========================================

test_runtime = runtime[
    runtime["Split"] == "Test"
].sort_values("K")

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(

    test_runtime["K"],

    test_runtime["PredictionTimeSeconds"],

    marker="o",

    label="Cluster CF"

)

ax.axhline(

    test_runtime["GlobalPredictionTime"].iloc[0],

    color="red",

    linestyle="--",

    label="Global CF"

)

ax.set_xticks(K_VALUES)

ax.set_xlabel("Number of Clusters (K)")

ax.set_ylabel("Prediction Time (seconds)")

ax.set_title("Test Prediction Runtime Comparison")

ax.legend()

ax.grid(alpha=0.3)

save_figure(
    fig,
    "prediction_runtime.png"
)


# ==========================================
# 8. PREDICTION SPEEDUP
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(

    test_runtime["K"].astype(str),

    test_runtime["PredictionSpeedup"]

)

ax.bar_label(
    bars,
    fmt="%.2fx",
    padding=3
)

ax.set_xlabel("Number of Clusters (K)")

ax.set_ylabel("Speedup (times)")

ax.set_title("Prediction Speedup Relative to Global CF")

ax.margins(y=0.15)

save_figure(
    fig,
    "prediction_speedup.png"
)


# ==========================================
# 9. CLUSTERING QUALITY VS RECOMMENDATION
# ==========================================

test_quality = quality[
    quality["Split"] == "Test"
].sort_values("K")

for column in ["WCSS", "SilhouetteScore"]:

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(

        test_quality[column],

        test_quality["MAE"],

        s=80

    )

    for row in test_quality.itertuples():

        ax.annotate(

            f"K={row.K}",

            (
                getattr(row, column),
                row.MAE
            ),

            xytext=(6, 6),

            textcoords="offset points"

        )

    ax.set_xlabel(column)

    ax.set_ylabel("Test MAE")

    ax.set_title(
        f"{column} vs. Recommendation Quality"
    )

    ax.margins(x=0.15, y=0.15)

    ax.grid(alpha=0.3)

    save_figure(
        fig,
        f"{column}_vs_MAE.png"
    )


# ==========================================
# 10. ACCURACY VS COMPUTATIONAL COST
# ==========================================

tradeoff = test_quality.merge(

    test_runtime[[
        "K",
        "PredictionTimeSeconds"
    ]],

    on="K",

    suffixes=("", "_Runtime")

)

global_test = metrics[

    (metrics["Model"] == "GlobalCF")

    & (metrics["Split"] == "Test")

].iloc[0]

fig, ax = plt.subplots(figsize=(9, 6))

ax.scatter(

    tradeoff["PredictionTimeSeconds"],

    tradeoff["MAE"],

    s=85,

    label="Cluster CF"

)

for row in tradeoff.itertuples():

    ax.annotate(

        f"K={row.K}",

        (
            row.PredictionTimeSeconds,
            row.MAE
        ),

        xytext=(5, 6),

        textcoords="offset points"

    )

ax.scatter(

    global_test["PredictionTimeSeconds"],

    global_test["MAE"],

    marker="X",

    color="red",

    s=140,

    label="Global CF"

)

ax.set_xlabel("Prediction Runtime (seconds)")

ax.set_ylabel("Test MAE")

ax.set_title("Accuracy versus Computational Cost")

ax.legend()

ax.grid(alpha=0.3)

save_figure(
    fig,
    "accuracy_runtime_tradeoff.png"
)


# ==========================================
# 11. CLUSTER-LEVEL PERFORMANCE
# ==========================================

performance = performance.sort_values("Cluster")

for column, ylabel in [

    ("MAE", "MAE"),

    ("RMSE", "RMSE"),

    ("CoveragePercent", "Coverage (%)")

]:

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(

        performance["Cluster"].astype(str),

        performance[column]

    )

    ax.bar_label(

        bars,

        fmt="%.3f",

        padding=3

    )

    ax.set_xlabel("Cluster ID")

    ax.set_ylabel(ylabel)

    ax.set_title(
        f"Cluster-Level {ylabel} (K={SELECTED_K})"
    )

    ax.margins(y=0.15)

    save_figure(
        fig,
        f"cluster_level_{column}.png"
    )


# ==========================================
# 12. ACTUAL NEIGHBOR EVIDENCE
# ==========================================

comparison_chart(

    "Test",

    "MeanUsedNeighbors",

    "Mean Used Neighbors"

)


# ==========================================
# 13. MATCHED-PAIR ACCURACY
# ==========================================

test_matched = matched[
    matched["Split"] == "Test"
].sort_values("K")

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(

    test_matched["K"],

    test_matched["GlobalMAE"],

    marker="o",

    label="Global CF on matched pairs"

)

ax.plot(

    test_matched["K"],

    test_matched["ClusterMAE"],

    marker="s",

    label="Cluster CF on matched pairs"

)

ax.set_xticks(K_VALUES)

ax.set_xlabel("Number of Clusters (K)")

ax.set_ylabel("MAE")

ax.set_title("Matched Test Pair Accuracy Comparison")

ax.legend()

ax.grid(alpha=0.3)

save_figure(
    fig,
    "matched_pair_accuracy.png"
)


# ==========================================
# 14. PREDICTION CHANGE DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(test_matched))

total = test_matched["CommonPairs"]

improved = (

    test_matched["ImprovedPredictions"]

    / total * 100

)

worsened = (

    test_matched["WorsenedPredictions"]

    / total * 100

)

unchanged = (

    test_matched["UnchangedPredictions"]

    / total * 100

)

ax.bar(

    x,

    improved,

    color="seagreen",

    label="Improved"

)

ax.bar(

    x,

    worsened,

    bottom=improved,

    color="indianred",

    label="Worsened"

)

ax.bar(

    x,

    unchanged,

    bottom=improved + worsened,

    color="lightgray",

    label="Unchanged"

)

ax.set_xticks(x, test_matched["K"])

ax.set_xlabel("Number of Clusters (K)")

ax.set_ylabel("Percentage of Matched Predictions")

ax.set_title("Prediction Changes After Clustering")

ax.legend()

save_figure(
    fig,
    "prediction_change_distribution.png"
)


# ==========================================
# 15. FINAL OUTPUT
# ==========================================

print("=" * 60)

print("CLUSTERING-BASED CF VISUALIZATION")

print("=" * 60)

files = sorted(FIGURES_DIR.glob("*.png"))

for file in files:

    print(file.name)

print("\nTotal figures:", len(files))

print("Figures saved to:", FIGURES_DIR)

print("=" * 60)

print("CLUSTERING-BASED CF VISUALIZATION COMPLETED")

print("=" * 60)
