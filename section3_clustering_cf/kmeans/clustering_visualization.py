# Toaa Kilany 233106085
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "section3" / "part1"

FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_K = 5

# ==========================================
# 2. LOAD RESULTS
# ==========================================

metrics = pd.read_csv(
    RESULTS_DIR / "clustering_metrics.csv"
)

assignments = pd.read_csv(
    RESULTS_DIR / "cluster_assignments.csv"
)

profiles = pd.read_csv(
    RESULTS_DIR / "cluster_profiles.csv"
)

features = pd.read_csv(
    RESULTS_DIR / "standardized_user_features.csv"
)

centroids = pd.read_csv(
    RESULTS_DIR / "cluster_centroids.csv"
)

history = pd.read_csv(
    RESULTS_DIR / "kmeans_convergence_history.csv"
)

K_VALUES = sorted(metrics["K"].unique())

# ==========================================
# 3. REUSABLE SAVE FUNCTION
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 4. ELBOW CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    metrics["K"],
    metrics["WCSS"],
    marker="o",
    linewidth=2
)

ax.set_xticks(K_VALUES)

ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("WCSS")
ax.set_title("Elbow Curve for K-means")

ax.grid(alpha=0.3)

save_figure(fig, "elbow_curve.png")


# ==========================================
# 5. SILHOUETTE SCORE
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(
    metrics["K"],
    metrics["SilhouetteScore"],
    marker="o",
    linewidth=2
)

best = metrics.loc[
    metrics["SilhouetteScore"].idxmax()
]

ax.scatter(
    best["K"],
    best["SilhouetteScore"],
    color="red",
    s=90,
    label="Highest Silhouette"
)

ax.set_xticks(K_VALUES)

ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Silhouette Score")
ax.set_title("Silhouette Score vs. Number of Clusters")

ax.legend()
ax.grid(alpha=0.3)

save_figure(fig, "silhouette_scores.png")


# ==========================================
# 6. CLUSTER SIZE COMPARISON
# ==========================================

fig, ax = plt.subplots(figsize=(10, 5))

x = np.arange(len(metrics))

width = 0.25

ax.bar(
    x - width,
    metrics["MinClusterSize"],
    width,
    label="Minimum"
)

ax.bar(
    x,
    metrics["MeanClusterSize"],
    width,
    label="Mean"
)

ax.bar(
    x + width,
    metrics["MaxClusterSize"],
    width,
    label="Maximum"
)

ax.set_xticks(x, metrics["K"])

ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Number of Users")
ax.set_title("Cluster Size Comparison")

ax.legend()
ax.grid(axis="y", alpha=0.3)

save_figure(fig, "cluster_size_comparison.png")


# ==========================================
# 7. CLUSTER SIZE DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

size_groups = [

    profiles.loc[
        profiles["K"] == k,
        "ClusterSize"
    ].to_numpy()

    for k in K_VALUES

]

ax.boxplot(size_groups)

ax.set_xticks(
    np.arange(1, len(K_VALUES) + 1),
    K_VALUES
)

ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Cluster Size")
ax.set_title("Distribution of Cluster Sizes")

ax.grid(axis="y", alpha=0.3)

save_figure(fig, "cluster_size_distribution.png")


# ==========================================
# 8. SELECTED K ASSIGNMENTS
# ==========================================

selected_assignments = assignments[
    assignments["K"] == SELECTED_K
].copy()

selected_profiles = profiles[
    profiles["K"] == SELECTED_K
].sort_values("Cluster").copy()

selected_centroids = centroids[
    centroids["K"] == SELECTED_K
].copy()

selected_features = selected_assignments.merge(
    features,
    on="UserID",
    how="inner",
    validate="one_to_one"
)

assert len(selected_features) == len(features)

assert selected_profiles["ClusterSize"].sum() == len(features)


# ==========================================
# 9. SELECTED CLUSTER SIZES
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    selected_profiles["Cluster"].astype(str),
    selected_profiles["ClusterSize"]
)

ax.bar_label(
    bars,
    padding=3
)

ax.set_xlabel("Cluster ID")
ax.set_ylabel("Number of Users")

ax.set_title(
    f"Cluster Sizes for K = {SELECTED_K}"
)

ax.margins(y=0.15)

save_figure(fig, "selected_cluster_sizes.png")


# ==========================================
# 10. THREE-DIMENSIONAL CLUSTER PLOT
# ==========================================

fig = plt.figure(figsize=(10, 8))

ax = fig.add_subplot(
    111,
    projection="3d"
)

for cluster in sorted(
    selected_features["Cluster"].unique()
):

    group = selected_features[
        selected_features["Cluster"] == cluster
    ]

    ax.scatter(

        group["Z_MeanRating"],

        group["Z_LogRatingCount"],

        group["Z_RatingStd"],

        s=10,

        alpha=0.45,

        label=f"Cluster {cluster}"

    )

ax.scatter(

    selected_centroids["Z_MeanRating"],

    selected_centroids["Z_LogRatingCount"],

    selected_centroids["Z_RatingStd"],

    color="black",

    marker="X",

    s=150,

    label="Centroids"

)

ax.set_xlabel("Z-Mean Rating")
ax.set_ylabel("Z-Log Rating Count")
ax.set_zlabel("Z-Rating Std")

ax.set_title(
    f"3D User Clustering for K = {SELECTED_K}"
)

ax.legend()

save_figure(fig, "selected_clusters_3D.png")


# ==========================================
# 11. TWO-DIMENSIONAL PROJECTIONS
# ==========================================

feature_pairs = [

    (
        "Z_MeanRating",
        "Z_LogRatingCount",
        "Mean Rating vs. Activity"
    ),

    (
        "Z_MeanRating",
        "Z_RatingStd",
        "Mean Rating vs. Rating Variability"
    ),

    (
        "Z_LogRatingCount",
        "Z_RatingStd",
        "Activity vs. Rating Variability"
    )

]

for index, (x_column, y_column, title) in enumerate(
    feature_pairs, start=1
):

    fig, ax = plt.subplots(figsize=(9, 6))

    for cluster in sorted(
        selected_features["Cluster"].unique()
    ):

        group = selected_features[
            selected_features["Cluster"] == cluster
        ]

        ax.scatter(

            group[x_column],

            group[y_column],

            s=12,

            alpha=0.45,

            label=f"Cluster {cluster}"

        )

    ax.scatter(

        selected_centroids[x_column],

        selected_centroids[y_column],

        color="black",

        marker="X",

        s=130,

        label="Centroids"

    )

    ax.set_xlabel(x_column)
    ax.set_ylabel(y_column)
    ax.set_title(title)

    ax.legend()
    ax.grid(alpha=0.2)

    save_figure(
        fig,
        f"cluster_projection_{index}.png"
    )


# ==========================================
# 12. SELECTED CLUSTER PROFILES
# ==========================================

profile_columns = [

    "MeanRating",

    "MeanRatingCount",

    "MeanRatingStd"

]

for column in profile_columns:

    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(

        selected_profiles["Cluster"].astype(str),

        selected_profiles[column]

    )

    ax.bar_label(

        bars,

        fmt="%.2f",

        padding=3

    )

    ax.set_xlabel("Cluster ID")
    ax.set_ylabel(column)

    ax.set_title(
        f"{column} by Cluster (K={SELECTED_K})"
    )

    ax.margins(y=0.15)

    save_figure(
        fig,
        f"cluster_profile_{column}.png"
    )


# ==========================================
# 13. SILHOUETTE DISTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(9, 7))

y_lower = 10

for cluster in sorted(
    selected_assignments["Cluster"].unique()
):

    scores = np.sort(

        selected_assignments.loc[

            selected_assignments["Cluster"] == cluster,

            "Silhouette"

        ].to_numpy()

    )

    y_upper = y_lower + len(scores)

    ax.fill_betweenx(

        np.arange(y_lower, y_upper),

        0,

        scores,

        alpha=0.7,

        label=f"Cluster {cluster}"

    )

    y_lower = y_upper + 10

mean_silhouette = selected_assignments[
    "Silhouette"
].mean()

ax.axvline(

    mean_silhouette,

    color="red",

    linestyle="--",

    label="Mean silhouette"

)

ax.set_xlim(-1, 1)

ax.set_xlabel("Individual Silhouette Score")
ax.set_ylabel("Users")

ax.set_title(
    f"Silhouette Distribution for K = {SELECTED_K}"
)

ax.legend()

save_figure(fig, "silhouette_distribution.png")


# ==========================================
# 14. CONVERGENCE HISTORY
# ==========================================

fig, ax = plt.subplots(figsize=(10, 6))

for k in K_VALUES:

    group = history[
        history["K"] == k
    ].sort_values("Iteration")

    ax.plot(

        group["Iteration"],

        group["WCSS"],

        label=f"K = {k}"

    )

ax.set_xlabel("Iteration")
ax.set_ylabel("WCSS")
ax.set_title("K-means Convergence History")

ax.legend()
ax.grid(alpha=0.3)

save_figure(fig, "convergence_history.png")


# ==========================================
# 15. COMPUTATIONAL TIME
# ==========================================

fig, ax = plt.subplots(figsize=(9, 5))

ax.plot(

    metrics["K"],

    metrics["ClusteringTimeSeconds"],

    marker="o",

    label="K-means"

)

ax.plot(

    metrics["K"],

    metrics["SilhouetteTimeSeconds"],

    marker="s",

    label="Silhouette calculation"

)

ax.set_xticks(K_VALUES)

ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Runtime (seconds)")
ax.set_title("Clustering Computational Time")

ax.legend()
ax.grid(alpha=0.3)

save_figure(fig, "clustering_runtime.png")


# ==========================================
# 16. SAVE SELECTED CLUSTER RESULTS
# ==========================================

selected_profiles.to_csv(

    RESULTS_DIR / "selected_cluster_profiles.csv",

    index=False

)

selected_assignments.to_csv(

    RESULTS_DIR / "selected_cluster_assignments.csv",

    index=False

)

selection = pd.DataFrame([{

    "SelectedK": SELECTED_K,

    "SelectionCriterion":
        "Highest silhouette with adequate cluster sizes",

    "SilhouetteScore":
        mean_silhouette,

    "WCSS":
        metrics.loc[
            metrics["K"] == SELECTED_K,
            "WCSS"
        ].iloc[0],

    "MinClusterSize":
        selected_profiles["ClusterSize"].min(),

    "MaxClusterSize":
        selected_profiles["ClusterSize"].max()

}])

selection.to_csv(

    RESULTS_DIR / "selected_k_clustering.csv",

    index=False

)


# ==========================================
# 17. PRINT FINAL RESULTS
# ==========================================

print("=" * 60)

print("SECTION 3 - CLUSTERING VISUALIZATION")

print("=" * 60)

print("\nSelected K:", SELECTED_K)

print("\n--- SELECTED CLUSTER PROFILES ---")

print(

    selected_profiles.round(4)

    .to_string(index=False)

)

print("\n--- K SELECTION SUMMARY ---")

print(

    selection.round(4)

    .to_string(index=False)

)

print("\n--- GENERATED FIGURES ---")

files = sorted(FIGURES_DIR.glob("*.png"))

for file in files:

    print(file.name)

print("\nTotal figures:", len(files))

print("Figures saved to:", FIGURES_DIR)

print("=" * 60)

print("CLUSTERING VISUALIZATION COMPLETED")

print("=" * 60)
