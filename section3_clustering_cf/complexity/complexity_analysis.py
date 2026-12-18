# Ali Emad 223102707

from pathlib import Path
import sys
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset" / "processed"
SECTION2_DIR = ROOT / "results" / "section2" / "case1"
CLUSTER_FILE = (
    ROOT
    / "results"
    / "section3_clustering_cf"
    / "kmeans"
    / "cluster_assignments.csv"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "section3_clustering_cf"
    / "complexity"
)

PLOTS_DIR = RESULTS_DIR / "plots"
TRAIN_FILE = DATA_DIR / "train.csv"
TARGET_USERS_FILE = DATA_DIR / "target_users.csv"
TARGET_TEST_FILE = DATA_DIR / "target_test.csv"
TOP10_FILE = SECTION2_DIR / "top10_neighbors.csv"
CF_CODE_DIR = ROOT / "section2_neighborhood_cf" / "user_based"
sys.path.insert(0, str(CF_CODE_DIR))

try:
    from similarity import (
        raw_cosine,
        mean_centered_cosine,
        pearson_correlation,
    )

    from prediction import (
        build_user_profiles,
        predict_rating,
    )
except ImportError as error:
    raise ImportError(
        "Could not import Member 3's similarity.py and prediction.py.\n"
        f"Expected both files in: {CF_CODE_DIR}\n"
        "Check the Section 2 user_based folder."
    ) from error

SEED = 425
TOP_K = 10
MIN_COMMON_RATINGS = 2
MAX_EXTERNAL_NEIGHBORS = 2
METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson",
]

STRATEGIES = [
    "Global",
    "StrictCluster",
    "BoundaryRelaxed",
]

# =========================================================
# 2. LOAD DATA
# =========================================================

def load_data():
    required_files = [
        TRAIN_FILE,
        TARGET_USERS_FILE,
        TARGET_TEST_FILE,
        TOP10_FILE,
        CLUSTER_FILE,
    ]

    missing = [str(path) for path in required_files if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "The following required files are missing:\n"
            + "\n".join(missing)
            + "\n\nCheck the project paths and make sure Member 3 has "
              "generated cluster_assignments.csv."
        )

    train = pd.read_csv(TRAIN_FILE)
    target_users = pd.read_csv(TARGET_USERS_FILE)
    target_test = pd.read_csv(TARGET_TEST_FILE)
    top10 = pd.read_csv(TOP10_FILE)
    clusters = pd.read_csv(CLUSTER_FILE)
    required_ratings = {"UserID", "MovieID", "Rating"}
    required_targets = {"UserID"}
    required_top10 = {
        "TargetUserID",
        "NeighborUserID",
        "Method",
        "Rank",
        "Similarity",
    }
    required_clusters = {"UserID", "K", "Cluster"}

    if not required_ratings.issubset(train.columns):
        raise ValueError(f"train.csv must contain {required_ratings}")

    if not required_ratings.issubset(target_test.columns):
        raise ValueError(f"target_test.csv must contain {required_ratings}")

    if not required_targets.issubset(target_users.columns):
        raise ValueError("target_users.csv must contain UserID.")

    if not required_top10.issubset(top10.columns):
        raise ValueError(f"top10_neighbors.csv must contain {required_top10}")

    if not required_clusters.issubset(clusters.columns):
        raise ValueError(
            f"cluster_assignments.csv must contain {required_clusters}"
        )

    for frame in [train, target_test]:
        frame["UserID"] = pd.to_numeric(
            frame["UserID"], errors="raise"
        ).astype(int)
        frame["MovieID"] = pd.to_numeric(
            frame["MovieID"], errors="raise"
        ).astype(int)
        frame["Rating"] = pd.to_numeric(
            frame["Rating"], errors="raise"
        ).astype(float)

    target_users["UserID"] = pd.to_numeric(
        target_users["UserID"], errors="raise"
    ).astype(int)

    for column in ["TargetUserID", "NeighborUserID", "Rank"]:
        top10[column] = pd.to_numeric(
            top10[column], errors="raise"
        ).astype(int)

    for column in ["UserID", "K", "Cluster"]:
        clusters[column] = pd.to_numeric(
            clusters[column], errors="raise"
        ).astype(int)

    if clusters.duplicated(["UserID", "K"]).any():
        raise ValueError(
            "cluster_assignments.csv contains duplicate UserID-K rows."
        )

    print("Training ratings:", len(train))
    print("Number of users:", train["UserID"].nunique())
    print("Target users:", target_users["UserID"].nunique())
    print("Target test ratings:", len(target_test))
    print("K values:", sorted(clusters["K"].unique()))

    return train, target_users, target_test, top10, clusters

# =========================================================
# 3. CALCULATE SIMILARITIES FOR THE SELECTED TARGET USERS
# =========================================================
def calculate_similarity_table(
    target_ids,
    profiles,
    user_means,
    cluster_labels=None,
):

    records = []
    candidate_pair_checks = 0
    for target_id in target_ids:

        if target_id not in profiles:
            raise ValueError(
                f"Target user {target_id} is missing from train.csv."
            )

        target_ratings = profiles[target_id]

        for neighbor_id, neighbor_ratings in profiles.items():

            if target_id == neighbor_id:
                continue

            if cluster_labels is not None:
                if cluster_labels[target_id] != cluster_labels[neighbor_id]:
                    continue

            candidate_pair_checks += 1
            common_movies = sorted(
                target_ratings.keys() & neighbor_ratings.keys()
            )

            if len(common_movies) < MIN_COMMON_RATINGS:
                continue

            a = np.array(
                [target_ratings[movie_id] for movie_id in common_movies],
                dtype=float,
            )
            b = np.array(
                [neighbor_ratings[movie_id] for movie_id in common_movies],
                dtype=float,
            )

            raw = raw_cosine(a, b)
            centered = mean_centered_cosine(
                a,
                b,
                user_means[target_id],
                user_means[neighbor_id],
            )

            pearson = pearson_correlation(a, b)
            records.append({
                "TargetUserID": int(target_id),
                "NeighborUserID": int(neighbor_id),
                "CommonRatings": len(common_movies),
                "RawCosine": raw,
                "MeanCenteredCosine": centered,
                "Pearson": pearson,
            })

    return pd.DataFrame(records), candidate_pair_checks, len(records)

# =========================================================
# 4. RANK NEIGHBORS
# =========================================================
def rank_neighbors(candidate_pairs, method):
    if candidate_pairs.empty:
        return pd.DataFrame(
            columns=["NeighborUserID", "Similarity", "Rank"]
        )

    valid = candidate_pairs.dropna(subset=[method]).copy()
    valid = valid[valid[method] > 0].copy()
    ranked = valid.sort_values(
        [method, "NeighborUserID"],
        ascending=[False, True],
    ).head(TOP_K).copy()

    ranked["Similarity"] = ranked[method]
    ranked["Rank"] = np.arange(1, len(ranked) + 1)
    return ranked[["NeighborUserID", "Similarity", "Rank"]]

def build_strategy_neighbor_lists(
    target_ids,
    method,
    top10,
    all_similarities,
    strict_similarities,
    cluster_labels,
):

    result = {}
    selection_runtime = {
        "Global": 0.0,
        "StrictCluster": 0.0,
        "BoundaryRelaxed": 0.0,
    }

    for target_id in target_ids:

        # Global neighbor-list selection.
        start = time.perf_counter()

        global_neighbors = (
            top10[
                (top10["TargetUserID"] == target_id)
                & (top10["Method"] == method)
            ]
            .sort_values("Rank")
            .head(TOP_K)[["NeighborUserID", "Similarity", "Rank"]]
            .copy()
        )

        selection_runtime["Global"] += time.perf_counter() - start

        # Strict cluster neighbor-list selection.
        start = time.perf_counter()

        strict_candidates = strict_similarities[
            strict_similarities["TargetUserID"] == target_id
        ]

        strict_neighbors = rank_neighbors(
            strict_candidates,
            method,
        )

        selection_runtime["StrictCluster"] += (
            time.perf_counter() - start
        )

        # Boundary-relaxed neighbor-list selection.
        start = time.perf_counter()

        target_cluster = cluster_labels[target_id]

        target_candidates = all_similarities[
            all_similarities["TargetUserID"] == target_id
        ].copy()

        neighbor_clusters = target_candidates[
            "NeighborUserID"
        ].map(cluster_labels)

        inside_candidates = target_candidates[
            neighbor_clusters == target_cluster
        ]

        outside_candidates = target_candidates[
            neighbor_clusters != target_cluster
        ]

        inside_neighbors = rank_neighbors(
            inside_candidates,
            method,
        ).head(TOP_K - MAX_EXTERNAL_NEIGHBORS)

        outside_neighbors = rank_neighbors(
            outside_candidates,
            method,
        ).head(MAX_EXTERNAL_NEIGHBORS)

        relaxed_neighbors = pd.concat(
            [inside_neighbors, outside_neighbors],
            ignore_index=True,
        )

        if not relaxed_neighbors.empty:
            relaxed_neighbors = relaxed_neighbors.sort_values(
                ["Similarity", "NeighborUserID"],
                ascending=[False, True],
            ).head(TOP_K).copy()

            relaxed_neighbors["Rank"] = np.arange(
                1, len(relaxed_neighbors) + 1
            )

        selection_runtime["BoundaryRelaxed"] += (
            time.perf_counter() - start
        )

        result[target_id] = {
            "Global": global_neighbors,
            "StrictCluster": strict_neighbors,
            "BoundaryRelaxed": relaxed_neighbors,
        }

    return result, selection_runtime


# =========================================================
# 5. THEORETICAL COMPARISON COUNTS
# =========================================================

def calculate_theoretical_comparisons(clusters, total_users):
    global_comparisons = total_users * (total_users - 1) // 2
    records = []

    for k_value in sorted(clusters["K"].unique()):

        current = clusters[clusters["K"] == k_value]
        cluster_sizes = current.groupby("Cluster").size()

        strict_comparisons = int(
            sum(size * (size - 1) // 2 for size in cluster_sizes)
        )

        reduction = (
            (1 - strict_comparisons / global_comparisons) * 100
            if global_comparisons else np.nan
        )

        reduction_factor = (
            global_comparisons / strict_comparisons
            if strict_comparisons else np.nan
        )

        # Exact external-neighbor search examines all cross-cluster pairs.
        # Therefore strict + cross-cluster comparisons equals global.
        boundary_full_search = global_comparisons

        # If global similarities have already been computed and cached,
        # boundary relaxation needs no additional similarity calculations.
        boundary_cached_additional = 0

        records.append({
            "K": int(k_value),
            "NumberOfUsers": int(total_users),
            "NumberOfClusters": int(len(cluster_sizes)),
            "GlobalComparisons": int(global_comparisons),
            "StrictClusterComparisons": strict_comparisons,
            "StrictReductionPercent": reduction,
            "GlobalToStrictReductionFactor": reduction_factor,
            "BoundaryRelaxedFullExternalSearchComparisons": int(
                boundary_full_search
            ),
            "BoundaryRelaxedAdditionalComparisonsWithGlobalCache": int(
                boundary_cached_additional
            ),
        })

    return pd.DataFrame(records)


# =========================================================
# 6. CLUSTER IMBALANCE
# =========================================================

def calculate_cluster_imbalance(clusters):
    records = []

    for k_value in sorted(clusters["K"].unique()):

        sizes = (
            clusters[clusters["K"] == k_value]
            .groupby("Cluster")
            .size()
        )

        mean_size = float(sizes.mean())
        std_size = float(sizes.std(ddof=0))

        records.append({
            "K": int(k_value),
            "NumberOfClusters": int(len(sizes)),
            "SmallestCluster": int(sizes.min()),
            "LargestCluster": int(sizes.max()),
            "AverageClusterSize": mean_size,
            "MedianClusterSize": float(sizes.median()),
            "ClusterSizeStd": std_size,
            "ClusterSizeCV": (
                std_size / mean_size if mean_size else np.nan
            ),
            "LargestToSmallestRatio": (
                float(sizes.max() / sizes.min())
                if sizes.min() > 0 else np.nan
            ),
            "LargestClusterSharePercent": (
                float(sizes.max() / sizes.sum() * 100)
            ),
        })

    return pd.DataFrame(records)


# =========================================================
# 7. MEMORY ESTIMATES (64-BIT FLOATS)
# =========================================================

def bytes_to_mb(value):
    return value / (1024 ** 2)


def calculate_memory_estimates(clusters, total_users):
    records = []

    global_dense_bytes = total_users * total_users * 8
    global_unique_pair_bytes = (
        total_users * (total_users - 1) // 2
    ) * 8

    for k_value in sorted(clusters["K"].unique()):

        sizes = (
            clusters[clusters["K"] == k_value]
            .groupby("Cluster")
            .size()
        )

        cluster_dense_values = int(sum(size * size for size in sizes))
        cluster_dense_bytes = cluster_dense_values * 8

        cluster_unique_pairs = int(
            sum(size * (size - 1) // 2 for size in sizes)
        )
        cluster_unique_pair_bytes = cluster_unique_pairs * 8

        # Approximate sparse storage for TOP_K neighbor IDs and similarities:
        # one int64 ID + one float64 similarity per stored neighbor.
        sparse_topk_bytes = total_users * TOP_K * 16

        records.append({
            "K": int(k_value),
            "GlobalDenseMatrixValues": int(total_users * total_users),
            "GlobalDenseMatrixMB": bytes_to_mb(global_dense_bytes),
            "GlobalUniquePairStorageMB": bytes_to_mb(
                global_unique_pair_bytes
            ),
            "ClusterDenseMatrixValues": cluster_dense_values,
            "ClusterRestrictedDenseMatricesMB": bytes_to_mb(
                cluster_dense_bytes
            ),
            "ClusterUniquePairStorageMB": bytes_to_mb(
                cluster_unique_pair_bytes
            ),
            "BoundaryRelaxedSparseTop10StorageMB": bytes_to_mb(
                sparse_topk_bytes
            ),
        })

    return pd.DataFrame(records)


# =========================================================
# 8. PREDICTION ACCURACY, COVERAGE, AND RUNTIME
# =========================================================

def evaluate_predictions_for_k(
    k_value,
    method,
    strategy_neighbors,
    target_test,
    profiles,
    user_means,
    similarity_runtime,
    similarity_pair_checks,
    selection_runtime_by_strategy,
):
    prediction_records = []
    runtime_records = []

    for strategy in STRATEGIES:

        selected_neighbors = {
            user_id: strategy_neighbors[user_id][strategy]
            for user_id in strategy_neighbors
        }

        # This is the separately measured neighbor-list selection time.
        selection_runtime = selection_runtime_by_strategy[strategy]

        # Measure the rating-prediction stage separately.
        prediction_start = time.perf_counter()

        for user_id, user_test in target_test.groupby("UserID"):

            user_id = int(user_id)
            neighbors = selected_neighbors.get(
                user_id,
                pd.DataFrame(
                    columns=["NeighborUserID", "Similarity", "Rank"]
                ),
            )

            for row in user_test.itertuples(index=False):

                predicted, used = predict_rating(
                    user_id,
                    int(row.MovieID),
                    neighbors,
                    profiles,
                    user_means,
                    method,
                )

                prediction_records.append({
                    "K": int(k_value),
                    "Method": method,
                    "Strategy": strategy,
                    "UserID": user_id,
                    "MovieID": int(row.MovieID),
                    "ActualRating": float(row.Rating),
                    "PredictedRating": predicted,
                    "UsedNeighbors": int(used),
                })

        prediction_runtime = time.perf_counter() - prediction_start

        if strategy == "StrictCluster":
            stage_similarity_runtime = similarity_runtime["StrictCluster"]
            stage_pair_checks = similarity_pair_checks["StrictCluster"]
            similarity_scenario = "Within-cluster comparisons only"

        elif strategy == "BoundaryRelaxed":
            # Finding the best external neighbors exactly requires checking
            # outside-cluster candidates. This full candidate search is
            # benchmarked separately from the Global run.
            stage_similarity_runtime = similarity_runtime["BoundaryRelaxed"]
            stage_pair_checks = similarity_pair_checks["BoundaryRelaxed"]
            similarity_scenario = (
                "Measured full external search; same candidate scope as global"
            )

        else:
            stage_similarity_runtime = similarity_runtime["Global"]
            stage_pair_checks = similarity_pair_checks["Global"]
            similarity_scenario = "All users compared"

        runtime_records.append({
            "K": int(k_value),
            "Method": method,
            "Strategy": strategy,
            "MeasuredTargetPairChecks": int(stage_pair_checks),
            "SimilarityRuntimeSeconds": float(stage_similarity_runtime),
            "NeighborSelectionRuntimeSeconds": float(selection_runtime),
            "PredictionRuntimeSeconds": float(prediction_runtime),
            "EndToEndRuntimeSeconds": float(
                stage_similarity_runtime
                + selection_runtime
                + prediction_runtime
            ),
            "IncrementalSimilarityRuntimeIfGlobalCacheExistsSeconds": (
                0.0 if strategy == "BoundaryRelaxed" else np.nan
            ),
            "SimilarityRuntimeScenario": similarity_scenario,
        })

    return pd.DataFrame(prediction_records), pd.DataFrame(runtime_records)


def calculate_prediction_metrics(predictions):
    records = []

    for (k_value, method, strategy), group in predictions.groupby(
        ["K", "Method", "Strategy"]
    ):

        successful = group.dropna(subset=["PredictedRating"])

        total = len(group)
        predicted_count = len(successful)

        if predicted_count:
            errors = (
                successful["ActualRating"]
                - successful["PredictedRating"]
            )
            mae = float(np.mean(np.abs(errors)))
            rmse = float(np.sqrt(np.mean(errors ** 2)))
        else:
            mae = np.nan
            rmse = np.nan

        coverage = (
            predicted_count / total * 100 if total else np.nan
        )

        records.append({
            "K": int(k_value),
            "Method": method,
            "Strategy": strategy,
            "TotalTestRatings": int(total),
            "SuccessfulPredictions": int(predicted_count),
            "MissingPredictions": int(total - predicted_count),
            "MAE": mae,
            "RMSE": rmse,
            "CoveragePercent": coverage,
        })

    return pd.DataFrame(records)


# =========================================================
# 9. COMPARE THEORETICAL AND MEASURED RUNTIME REDUCTIONS
# =========================================================

def build_runtime_comparison(runtime):
    records = []

    for (k_value, method), group in runtime.groupby(["K", "Method"]):

        global_row = group[group["Strategy"] == "Global"].iloc[0]
        global_similarity = global_row["SimilarityRuntimeSeconds"]
        global_total = global_row["EndToEndRuntimeSeconds"]

        for row in group.itertuples(index=False):

            similarity_reduction = (
                (1 - row.SimilarityRuntimeSeconds / global_similarity) * 100
                if global_similarity > 0 else np.nan
            )

            total_reduction = (
                (1 - row.EndToEndRuntimeSeconds / global_total) * 100
                if global_total > 0 else np.nan
            )

            records.append({
                "K": int(k_value),
                "Method": method,
                "Strategy": row.Strategy,
                "SimilarityRuntimeReductionVsGlobalPercent": (
                    similarity_reduction
                ),
                "EndToEndRuntimeReductionVsGlobalPercent": (
                    total_reduction
                ),
                "GlobalSimilarityRuntimeSeconds": global_similarity,
                "StrategySimilarityRuntimeSeconds": (
                    row.SimilarityRuntimeSeconds
                ),
                "GlobalEndToEndRuntimeSeconds": global_total,
                "StrategyEndToEndRuntimeSeconds": (
                    row.EndToEndRuntimeSeconds
                ),
            })

    return pd.DataFrame(records)


# =========================================================
# 10. OFFLINE VS ONLINE COSTS
# =========================================================

def build_offline_online_costs():
    rows = [
        {
            "Strategy": "Global",
            "Stage": "Offline preprocessing",
            "Operations": "Compute all user-user similarities and build global Top-K lists",
            "Complexity": "O(m^2 * r)",
            "Explanation": "Compare every user pair; r represents the average common-rating work.",
        },
        {
            "Strategy": "StrictCluster",
            "Stage": "Offline preprocessing",
            "Operations": "Cluster users, then compute similarities within each cluster",
            "Complexity": "O(KMeans cost + sum(n_c^2 * r))",
            "Explanation": "Similarity work is reduced to pairs inside the same cluster.",
        },
        {
            "Strategy": "BoundaryRelaxed",
            "Stage": "Offline preprocessing",
            "Operations": "Compute within-cluster similarities and search outside clusters for external neighbors",
            "Complexity": "O(m^2 * r) for exact full external search",
            "Explanation": "An exact external search examines cross-cluster candidates; cached global similarities avoid recomputing them.",
        },
        {
            "Strategy": "Global",
            "Stage": "Online prediction",
            "Operations": "Retrieve global neighbors and predict a rating",
            "Complexity": "O(m) search without a precomputed list; O(TOP_K) prediction",
            "Explanation": "A precomputed global Top-K list makes neighbor retrieval faster.",
        },
        {
            "Strategy": "StrictCluster",
            "Stage": "Online prediction",
            "Operations": "Search within the user's cluster and predict a rating",
            "Complexity": "O(n_c) search without a precomputed list; O(TOP_K) prediction",
            "Explanation": "The search is restricted to the target user's cluster.",
        },
        {
            "Strategy": "BoundaryRelaxed",
            "Stage": "Online prediction",
            "Operations": "Retrieve in-cluster neighbors plus up to two external neighbors",
            "Complexity": "O(m) exact external search; approximately O(TOP_K) with cached rankings",
            "Explanation": "The cost depends on whether external similarities are recomputed or reused from a global cache.",
        },
    ]

    return pd.DataFrame(rows)


# =========================================================
# 11. PLOTS
# =========================================================

def create_plots(
    theoretical,
    prediction_metrics,
    runtime,
):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Theoretical comparison counts
    plt.figure(figsize=(9, 5))
    plt.plot(
        theoretical["K"],
        theoretical["GlobalComparisons"],
        marker="o",
        label="Global CF",
    )
    plt.plot(
        theoretical["K"],
        theoretical["StrictClusterComparisons"],
        marker="o",
        label="Strict clustering CF",
    )
    plt.plot(
        theoretical["K"],
        theoretical["BoundaryRelaxedFullExternalSearchComparisons"],
        marker="o",
        label="Boundary-relaxed (full external search)",
    )
    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Theoretical user-user comparisons")
    plt.title("Theoretical Similarity Comparisons by K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "theoretical_comparisons_by_k.png", dpi=300)
    plt.close()

    # MAE
    for method in METHODS:
        subset = prediction_metrics[
            prediction_metrics["Method"] == method
        ]

        plt.figure(figsize=(9, 5))
        for strategy in STRATEGIES:
            current = subset[subset["Strategy"] == strategy].sort_values("K")
            plt.plot(
                current["K"],
                current["MAE"],
                marker="o",
                label=strategy,
            )

        plt.xlabel("Number of clusters (K)")
        plt.ylabel("MAE")
        plt.title(f"Prediction MAE by K - {method}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"mae_by_k_{method}.png", dpi=300)
        plt.close()

    # RMSE
    for method in METHODS:
        subset = prediction_metrics[
            prediction_metrics["Method"] == method
        ]

        plt.figure(figsize=(9, 5))
        for strategy in STRATEGIES:
            current = subset[subset["Strategy"] == strategy].sort_values("K")
            plt.plot(
                current["K"],
                current["RMSE"],
                marker="o",
                label=strategy,
            )

        plt.xlabel("Number of clusters (K)")
        plt.ylabel("RMSE")
        plt.title(f"Prediction RMSE by K - {method}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"rmse_by_k_{method}.png", dpi=300)
        plt.close()

    # Coverage
    for method in METHODS:
        subset = prediction_metrics[
            prediction_metrics["Method"] == method
        ]

        plt.figure(figsize=(9, 5))
        for strategy in STRATEGIES:
            current = subset[subset["Strategy"] == strategy].sort_values("K")
            plt.plot(
                current["K"],
                current["CoveragePercent"],
                marker="o",
                label=strategy,
            )

        plt.xlabel("Number of clusters (K)")
        plt.ylabel("Coverage (%)")
        plt.title(f"Prediction Coverage by K - {method}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / f"coverage_by_k_{method}.png", dpi=300)
        plt.close()

    # Similarity computation runtime (average across methods)
    runtime_summary = (
        runtime.groupby(["K", "Strategy"])["SimilarityRuntimeSeconds"]
        .mean()
        .reset_index()
    )

    plt.figure(figsize=(9, 5))
    for strategy in STRATEGIES:
        current = runtime_summary[
            runtime_summary["Strategy"] == strategy
        ].sort_values("K")
        plt.plot(
            current["K"],
            current["SimilarityRuntimeSeconds"],
            marker="o",
            label=strategy,
        )

    plt.xlabel("Number of clusters (K)")
    plt.ylabel("Similarity computation runtime (seconds)")
    plt.title("Measured Similarity Runtime by K")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "similarity_runtime_by_k.png", dpi=300)
    plt.close()


# =========================================================
# 12. MAIN
# =========================================================

def main():
    print("=" * 70)
    print("SECTION 3 PART 3 - COMPUTATIONAL COMPLEXITY CHALLENGE")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    train, target_users, target_test, top10, clusters = load_data()

    profiles, user_means = build_user_profiles(train)

    total_users = int(train["UserID"].nunique())
    target_ids = sorted(target_users["UserID"].unique())

    # Ensure the clustering file covers every user used in the training data.
    for k_value in sorted(clusters["K"].unique()):
        users_for_k = set(
            clusters.loc[clusters["K"] == k_value, "UserID"]
        )
        missing_users = set(profiles) - users_for_k

        if missing_users:
            raise ValueError(
                f"K={k_value}: cluster_assignments.csv is missing "
                f"{len(missing_users)} training users."
            )

    # Task 5: measure global similarity computation for target users.
    print("\nMeasuring global similarity computation...")
    global_start = time.perf_counter()

    all_similarities, global_pair_checks, global_valid_pairs = (
        calculate_similarity_table(
            target_ids,
            profiles,
            user_means,
        )
    )

    global_similarity_runtime = time.perf_counter() - global_start

    print("Global candidate pair checks:", global_pair_checks)
    print("Global eligible pairs:", global_valid_pairs)
    print(
        "Global similarity runtime (target users):",
        round(global_similarity_runtime, 4),
        "seconds",
    )

    # Task 5: separately time the full external search required by an exact
    # boundary-relaxed strategy. It checks the same candidate scope as Global,
    # but this is a separate measured run.
    print("\\nMeasuring boundary-relaxed full external search...")
    boundary_start = time.perf_counter()

    boundary_all_similarities, boundary_pair_checks, boundary_valid_pairs = (
        calculate_similarity_table(
            target_ids,
            profiles,
            user_means,
        )
    )

    boundary_similarity_runtime = time.perf_counter() - boundary_start

    print("Boundary-relaxed candidate pair checks:", boundary_pair_checks)
    print("Boundary-relaxed eligible pairs:", boundary_valid_pairs)
    print(
        "Boundary-relaxed full-search runtime:",
        round(boundary_similarity_runtime, 4),
        "seconds",
    )

    global_similarity_check = []
    for method in METHODS:
        for target_id in target_ids:
            fresh = rank_neighbors(
                all_similarities[
                    all_similarities["TargetUserID"] == target_id
                ],
                method,
            )["NeighborUserID"].tolist()

            saved = (
                top10[
                    (top10["TargetUserID"] == target_id)
                    & (top10["Method"] == method)
                ]
                .sort_values("Rank")["NeighborUserID"]
                .tolist()
            )

            global_similarity_check.append({
                "TargetUserID": int(target_id),
                "Method": method,
                "FreshTop10Count": len(fresh),
                "SavedTop10Count": len(saved),
                "Top10ExactlyMatches": fresh == saved,
            })

    global_check_df = pd.DataFrame(global_similarity_check)

    if not global_check_df["Top10ExactlyMatches"].all():
        print(
            "\nWARNING: Some freshly calculated Top-10 lists do not exactly "
            "match Member 3's saved top10_neighbors.csv."
        )
        print(
            "Check that both scripts use the same training data and "
            "similarity implementation."
        )

    theoretical = calculate_theoretical_comparisons(
        clusters,
        total_users,
    )

    imbalance = calculate_cluster_imbalance(clusters)
    memory = calculate_memory_estimates(clusters, total_users)

    all_prediction_records = []
    all_runtime_records = []
    all_strict_similarity_runtime_records = []

    for k_value in sorted(clusters["K"].unique()):

        print(f"\nProcessing K={k_value}...")

        labels = (
            clusters[clusters["K"] == k_value]
            .set_index("UserID")["Cluster"]
            .to_dict()
        )

        # Task 5: measure strict within-cluster similarity computation.
        strict_start = time.perf_counter()

        strict_similarities, strict_pair_checks, strict_valid_pairs = (
            calculate_similarity_table(
                target_ids,
                profiles,
                user_means,
                cluster_labels=labels,
            )
        )

        strict_similarity_runtime = time.perf_counter() - strict_start

        all_strict_similarity_runtime_records.append({
            "K": int(k_value),
            "MeasuredTargetPairChecks": int(strict_pair_checks),
            "EligiblePairsWithMinimumOverlap": int(strict_valid_pairs),
            "StrictSimilarityRuntimeSeconds": float(
                strict_similarity_runtime
            ),
            "GlobalSimilarityRuntimeSeconds": float(
                global_similarity_runtime
            ),
            "BoundaryRelaxedFullSearchRuntimeSeconds": float(
                boundary_similarity_runtime
            ),
            "BoundaryRelaxedCandidatePairChecks": int(
                boundary_pair_checks
            ),
        })

        similarity_runtime = {
            "Global": global_similarity_runtime,
            "StrictCluster": strict_similarity_runtime,
            "BoundaryRelaxed": boundary_similarity_runtime,
        }

        similarity_pair_checks = {
            "Global": global_pair_checks,
            "StrictCluster": strict_pair_checks,
            "BoundaryRelaxed": boundary_pair_checks,
        }

        for method in METHODS:

            # Measure neighbor-list selection separately for each strategy.
            strategy_neighbors, selection_runtime_by_strategy = (
                build_strategy_neighbor_lists(
                    target_ids,
                    method,
                    top10,
                    boundary_all_similarities,
                    strict_similarities,
                    labels,
                )
            )

            # Evaluate the three strategies. Prediction time is measured
            # independently from similarity computation and neighbor selection.
            predictions, runtime = evaluate_predictions_for_k(
                k_value,
                method,
                strategy_neighbors,
                target_test,
                profiles,
                user_means,
                similarity_runtime,
                similarity_pair_checks,
                selection_runtime_by_strategy,
            )

            runtime["EndToEndRuntimeSeconds"] = (
                runtime["SimilarityRuntimeSeconds"]
                + runtime["NeighborSelectionRuntimeSeconds"]
                + runtime["PredictionRuntimeSeconds"]
            )

            all_prediction_records.append(predictions)
            all_runtime_records.append(runtime)

    predictions = pd.concat(
        all_prediction_records,
        ignore_index=True,
    )

    runtime = pd.concat(
        all_runtime_records,
        ignore_index=True,
    )

    prediction_metrics = calculate_prediction_metrics(predictions)
    runtime_comparison = build_runtime_comparison(runtime)
    theoretical = theoretical.merge(
        imbalance,
        on=["K", "NumberOfClusters"],
        how="left",
    )
    memory = memory.merge(
        imbalance[["K", "LargestCluster", "SmallestCluster"]],
        on="K",
        how="left",
    )

    offline_online = build_offline_online_costs()
    strict_runtime_df = pd.DataFrame(
        all_strict_similarity_runtime_records
    )

    # Save all outputs.
    output_files = {
        "theoretical_comparison_counts.csv": theoretical,
        "cluster_imbalance.csv": imbalance,
        "memory_estimates.csv": memory,
        "global_similarity_top10_validation.csv": global_check_df,
        "strict_similarity_runtime.csv": strict_runtime_df,
        "prediction_results.csv": predictions,
        "prediction_metrics.csv": prediction_metrics,
        "runtime_measurements.csv": runtime,
        "runtime_reduction_comparison.csv": runtime_comparison,
        "offline_online_costs.csv": offline_online,
    }

    for filename, dataframe in output_files.items():
        dataframe.to_csv(
            RESULTS_DIR / filename,
            index=False,
        )

    create_plots(
        theoretical,
        prediction_metrics,
        runtime,
    )

    print("\n--- Theoretical comparison counts ---")
    print(theoretical.round(3).to_string(index=False))
    print("\n--- Prediction accuracy and coverage ---")
    print(prediction_metrics.round(4).to_string(index=False))
    print("\n--- Runtime measurements ---")
    print(runtime.round(4).to_string(index=False))
    print("\n--- Runtime reduction compared with Global CF ---")
    print(runtime_comparison.round(3).to_string(index=False))
    print("\n--- Memory estimates ---")
    print(memory.round(3).to_string(index=False))
    print("\nAll results saved to:")
    print(RESULTS_DIR)
    print("\nPlots saved to:")
    print(PLOTS_DIR)
    print("\nImportant interpretation:")
    print("- Theoretical comparison counts use all users in train.csv.")
    print(
        "- Measured similarity runtime uses target_users.csv "
        "(the selected target users), not a full all-user matrix build."
    )
    print(
        "- Exact boundary-relaxed external search has the same similarity "
        "candidate comparisons as global search."
    )
    print(
        "- If global similarities are already cached, boundary relaxation "
        "can reuse them and requires zero additional similarity calculations."
    )
    print("\nSECTION 3 PART 3 COMPLETED")

if __name__ == "__main__":
    main()