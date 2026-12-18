# Name: Mariam Ahmed Mohamed
# ID: 223102757

from pathlib import Path
import time
import numpy as np
import pandas as pd

# ==============================
# 1. PROJECT PATHS AND SETTINGS
# ==============================
ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"
CASE1_DIR = ROOT / "results" / "section2" / "case1"
TOP10_FILE = CASE1_DIR / "top10_neighbors.csv"
ALL_SIMILARITIES_FILE = CASE1_DIR / "all_similarities.csv"
TRAIN_FILE = DATA_DIR / "train.csv"
TEST_FILE = DATA_DIR / "target_test.csv"
CLUSTER_FILE_CANDIDATES = [
    ROOT / "results" / "section3_clustering_cf" / "kmeans" / "cluster_assignments.csv",
    ROOT / "section3_clustering_cf" / "kmeans" / "cluster_assignments.csv",
]

RESULTS_DIR = (
    ROOT
    / "results"
    / "section3_clustering_cf"
    / "neighbor_preservation"
)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
TOP_K = 10

# Boundary relaxation:
# Keep up to 8 in-cluster neighbors and allow up to 2 outside neighbors.
MAX_EXTERNAL_NEIGHBORS = 2

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson",
]

# =========================================================
# 2. LOAD INPUT FILES
# Load the global-neighbor, clustering, and rating datasets
# =========================================================
def find_cluster_file():
    for path in CLUSTER_FILE_CANDIDATES:
        if path.exists():
            return path

    expected = "\n".join(str(path) for path in CLUSTER_FILE_CANDIDATES)

    raise FileNotFoundError(
        "Could not find cluster_assignments.csv.\n"
        "Place Member 3's file in one of these locations:\n"
        + expected
    )

def load_data():
    cluster_file = find_cluster_file()
    required_files = [
        TOP10_FILE,
        ALL_SIMILARITIES_FILE,
        TRAIN_FILE,
        TEST_FILE,
    ]
    missing_files = [
        str(path) for path in required_files if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "The following required files were not found:\n"
            + "\n".join(missing_files)
            + "\n\nCheck the paths at the top of missing_neighbors.py."
        )

    top10 = pd.read_csv(TOP10_FILE)
    all_similarities = pd.read_csv(ALL_SIMILARITIES_FILE)
    clusters = pd.read_csv(cluster_file)
    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)
    required_top10 = {
        "TargetUserID", "NeighborUserID", "Rank", "Method", "Similarity"
    }
    required_similarities = {
        "TargetUserID", "NeighborUserID",
        "RawCosine", "MeanCenteredCosine", "Pearson"
    }
    required_clusters = {"UserID", "K", "Cluster"}
    required_ratings = {"UserID", "MovieID", "Rating"}

    if not required_top10.issubset(top10.columns):
        raise ValueError(
            f"top10_neighbors.csv must contain: {required_top10}"
        )

    if not required_similarities.issubset(all_similarities.columns):
        raise ValueError(
            f"all_similarities.csv must contain: {required_similarities}"
        )

    if not required_clusters.issubset(clusters.columns):
        raise ValueError(
            f"cluster_assignments.csv must contain: {required_clusters}"
        )

    if not required_ratings.issubset(train.columns):
        raise ValueError(f"train.csv must contain: {required_ratings}")

    if not required_ratings.issubset(test.columns):
        raise ValueError(f"target_test.csv must contain: {required_ratings}")

    for column in ["TargetUserID", "NeighborUserID", "Rank"]:
        top10[column] = pd.to_numeric(
            top10[column], errors="raise"
        ).astype(int)

    for dataframe in [top10, all_similarities]:
        for column in ["TargetUserID", "NeighborUserID"]:
            dataframe[column] = pd.to_numeric(
                dataframe[column], errors="raise"
            ).astype(int)

    for column in ["UserID", "K", "Cluster"]:
        clusters[column] = pd.to_numeric(
            clusters[column], errors="raise"
        ).astype(int)

    for dataframe in [train, test]:
        dataframe["UserID"] = pd.to_numeric(
            dataframe["UserID"], errors="raise"
        ).astype(int)
        dataframe["MovieID"] = pd.to_numeric(
            dataframe["MovieID"], errors="raise"
        ).astype(int)
        dataframe["Rating"] = pd.to_numeric(
            dataframe["Rating"], errors="raise"
        ).astype(float)

    print("Global Top-10 rows:", len(top10))
    print("All similarity rows:", len(all_similarities))
    print("Cluster assignment rows:", len(clusters))
    print("Training ratings:", len(train))
    print("Target test ratings:", len(test))
    print("K values:", sorted(clusters["K"].unique()))
    print("Cluster file:", cluster_file)

    return top10, all_similarities, clusters, train, test

# ============================================================
# 3. BUILD USER RATING PROFILES (for tasks 6, 8, 9)
# ============================================================
def build_user_profiles(train):
    profiles = {}
    for user_id, group in train.groupby("UserID"):
        profiles[int(user_id)] = dict(
            zip(group["MovieID"], group["Rating"])
        )
    user_means = (
        train.groupby("UserID")["Rating"]
        .mean()
        .to_dict()
    )
    user_means = {
        int(user_id): float(mean)
        for user_id, mean in user_means.items()
    }
    return profiles, user_means

# ==============================================================
# 4. TASKS 1 & 2: GLOBAL TOP-10 NEIGHBORS AND CLUSTER MEMBERSHIP
# ==============================================================
def build_neighbor_membership(top10, clusters):
    records = []

    for k_value in sorted(clusters["K"].unique()):

        labels = (
            clusters[clusters["K"] == k_value]
            .set_index("UserID")["Cluster"]
            .to_dict()
        )
        for row in top10.itertuples():
            target_id = int(row.TargetUserID)
            neighbor_id = int(row.NeighborUserID)

            if target_id not in labels:
                raise ValueError(
                    f"Target {target_id} has no cluster label for K={k_value}."
                )

            if neighbor_id not in labels:
                raise ValueError(
                    f"Neighbor {neighbor_id} has no cluster label for K={k_value}."
                )

            target_cluster = int(labels[target_id])
            neighbor_cluster = int(labels[neighbor_id])
            records.append({
                "K": int(k_value),
                "Method": row.Method,
                "TargetUserID": target_id,
                "NeighborUserID": neighbor_id,
                "Rank": int(row.Rank),
                "Similarity": float(row.Similarity),
                "TargetCluster": target_cluster,
                "NeighborCluster": neighbor_cluster,
                "SameCluster": target_cluster == neighbor_cluster,
            })

    return pd.DataFrame(records)


# ============================================================
# 5. TASK 3, 4, 5: NEIGHBOR PRESERVATION (NP@10)
# ============================================================
def calculate_neighbor_preservation(membership):
    per_user = (
        membership.groupby(["K", "Method", "TargetUserID"])
        .agg(
            PreservedNeighbors=("SameCluster", "sum"),
            GlobalTop10Count=("NeighborUserID", "nunique"),
        )
        .reset_index()
    )

    # NP@10 = same-cluster users among global Top-10 / 10.
    per_user["ExcludedNeighbors"] = (
        TOP_K - per_user["PreservedNeighbors"]
    )
    per_user["NP_at_10"] = (
        per_user["PreservedNeighbors"] / TOP_K
    )

    summary = (
        per_user.groupby(["K", "Method"])
        .agg(
            NumberOfTargetUsers=("TargetUserID", "nunique"),
            AveragePreservedNeighbors=("PreservedNeighbors", "mean"),
            AverageExcludedNeighbors=("ExcludedNeighbors", "mean"),
            Average_NP_at_10=("NP_at_10", "mean"),
        )
        .reset_index()
    )
    lowest_five = (
        per_user.sort_values(
            ["K", "Method", "NP_at_10", "TargetUserID"],
            ascending=[True, True, True, True],
        )
        .groupby(["K", "Method"], group_keys=False)
        .head(5)
        .copy()
    )
    return per_user, summary, lowest_five

# ============================================================
# 6. RANK A LIST OF NEIGHBORS USING THE SELECTED SIMILARITY
# ============================================================

def rank_neighbors(candidate_pairs, method):

    valid = candidate_pairs.dropna(subset=[method]).copy()
    valid = valid[valid[method] > 0].copy()

    ranked = valid.sort_values(
        [method, "NeighborUserID"],
        ascending=[False, True],
    ).head(TOP_K).copy()

    ranked["Similarity"] = ranked[method]
    ranked["Rank"] = np.arange(1, len(ranked) + 1)

    return ranked[
        ["NeighborUserID", "Similarity", "Rank"]
    ]


# ============================================================
# TASKS 6, 8, AND 9: BUILD THE THREE NEIGHBOR STRATEGIES
# ============================================================
def get_neighbors_for_strategy(
    target_id,
    method,
    strategy,
    top10,
    all_similarities,
    cluster_labels,
):
    """
    Build only the requested neighbor list so selection runtime is measured
    separately for Global, StrictCluster, and BoundaryRelaxed.
    """
    if strategy == "Global":
        return (
            top10[
                (top10["TargetUserID"] == target_id)
                & (top10["Method"] == method)
            ]
            .sort_values("Rank")
            .head(TOP_K)[["NeighborUserID", "Similarity", "Rank"]]
            .copy()
        )

    target_cluster = cluster_labels[target_id]

    candidates = all_similarities[
        all_similarities["TargetUserID"] == target_id
    ].copy()
    candidates = candidates.dropna(subset=[method])
    candidates = candidates[candidates[method] > 0].copy()
    candidates["NeighborCluster"] = (
        candidates["NeighborUserID"].map(cluster_labels)
    )

    if strategy == "StrictCluster":
        inside_candidates = candidates[
            candidates["NeighborCluster"] == target_cluster
        ]
        return rank_neighbors(inside_candidates, method)

    if strategy == "BoundaryRelaxed":
        inside_candidates = candidates[
            candidates["NeighborCluster"] == target_cluster
        ]
        outside_candidates = candidates[
            candidates["NeighborCluster"] != target_cluster
        ]

        inside_neighbors = rank_neighbors(
            inside_candidates, method
        ).head(TOP_K - MAX_EXTERNAL_NEIGHBORS)

        outside_neighbors = rank_neighbors(
            outside_candidates, method
        ).head(MAX_EXTERNAL_NEIGHBORS)

        relaxed_neighbors = pd.concat(
            [inside_neighbors, outside_neighbors],
            ignore_index=True,
        ).sort_values(
            ["Similarity", "NeighborUserID"],
            ascending=[False, True],
        ).head(TOP_K).copy()

        relaxed_neighbors["Rank"] = np.arange(
            1, len(relaxed_neighbors) + 1
        )
        return relaxed_neighbors

    raise ValueError(f"Unknown neighbor strategy: {strategy}")


# ==========================================
# TASKS 6, 8, AND 9: PREDICT A USER'S RATING
# ==========================================
def predict_rating(
    user_id,
    movie_id,
    neighbors,
    profiles,
    user_means,
    method,
):
    numerator = 0.0
    denominator = 0.0
    used_neighbors = 0
    for row in neighbors.itertuples():
        neighbor_id = int(row.NeighborUserID)
        similarity = float(row.Similarity)

        if not np.isfinite(similarity) or similarity <= 0:
            continue

        if movie_id not in profiles.get(neighbor_id, {}):
            continue

        rating = profiles[neighbor_id][movie_id]

        if method == "RawCosine":
            numerator += similarity * rating
        else:
            centered_rating = (
                rating - user_means[neighbor_id]
            )
            numerator += similarity * centered_rating

        denominator += abs(similarity)
        used_neighbors += 1

    if denominator == 0:
        return np.nan, 0

    prediction = numerator / denominator

    if method != "RawCosine":
        prediction += user_means[user_id]

    prediction = np.clip(prediction, 1, 5)

    return float(prediction), used_neighbors

# =============================================================
# 9. TASKS 6, 8, AND 9: EVALUATE GLOBAL, STRICT, AND RELAXED CF
# =============================================================
def evaluate_all_strategies(
    top10,
    all_similarities,
    clusters,
    train,
    test,
    profiles,
    user_means,
):
    prediction_records = []
    runtime_records = []

    k_values = sorted(clusters["K"].unique())
    target_ids = sorted(top10["TargetUserID"].unique())
    strategies = ["Global", "StrictCluster", "BoundaryRelaxed"]

    # Group test rows once instead of filtering the full test DataFrame repeatedly.
    test_by_user = {
        int(user_id): group
        for user_id, group in test.groupby("UserID")
    }

    for k_value in k_values:
        labels = (
            clusters[clusters["K"] == k_value]
            .set_index("UserID")["Cluster"]
            .to_dict()
        )

        for method in METHODS:
            print(f"Evaluating K={k_value}, Method={method}")

            for strategy in strategies:
                # Measure neighbor-list construction separately for this strategy.
                selection_start = time.perf_counter()
                neighbor_lists_by_user = {}

                for target_id in target_ids:
                    neighbor_lists_by_user[target_id] = (
                        get_neighbors_for_strategy(
                            target_id,
                            method,
                            strategy,
                            top10,
                            all_similarities,
                            labels,
                        )
                    )

                neighbor_selection_runtime = (
                    time.perf_counter() - selection_start
                )

                # Measure rating-prediction evaluation separately.
                prediction_start = time.perf_counter()

                for target_id in target_ids:
                    selected_neighbors = neighbor_lists_by_user[target_id]
                    user_test = test_by_user.get(target_id)

                    if user_test is None:
                        continue

                    for row in user_test.itertuples():
                        prediction, used = predict_rating(
                            target_id,
                            int(row.MovieID),
                            selected_neighbors,
                            profiles,
                            user_means,
                            method,
                        )

                        prediction_records.append({
                            "K": int(k_value),
                            "Method": method,
                            "Strategy": strategy,
                            "UserID": int(target_id),
                            "MovieID": int(row.MovieID),
                            "ActualRating": float(row.Rating),
                            "PredictedRating": prediction,
                            "UsedNeighbors": int(used),
                        })

                prediction_runtime = (
                    time.perf_counter() - prediction_start
                )

                runtime_records.append({
                    "K": int(k_value),
                    "Method": method,
                    "Strategy": strategy,
                    "NeighborSelectionRuntimeSeconds": (
                        neighbor_selection_runtime
                    ),
                    "PredictionRuntimeSeconds": prediction_runtime,
                    "EndToEndRuntimeSeconds": (
                        neighbor_selection_runtime + prediction_runtime
                    ),
                })

    return (
        pd.DataFrame(prediction_records),
        pd.DataFrame(runtime_records),
    )


# =============================================================
# 10. TASKS 6 AND 9: CALCULATE PREDICTION ACCURACY AND COVERAGE
# =============================================================

def calculate_prediction_metrics(predictions):
    per_user_records = []

    for (k_value, method, strategy, user_id), group in predictions.groupby(
        ["K", "Method", "Strategy", "UserID"]
    ):

        successful = group.dropna(
            subset=["PredictedRating"]
        )

        total = len(group)
        predicted_count = len(successful)

        if predicted_count > 0:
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
            predicted_count / total * 100
            if total > 0 else np.nan
        )

        per_user_records.append({
            "K": int(k_value),
            "Method": method,
            "Strategy": strategy,
            "UserID": int(user_id),
            "TestRatings": total,
            "SuccessfulPredictions": predicted_count,
            "MissingPredictions": total - predicted_count,
            "MAE": mae,
            "RMSE": rmse,
            "CoveragePercent": coverage,
        })

    per_user = pd.DataFrame(per_user_records)

    summary_records = []

    for (k_value, method, strategy), group in predictions.groupby(
        ["K", "Method", "Strategy"]
    ):

        successful = group.dropna(
            subset=["PredictedRating"]
        )

        total = len(group)
        predicted_count = len(successful)

        if predicted_count > 0:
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
            predicted_count / total * 100
            if total > 0 else np.nan
        )

        summary_records.append({
            "K": int(k_value),
            "Method": method,
            "Strategy": strategy,
            "TotalTestRatings": total,
            "SuccessfulPredictions": predicted_count,
            "MissingPredictions": total - predicted_count,
            "MAE": mae,
            "RMSE": rmse,
            "CoveragePercent": coverage,
        })

    return per_user, pd.DataFrame(summary_records)


# ============================================================
# TASK 7: RELATIONSHIP BETWEEN NEIGHBOR PRESERVATION AND ERROR
# ============================================================
def analyze_preservation_vs_error(per_user_np, per_user_metrics):
    records = []
    for k_value in sorted(per_user_np["K"].unique()):
        for method in METHODS:
            np_group = per_user_np[
                (per_user_np["K"] == k_value)
                & (per_user_np["Method"] == method)
            ]
            for strategy in [
                "Global",
                "StrictCluster",
                "BoundaryRelaxed",
            ]:

                metric_group = per_user_metrics[
                    (per_user_metrics["K"] == k_value)
                    & (per_user_metrics["Method"] == method)
                    & (per_user_metrics["Strategy"] == strategy)
                ]

                merged = np_group.merge(
                    metric_group[["UserID", "MAE"]],
                    left_on="TargetUserID",
                    right_on="UserID",
                    how="inner",
                ).dropna(subset=["MAE"])

                if len(merged) >= 2:
                    pearson_corr = merged["NP_at_10"].corr(
                        merged["MAE"], method="pearson"
                    )
                    spearman_corr = merged["NP_at_10"].corr(
                        merged["MAE"], method="spearman"
                    )
                else:
                    pearson_corr = np.nan
                    spearman_corr = np.nan

                records.append({
                    "K": int(k_value),
                    "Method": method,
                    "Strategy": strategy,
                    "UsersCompared": len(merged),
                    "PearsonCorrelation_NP_MAE": pearson_corr,
                    "SpearmanCorrelation_NP_MAE": spearman_corr,
                })

    return pd.DataFrame(records)

# ============================================================
# TASK 9: COMPARE COMPUTATIONAL COST
# ============================================================
def calculate_computational_cost(
    clusters,
    top10,
    train,
    runtime,
):

    total_users = int(train["UserID"].nunique())
    target_ids = sorted(top10["TargetUserID"].unique())
    records = []

    for k_value in sorted(clusters["K"].unique()):
        labels = (
            clusters[clusters["K"] == k_value]
            .set_index("UserID")["Cluster"]
            .to_dict()
        )

        strict_comparisons = 0
        global_comparisons = 0
        full_external_search_comparisons = 0

        for target_id in target_ids:
            target_cluster = labels[target_id]
            cluster_size = sum(
                cluster_id == target_cluster
                for cluster_id in labels.values()
            )

            outside_count = total_users - cluster_size
            strict_comparisons += max(cluster_size - 1, 0)
            global_comparisons += max(total_users - 1, 0)
            full_external_search_comparisons += outside_count

        strict_reduction = (
            (1 - strict_comparisons / global_comparisons) * 100
            if global_comparisons > 0 else np.nan
        )

        # Estimated lower-cost scenario only: assumes the global ranking is
        # already available and the best external neighbors can be retrieved
        # without scanning all outside-cluster users. The current implementation
        # ranks outside candidates from all_similarities, so this is not its
        # measured search cost.
        relaxed_checks_if_global_ranking_available = (
            strict_comparisons
            + len(target_ids) * MAX_EXTERNAL_NEIGHBORS
        )

        # Searching every outside-cluster user from scratch.
        relaxed_full_search = (
            strict_comparisons
            + full_external_search_comparisons
        )

        records.append({
            "K": int(k_value),
            "NumberOfTargetUsers": len(target_ids),
            "TotalUsers": total_users,
            "GlobalSimilarityComparisons": global_comparisons,
            "StrictClusterSimilarityComparisons": strict_comparisons,
            "StrictComparisonReductionPercent": strict_reduction,
            "EstimatedRelaxedChecks_IfGlobalRankingAlreadyAvailable": (
                relaxed_checks_if_global_ranking_available
            ),
            "RelaxedSimilarityComparisons_FullExternalSearch": (
                relaxed_full_search
            ),
            "FullExternalSearchEqualsGlobalSearch": (
                relaxed_full_search == global_comparisons
            ),
            "TrainDataFrameMemoryMB_Approx": (
                train.memory_usage(deep=True).sum() / (1024 ** 2)
            ),
        })

    cost = pd.DataFrame(records)

    # Runtime is measured separately for each strategy and averaged across
    # the similarity methods. These are measured code runtimes, not estimates.
    runtime_summary = None

    for strategy in [
        "Global",
        "StrictCluster",
        "BoundaryRelaxed",
    ]:
        strategy_runtime = runtime[
            runtime["Strategy"] == strategy
        ]

        strategy_summary = (
            strategy_runtime.groupby("K")
            .agg(
                **{
                    f"AvgNeighborSelection_{strategy}Seconds": (
                        "NeighborSelectionRuntimeSeconds",
                        "mean",
                    ),
                    f"AvgPrediction_{strategy}Seconds": (
                        "PredictionRuntimeSeconds",
                        "mean",
                    ),
                    f"AvgEndToEnd_{strategy}Seconds": (
                        "EndToEndRuntimeSeconds",
                        "mean",
                    ),
                }
            )
        )

        if runtime_summary is None:
            runtime_summary = strategy_summary
        else:
            runtime_summary = runtime_summary.join(
                strategy_summary,
                how="outer",
            )

    return cost.merge(
        runtime_summary.reset_index(),
        on="K",
        how="left",
    )
# ========
# 13. MAIN
# ========
def main():
    print("=" * 65)
    print("SECTION 3 PART 2 - NEIGHBOR PRESERVATION")
    print("=" * 65)

    (
        top10,
        all_similarities,
        clusters,
        train,
        test,
    ) = load_data()

    counts = top10.groupby(
        ["TargetUserID", "Method"]
    ).size()

    if not (counts == TOP_K).all():
        raise ValueError(
            "Some target users do not have exactly 10 global neighbors. "
            "Check top10_neighbors.csv."
        )

    if clusters.duplicated(["UserID", "K"]).any():
        raise ValueError(
            "cluster_assignments.csv has duplicate UserID-K rows."
        )

    profiles, user_means = build_user_profiles(train)

    print("\nTasks 1 and 2: global Top-10 neighbors and cluster membership")
    membership = build_neighbor_membership(top10, clusters)

    print("\nTasks 3, 4, and 5: calculate NP@10 and lowest five users")
    per_user_np, np_summary, lowest_five = (
        calculate_neighbor_preservation(membership)
    )

    print("\nTasks 6, 8, and 9: compare prediction strategies")
    predictions, runtime = evaluate_all_strategies(
        top10,
        all_similarities,
        clusters,
        train,
        test,
        profiles,
        user_means,
    )

    per_user_metrics, prediction_summary = (
        calculate_prediction_metrics(predictions)
    )

    print("\nTask 7: relationship between NP@10 and prediction error")
    error_correlation = analyze_preservation_vs_error(
        per_user_np,
        per_user_metrics,
    )

    print("\nTask 9: computational cost")
    computational_cost = calculate_computational_cost(
        clusters,
        top10,
        train,
        runtime,
    )

    lowest_keys = lowest_five[
        ["K", "Method", "TargetUserID"]
    ].drop_duplicates()

    lowest_five_metrics = lowest_keys.merge(
        per_user_metrics,
        left_on=["K", "Method", "TargetUserID"],
        right_on=["K", "Method", "UserID"],
        how="left",
    )

    lowest_keys_for_details = lowest_keys.rename(
        columns={"TargetUserID": "UserID"}
    )

    lowest_five_details = predictions.merge(
        lowest_keys_for_details,
        on=["K", "Method", "UserID"],
        how="inner",
    )

    output_files = {
        "neighbor_cluster_membership.csv": membership,
        "neighbor_preservation_per_user.csv": per_user_np,
        "neighbor_preservation_summary.csv": np_summary,
        "lowest5_users.csv": lowest_five,
        "rating_predictions.csv": predictions,
        "prediction_metrics_per_user.csv": per_user_metrics,
        "prediction_comparison_summary.csv": prediction_summary,
        "lowest5_prediction_metrics.csv": lowest_five_metrics,
        "lowest5_prediction_details.csv": lowest_five_details,
        "preservation_error_correlation.csv": error_correlation,
        "computational_cost.csv": computational_cost,
        "prediction_runtime.csv": runtime,
    }

    for filename, dataframe in output_files.items():
        dataframe.to_csv(
            RESULTS_DIR / filename,
            index=False,
        )

    print("\nAverage Neighbor Preservation:")
    print(np_summary.round(4).to_string(index=False))

    print("\nPrediction Comparison:")
    print(prediction_summary.round(4).to_string(index=False))

    print("\nComputational Cost:")
    print(computational_cost.round(3).to_string(index=False))

    print("\nAll results saved to:")
    print(RESULTS_DIR)

    print("=" * 65)
    print("NEIGHBOR PRESERVATION ANALYSIS COMPLETED")
    print("=" * 65)

if __name__ == "__main__":
    main()