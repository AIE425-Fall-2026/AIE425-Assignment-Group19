# Toaa Kilany 223106085
from pathlib import Path
from time import perf_counter
import sys

import numpy as np
import pandas as pd

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"

CASE1_DIR = ROOT / "results" / "section2" / "case1"

CASE3_DIR = ROOT / "results" / "section2" / "case3"

RESULTS_DIR = ROOT / "results" / "section3" / "part1"

USER_BASED_DIR = (
    ROOT / "section2_neighborhood_cf" / "user_based"
)

sys.path.insert(0, str(USER_BASED_DIR))

import prediction as pred

METHOD = "MeanCenteredCosine"

BETA = 40

NEIGHBORHOOD_SIZE = 20

SELECTED_K = 5

K_VALUES = [5, 10, 15, 20, 30, 50]


# ==========================================
# 2. LOAD DATA
# ==========================================

def load_data():

    train = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    validation = pd.read_csv(
        DATA_DIR / "validation.csv"
    )

    test = pd.read_csv(
        DATA_DIR / "target_test.csv"
    )

    target_users = pd.read_csv(
        DATA_DIR / "target_users.csv"
    )

    validation = validation[
        validation["UserID"].isin(
            target_users["UserID"]
        )
    ].copy()

    similarities = pd.read_csv(
        CASE1_DIR / "all_similarities.csv"
    )

    assignments = pd.read_csv(
        RESULTS_DIR / "cluster_assignments.csv"
    )

    clustering_metrics = pd.read_csv(
        RESULTS_DIR / "clustering_metrics.csv"
    )

    return (
        train,
        validation,
        test,
        target_users,
        similarities,
        assignments,
        clustering_metrics
    )


# ==========================================
# 3. APPLY SIGNIFICANCE WEIGHTING
# ==========================================

def prepare_similarities(similarities):

    weighted = similarities[[
        "TargetUserID",
        "NeighborUserID",
        "CommonRatings",
        METHOD
    ]].copy()

    weighted["OriginalSimilarity"] = (
        weighted[METHOD]
    )

    weighted["DiscountFactor"] = np.minimum(
        weighted["CommonRatings"] / BETA,
        1.0
    )

    weighted["Similarity"] = (
        weighted[METHOD]
        * weighted["DiscountFactor"]
    )

    assert not weighted.duplicated(
        subset=[
            "TargetUserID",
            "NeighborUserID"
        ]
    ).any()

    assert (
        weighted["TargetUserID"]
        != weighted["NeighborUserID"]
    ).all()

    return weighted


# ==========================================
# 4. BUILD CLUSTER MAP
# ==========================================

def build_cluster_map(assignments, K):

    selected = assignments[
        assignments["K"] == K
    ].copy()

    assert not selected[
        "UserID"
    ].duplicated().any()

    assert selected[
        "Cluster"
    ].nunique() == K

    return dict(zip(
        selected["UserID"],
        selected["Cluster"]
    ))


# ==========================================
# 5. RESTRICT CANDIDATES TO SAME CLUSTER
# ==========================================

def restrict_to_cluster(
    similarities,
    cluster_map
):

    restricted = similarities.copy()

    restricted["TargetCluster"] = (
        restricted["TargetUserID"]
        .map(cluster_map)
    )

    restricted["NeighborCluster"] = (
        restricted["NeighborUserID"]
        .map(cluster_map)
    )

    assert restricted[[
        "TargetCluster",
        "NeighborCluster"
    ]].notna().all().all()

    restricted = restricted[

        restricted["TargetCluster"]
        == restricted["NeighborCluster"]

    ].copy()

    return restricted


# ==========================================
# 6. BUILD SIMILARITY GROUPS
# ==========================================

def build_similarity_groups(similarities):

    groups = {}

    for user_id, group in similarities.groupby(
        "TargetUserID"
    ):

        groups[user_id] = group[[
            "NeighborUserID",
            "Similarity"
        ]].copy()

    return groups


# ==========================================
# 7. GENERATE PREDICTIONS
# ==========================================

def generate_predictions(
    data,
    similarity_groups,
    profiles,
    user_means,
    model_name,
    K,
    split_name,
    cluster_map=None
):

    records = []

    original_k = pred.TOP_K

    pred.TOP_K = NEIGHBORHOOD_SIZE

    try:

        for row in data.itertuples():

            user_id = row.UserID

            movie_id = row.MovieID

            actual = row.Rating

            candidates = similarity_groups.get(
                user_id
            )

            candidate_count = (
                len(candidates)
                if candidates is not None
                else 0
            )

            neighbors, eligible_count = (
                pred.select_eligible_neighbors(

                    user_id,

                    movie_id,

                    METHOD,

                    similarity_groups,

                    profiles

                )
            )

            prediction, used = (
                pred.predict_rating(

                    user_id,

                    movie_id,

                    neighbors,

                    profiles,

                    user_means,

                    METHOD

                )
            )

            cluster = (

                cluster_map.get(user_id)

                if cluster_map is not None

                else -1

            )

            records.append({

                "Model": model_name,

                "K": K,

                "Split": split_name,

                "Method": METHOD,

                "Beta": BETA,

                "NeighborhoodSize":
                    NEIGHBORHOOD_SIZE,

                "UserID": user_id,

                "MovieID": movie_id,

                "Cluster": cluster,

                "ActualRating": actual,

                "PredictedRating": prediction,

                "CandidateNeighbors":
                    candidate_count,

                "EligibleNeighbors":
                    eligible_count,

                "SelectedNeighbors":
                    len(neighbors),

                "UsedNeighbors": used

            })

    finally:

        pred.TOP_K = original_k

    predictions = pd.DataFrame(records)

    assert (
        predictions["UsedNeighbors"]
        <= NEIGHBORHOOD_SIZE
    ).all()

    assert (
        predictions["UsedNeighbors"]
        <= predictions["EligibleNeighbors"]
    ).all()

    return predictions


# ==========================================
# 8. EVALUATION METRICS
# ==========================================

def evaluate_predictions(predictions):

    valid = predictions.dropna(
        subset=["PredictedRating"]
    )

    total = len(predictions)

    successful = len(valid)

    if successful > 0:

        errors = (

            valid["ActualRating"]

            - valid["PredictedRating"]

        )

        mae = np.mean(
            np.abs(errors)
        )

        rmse = np.sqrt(
            np.mean(errors ** 2)
        )

    else:

        mae = np.nan

        rmse = np.nan

    return {

        "TotalRatings": total,

        "SuccessfulPredictions": successful,

        "MissingPredictions":
            total - successful,

        "MAE": mae,

        "RMSE": rmse,

        "CoveragePercent":

            successful / total * 100

            if total else np.nan,

        "MeanCandidateNeighbors":

            predictions["CandidateNeighbors"].mean(),

        "MeanEligibleNeighbors":

            predictions["EligibleNeighbors"].mean(),

        "MeanUsedNeighbors":

            predictions["UsedNeighbors"].mean()

    }


# ==========================================
# 9. VERIFY GLOBAL CF BASELINE
# ==========================================

def verify_global_baseline(metrics):

    previous = pd.read_csv(

        CASE3_DIR / "neighborhood_metrics.csv"

    )

    previous = previous[

        (previous["Method"] == METHOD)

        & (previous["Beta"] == BETA)

        & (previous["K"] == NEIGHBORHOOD_SIZE)

    ].copy()

    current = metrics[

        metrics["Model"] == "GlobalCF"

    ].copy()

    columns = [

        "Split",

        "SuccessfulPredictions",

        "MAE",

        "RMSE",

        "CoveragePercent"

    ]

    previous = (

        previous[columns]

        .sort_values("Split")

        .reset_index(drop=True)

    )

    current = (

        current[columns]

        .sort_values("Split")

        .reset_index(drop=True)

    )

    pd.testing.assert_frame_equal(

        previous,

        current,

        check_dtype=False,

        rtol=1e-9,

        atol=1e-9

    )

    print(
        "\nGlobal CF baseline verification passed."
    )


# ==========================================
# 10. MATCHED-PAIR COMPARISON
# ==========================================

def compare_with_global(predictions):

    baseline = predictions[

        predictions["Model"] == "GlobalCF"

    ][[

        "Split",

        "UserID",

        "MovieID",

        "ActualRating",

        "PredictedRating"

    ]].rename(columns={

        "PredictedRating":

            "GlobalPrediction"

    })

    clustered = predictions[

        predictions["Model"] == "ClusterCF"

    ].copy()

    comparison = clustered.merge(

        baseline,

        on=[

            "Split",

            "UserID",

            "MovieID",

            "ActualRating"

        ],

        how="inner"

    )

    comparison = comparison.dropna(

        subset=[

            "PredictedRating",

            "GlobalPrediction"

        ]

    ).copy()

    comparison["GlobalError"] = abs(

        comparison["ActualRating"]

        - comparison["GlobalPrediction"]

    )

    comparison["ClusterError"] = abs(

        comparison["ActualRating"]

        - comparison["PredictedRating"]

    )

    comparison["ErrorDifference"] = (

        comparison["ClusterError"]

        - comparison["GlobalError"]

    )

    records = []

    for (split, K), group in comparison.groupby(
        ["Split", "K"]
    ):

        records.append({

            "Split": split,

            "K": K,

            "CommonPairs": len(group),

            "GlobalMAE":
                group["GlobalError"].mean(),

            "ClusterMAE":
                group["ClusterError"].mean(),

            "GlobalRMSE":

                np.sqrt(np.mean(
                    group["GlobalError"] ** 2
                )),

            "ClusterRMSE":

                np.sqrt(np.mean(
                    group["ClusterError"] ** 2
                )),

            "ImprovedPredictions":

                int((
                    group["ErrorDifference"] < -1e-10
                ).sum()),

            "WorsenedPredictions":

                int((
                    group["ErrorDifference"] > 1e-10
                ).sum()),

            "UnchangedPredictions":

                int((
                    group["ErrorDifference"].abs() <= 1e-10
                ).sum())

        })

    return comparison, pd.DataFrame(records)


# ==========================================
# 11. COMPUTATIONAL SEARCH SPACE
# ==========================================

def analyze_search_space(
    target_users,
    cluster_map,
    global_pairs,
    restricted_pairs,
    K
):

    sizes = pd.Series(

        list(cluster_map.values())

    ).value_counts()

    n_users = len(cluster_map)

    targets = target_users["UserID"]

    records = []

    for user_id in targets:

        cluster = cluster_map[user_id]

        global_candidates = n_users - 1

        cluster_candidates = int(
            sizes[cluster] - 1
        )

        global_eligible_pairs = int((

            global_pairs["TargetUserID"]
            == user_id

        ).sum())

        cluster_eligible_pairs = int((

            restricted_pairs["TargetUserID"]
            == user_id

        ).sum())

        records.append({

            "K": K,

            "UserID": user_id,

            "Cluster": cluster,

            "GlobalPotentialCandidates":
                global_candidates,

            "ClusterPotentialCandidates":
                cluster_candidates,

            "PotentialSearchReductionPercent":

                (
                    1 - cluster_candidates
                    / global_candidates
                ) * 100,

            "GlobalEligiblePairs":
                global_eligible_pairs,

            "ClusterEligiblePairs":
                cluster_eligible_pairs,

            "EligiblePairReductionPercent":

                (
                    1 - cluster_eligible_pairs
                    / global_eligible_pairs
                ) * 100

                if global_eligible_pairs > 0

                else np.nan

        })

    return pd.DataFrame(records)


# ==========================================
# 12. CLUSTER-LEVEL PERFORMANCE
# ==========================================

def analyze_cluster_performance(predictions):

    clustered = predictions[

        (predictions["Model"] == "ClusterCF")

        & (predictions["Split"] == "Test")

        & (predictions["K"] == SELECTED_K)

    ]

    records = []

    for cluster, group in clustered.groupby(
        "Cluster"
    ):

        result = evaluate_predictions(group)

        result["Cluster"] = cluster

        result["K"] = SELECTED_K

        result["TargetUsers"] = (
            group["UserID"].nunique()
        )

        records.append(result)

    return pd.DataFrame(records)


# ==========================================
# 13. MAIN EXPERIMENT
# ==========================================

def main():

    print("=" * 60)

    print(
        "SECTION 3 - CLUSTERING-BASED CF"
    )

    print("=" * 60)

    (

        train,

        validation,

        test,

        target_users,

        similarities,

        assignments,

        clustering_metrics

    ) = load_data()

    print("Training ratings:", len(train))

    print(
        "Training users:",
        train["UserID"].nunique()
    )

    print(
        "Validation ratings:",
        len(validation)
    )

    print("Test ratings:", len(test))

    print("Similarity method:", METHOD)

    print("Discount Beta:", BETA)

    print(
        "Neighborhood size:",
        NEIGHBORHOOD_SIZE
    )

    profiles, user_means = (
        pred.build_user_profiles(train)
    )

    weighted = prepare_similarities(
        similarities
    )

    all_predictions = []

    all_metrics = []

    all_search_records = []

    # ======================================
    # 14. GLOBAL CF
    # ======================================

    print("\nRunning Global CF...")

    start = perf_counter()

    global_groups = build_similarity_groups(
        weighted
    )

    preparation_time = (
        perf_counter() - start
    )

    for split_name, data in [

        ("Validation", validation),

        ("Test", test)

    ]:

        start = perf_counter()

        predictions = generate_predictions(

            data,

            global_groups,

            profiles,

            user_means,

            "GlobalCF",

            0,

            split_name

        )

        prediction_time = (
            perf_counter() - start
        )

        result = evaluate_predictions(
            predictions
        )

        result.update({

            "Model": "GlobalCF",

            "K": 0,

            "Split": split_name,

            "PreparationTimeSeconds":
                preparation_time,

            "PredictionTimeSeconds":
                prediction_time,

            "CandidatePairs":
                len(weighted)

        })

        all_predictions.append(predictions)

        all_metrics.append(result)

        print(
            split_name,
            "MAE:",
            round(result["MAE"], 4)
        )

    # ======================================
    # 15. CLUSTER-BASED CF
    # ======================================

    for K in K_VALUES:

        print("\n" + "=" * 60)

        print("Testing Cluster CF with K =", K)

        print("=" * 60)

        start = perf_counter()

        cluster_map = build_cluster_map(

            assignments,

            K

        )

        assert set(cluster_map) == set(profiles)

        restricted = restrict_to_cluster(

            weighted,

            cluster_map

        )

        similarity_groups = (

            build_similarity_groups(restricted)

        )

        preparation_time = (

            perf_counter() - start

        )

        search_records = analyze_search_space(

            target_users,

            cluster_map,

            weighted,

            restricted,

            K

        )

        all_search_records.append(
            search_records
        )

        print(
            "Global candidate pairs:",
            len(weighted)
        )

        print(
            "Cluster candidate pairs:",
            len(restricted)
        )

        for split_name, data in [

            ("Validation", validation),

            ("Test", test)

        ]:

            start = perf_counter()

            predictions = generate_predictions(

                data,

                similarity_groups,

                profiles,

                user_means,

                "ClusterCF",

                K,

                split_name,

                cluster_map

            )

            prediction_time = (

                perf_counter() - start

            )

            result = evaluate_predictions(
                predictions
            )

            result.update({

                "Model": "ClusterCF",

                "K": K,

                "Split": split_name,

                "PreparationTimeSeconds":
                    preparation_time,

                "PredictionTimeSeconds":
                    prediction_time,

                "CandidatePairs":
                    len(restricted)

            })

            all_predictions.append(
                predictions
            )

            all_metrics.append(result)

            print(
                split_name,
                "MAE:",
                round(result["MAE"], 4),
                "| Coverage:",
                round(result["CoveragePercent"], 4)
            )

    # ======================================
    # 16. COMBINE RESULTS
    # ======================================

    predictions = pd.concat(

        all_predictions,

        ignore_index=True

    )

    metrics = pd.DataFrame(all_metrics)

    verify_global_baseline(metrics)

    comparison, matched_metrics = (

        compare_with_global(predictions)

    )

    search_records = pd.concat(

        all_search_records,

        ignore_index=True

    )

    search_summary = search_records.groupby(

        "K",

        as_index=False

    ).agg(

        MeanGlobalCandidates=(

            "GlobalPotentialCandidates",

            "mean"

        ),

        MeanClusterCandidates=(

            "ClusterPotentialCandidates",

            "mean"

        ),

        MeanPotentialReductionPercent=(

            "PotentialSearchReductionPercent",

            "mean"

        ),

        MeanEligiblePairReductionPercent=(

            "EligiblePairReductionPercent",

            "mean"

        )

    )

    cluster_performance = (

        analyze_cluster_performance(predictions)

    )

    # ======================================
    # 17. CLUSTER QUALITY VS CF QUALITY
    # ======================================

    quality_comparison = metrics[

        metrics["Model"] == "ClusterCF"

    ].merge(

        clustering_metrics[[

            "K",

            "WCSS",

            "SilhouetteScore",

            "MinClusterSize",

            "MaxClusterSize",

            "ClusteringTimeSeconds",

            "SilhouetteTimeSeconds"

        ]],

        on="K",

        how="inner"

    )

    selected_comparison = metrics[

        (metrics["Model"] == "GlobalCF")

        | (metrics["K"] == SELECTED_K)

    ].copy()

    # ======================================
    # 18. RUNTIME COMPARISON
    # ======================================

    global_times = metrics[

        metrics["Model"] == "GlobalCF"

    ][[

        "Split",

        "PredictionTimeSeconds"

    ]].rename(columns={

        "PredictionTimeSeconds":

            "GlobalPredictionTime"

    })

    runtime_comparison = metrics[

        metrics["Model"] == "ClusterCF"

    ].merge(

        global_times,

        on="Split",

        how="inner"

    )

    runtime_comparison["PredictionSpeedup"] = (

        runtime_comparison["GlobalPredictionTime"]

        / runtime_comparison["PredictionTimeSeconds"]

    )

    runtime_comparison["RuntimeReductionPercent"] = (

        1 - runtime_comparison["PredictionTimeSeconds"]

        / runtime_comparison["GlobalPredictionTime"]

    ) * 100

    # ======================================
    # 19. SAVE RESULTS
    # ======================================

    outputs = {

        "clustering_cf_predictions.csv":

            predictions,

        "clustering_cf_metrics.csv":

            metrics,

        "global_cluster_matched_predictions.csv":

            comparison,

        "global_cluster_matched_metrics.csv":

            matched_metrics,

        "cluster_search_space_details.csv":

            search_records,

        "cluster_search_space_summary.csv":

            search_summary,

        "selected_cluster_performance.csv":

            cluster_performance,

        "clustering_vs_recommendation_quality.csv":

            quality_comparison,

        "selected_global_cluster_comparison.csv":

            selected_comparison,

        "clustering_cf_runtime.csv":

            runtime_comparison

    }

    for filename, data in outputs.items():

        data.to_csv(

            RESULTS_DIR / filename,

            index=False

        )

    # ======================================
    # 20. PRINT RESULTS
    # ======================================

    columns = [

        "Model",

        "K",

        "SuccessfulPredictions",

        "MAE",

        "RMSE",

        "CoveragePercent",

        "MeanUsedNeighbors"

    ]

    print("\n--- VALIDATION RESULTS ---")

    print(

        metrics[

            metrics["Split"] == "Validation"

        ][columns].round(4).to_string(index=False)

    )

    print("\n--- TEST RESULTS ---")

    print(

        metrics[

            metrics["Split"] == "Test"

        ][columns].round(4).to_string(index=False)

    )

    print("\n--- SELECTED K=5 VS GLOBAL CF ---")

    print(

        selected_comparison[

            selected_comparison["Split"] == "Test"

        ][columns].round(4).to_string(index=False)

    )

    print("\n--- MATCHED TEST PAIR COMPARISON ---")

    print(

        matched_metrics[

            matched_metrics["Split"] == "Test"

        ].round(4).to_string(index=False)

    )

    print("\n--- SEARCH SPACE REDUCTION ---")

    print(

        search_summary.round(4)

        .to_string(index=False)

    )

    print("\n--- CLUSTER-LEVEL PERFORMANCE ---")

    cluster_columns = [

        "Cluster",

        "TargetUsers",

        "TotalRatings",

        "MAE",

        "RMSE",

        "CoveragePercent",

        "MeanUsedNeighbors"

    ]

    print(

        cluster_performance[cluster_columns]

        .round(4).to_string(index=False)

    )

    print("\n--- CLUSTERING VS RECOMMENDATION QUALITY ---")

    print(

        quality_comparison[

            quality_comparison["Split"] == "Test"

        ][[

            "K",

            "WCSS",

            "SilhouetteScore",

            "MAE",

            "RMSE",

            "CoveragePercent"

        ]].round(4).to_string(index=False)

    )

    print("\n--- PREDICTION RUNTIME COMPARISON ---")

    print(

        runtime_comparison[

            runtime_comparison["Split"] == "Test"

        ][[

            "K",

            "GlobalPredictionTime",

            "PredictionTimeSeconds",

            "PredictionSpeedup",

            "RuntimeReductionPercent"

        ]].round(4).to_string(index=False)

    )

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)

    print("CLUSTERING-BASED CF COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
