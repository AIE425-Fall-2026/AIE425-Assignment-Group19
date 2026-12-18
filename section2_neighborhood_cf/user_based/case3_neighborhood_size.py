#Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd
import prediction as pred

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"

CASE1_DIR = ROOT / "results" / "section2" / "case1"

CASE2_DIR = ROOT / "results" / "section2" / "case2"

RESULTS_DIR = ROOT / "results" / "section2" / "case3"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 425

K_VALUES = [5, 10, 20, 40]

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson"
]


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

    best_beta = pd.read_csv(
        CASE2_DIR / "best_beta_validation.csv"
    )

    return (
        train,
        validation,
        test,
        similarities,
        best_beta
    )


# ==========================================
# 3. APPLY VALIDATION-SELECTED BETA
# ==========================================

def prepare_similarities(
    similarities,
    best_beta
):

    weighted = similarities.copy()

    beta_map = dict(
        zip(
            best_beta["Method"],
            best_beta["Beta"]
        )
    )

    assert set(METHODS).issubset(beta_map)

    for method in METHODS:

        beta = beta_map[method]

        assert beta > 0

        factor = np.minimum(
            weighted["CommonRatings"] / beta,
            1.0
        )

        weighted[method] = (
            weighted[method] * factor
        )

        print(
            f"{method}: Selected Beta = {beta}"
        )

    return weighted, beta_map


# ==========================================
# 4. VERIFY CANDIDATE SIMILARITIES
# ==========================================

def verify_similarities(similarities):

    assert not similarities.duplicated(
        subset=[
            "TargetUserID",
            "NeighborUserID"
        ]
    ).any()

    assert (
        similarities["TargetUserID"]
        != similarities["NeighborUserID"]
    ).all()

    assert (
        similarities["CommonRatings"] >= 2
    ).all()

    print(
        "Candidate similarity verification passed."
    )


# ==========================================
# 5. RUN NEIGHBORHOOD SIZE EXPERIMENTS
# ==========================================

def run_experiments(
    validation,
    test,
    similarities,
    profiles,
    user_means,
    beta_map
):

    all_predictions = []
    all_metrics = []

    original_k = pred.TOP_K

    try:

        for split_name, data in [
            ("Validation", validation),
            ("Test", test)
        ]:

            for k in K_VALUES:

                print("\n" + "=" * 60)

                print("Data split:", split_name)

                print("Neighborhood size:", k)

                # Change the neighborhood size
                # in the existing prediction module.

                pred.TOP_K = k

                predictions = (
                    pred.generate_predictions(
                        data,
                        similarities,
                        profiles,
                        user_means
                    )
                )

                metrics = pred.evaluate_predictions(
                    predictions
                )

                predictions["K"] = k
                predictions["Split"] = split_name

                predictions["Beta"] = (
                    predictions["Method"]
                    .map(beta_map)
                )

                metrics["K"] = k
                metrics["Split"] = split_name

                metrics["Beta"] = (
                    metrics["Method"]
                    .map(beta_map)
                )

                # At most k neighbors can contribute.
                assert (
                    predictions["UsedNeighbors"] <= k
                ).all()

                assert (
                    predictions["SelectedNeighbors"] <= k
                ).all()

                valid_predictions = (
                    predictions["PredictedRating"]
                    .dropna()
                )

                assert valid_predictions.between(
                    1, 5
                ).all()

                all_predictions.append(predictions)

                all_metrics.append(metrics)

    finally:

        # Restore the original module setting.
        pred.TOP_K = original_k

    return (
        pd.concat(
            all_predictions,
            ignore_index=True
        ),

        pd.concat(
            all_metrics,
            ignore_index=True
        )
    )


# ==========================================
# 6. VERIFY K=10 AGAINST CASE STUDY 2
# ==========================================

def verify_baseline(metrics, beta_map):

    previous = pd.read_csv(
        CASE2_DIR / "discount_metrics.csv"
    )

    previous = previous[
        previous["Beta"]
        == previous["Method"].map(beta_map)
    ].copy()

    current = metrics[
        metrics["K"] == 10
    ].copy()

    columns = [
        "Split",
        "Method",
        "Beta",
        "TotalTestRatings",
        "SuccessfulPredictions",
        "MAE",
        "RMSE",
        "CoveragePercent"
    ]

    previous = (
        previous[columns]
        .sort_values(["Split", "Method"])
        .reset_index(drop=True)
    )

    current = (
        current[columns]
        .sort_values(["Split", "Method"])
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
        "\nCase 2 baseline verification passed "
        "for k = 10."
    )


# ==========================================
# 7. ANALYZE RATING EVIDENCE
# ==========================================

def analyze_evidence(predictions):

    records = []

    for (split, method, k), group in (
        predictions.groupby(
            ["Split", "Method", "K"]
        )
    ):

        records.append({

            "Split": split,

            "Method": method,

            "K": k,

            "MeanEligibleNeighbors":
                group["EligibleNeighbors"].mean(),

            "MeanSelectedNeighbors":
                group["SelectedNeighbors"].mean(),

            "MeanUsedNeighbors":
                group["UsedNeighbors"].mean(),

            "FullNeighborhoodPercent":
                (group["UsedNeighbors"] == k)
                .mean() * 100,

            "ZeroNeighborPredictions":
                int(
                    (group["UsedNeighbors"] == 0)
                    .sum()
                )

        })

    return pd.DataFrame(records)


# ==========================================
# 8. COMPARE IDENTICAL EVALUATION PAIRS
# ==========================================

def evaluate_common_pairs(predictions):

    records = []

    for split, group in predictions.groupby("Split"):

        available = group.dropna(
            subset=["PredictedRating"]
        ).copy()

        available["Configuration"] = (
            available["Method"]
            + "_"
            + available["K"].astype(str)
        )

        counts = available.groupby(
            ["UserID", "MovieID"]
        )["Configuration"].nunique()

        common = counts[
            counts == len(METHODS) * len(K_VALUES)
        ].reset_index()[["UserID", "MovieID"]]

        matched = available.merge(
            common,
            on=["UserID", "MovieID"],
            how="inner"
        )

        for (method, k), config in (
            matched.groupby(["Method", "K"])
        ):

            errors = (
                config["ActualRating"]
                - config["PredictedRating"]
            )

            records.append({

                "Split": split,

                "Method": method,

                "K": k,

                "CommonPairs": len(config),

                "MAE": np.mean(
                    np.abs(errors)
                ),

                "RMSE": np.sqrt(
                    np.mean(errors ** 2)
                )

            })

    return pd.DataFrame(records)


# ==========================================
# 9. SELECT BEST K USING VALIDATION
# ==========================================

def select_best_k(metrics):

    validation = metrics[
        metrics["Split"] == "Validation"
    ].dropna(subset=["MAE", "RMSE"]).copy()

    # Since candidate eligibility is unchanged
    # with k, coverage should remain constant.

    coverage_counts = validation.groupby(
        "Method"
    )["CoveragePercent"].nunique()

    if (coverage_counts > 1).any():

        print(
            "Warning: Coverage differs across k. "
            "Review the results before selection."
        )

    # Primary criterion: MAE
    # Secondary criterion: RMSE
    # Prefer smaller k when accuracy is equal.

    best = validation.sort_values(
        ["Method", "MAE", "RMSE", "K"],
        ascending=[True, True, True, True]
    ).groupby("Method").head(1).copy()

    return best


# ==========================================
# 10. USER-LEVEL PERFORMANCE
# ==========================================

def analyze_user_performance(predictions):

    test = predictions[
        predictions["Split"] == "Test"
    ].dropna(subset=["PredictedRating"]).copy()

    # Compare identical test observations
    # across all k values within each method.

    counts = test.groupby(
        ["Method", "UserID", "MovieID"]
    )["K"].nunique()

    common = counts[
        counts == len(K_VALUES)
    ].reset_index()[
        ["Method", "UserID", "MovieID"]
    ]

    test = test.merge(
        common,
        on=["Method", "UserID", "MovieID"],
        how="inner"
    )

    test["AbsoluteError"] = abs(
        test["ActualRating"]
        - test["PredictedRating"]
    )

    test["SquaredError"] = (
        test["ActualRating"]
        - test["PredictedRating"]
    ) ** 2

    user_metrics = test.groupby(
        ["Method", "UserID", "K"],
        as_index=False
    ).agg(

        EvaluatedRatings=(
            "AbsoluteError", "size"
        ),

        MAE=(
            "AbsoluteError", "mean"
        ),

        MSE=(
            "SquaredError", "mean"
        ),

        MeanUsedNeighbors=(
            "UsedNeighbors", "mean"
        )

    )

    user_metrics["RMSE"] = np.sqrt(
        user_metrics["MSE"]
    )

    return user_metrics


# ==========================================
# 11. FIND USERS WHOSE ACCURACY WORSENED
# ==========================================

def find_worsened_users(user_metrics):

    records = []

    for small_k, large_k in [
        (5, 10),
        (10, 20),
        (20, 40),
        (5, 40)
    ]:

        smaller = user_metrics[
            user_metrics["K"] == small_k
        ].copy()

        larger = user_metrics[
            user_metrics["K"] == large_k
        ].copy()

        comparison = smaller.merge(
            larger,
            on=["Method", "UserID"],
            suffixes=("_Small", "_Large")
        )

        comparison["SmallK"] = small_k

        comparison["LargeK"] = large_k

        comparison["MAEIncrease"] = (
            comparison["MAE_Large"]
            - comparison["MAE_Small"]
        )

        comparison["AdditionalNeighbors"] = (
            comparison["MeanUsedNeighbors_Large"]
            - comparison["MeanUsedNeighbors_Small"]
        )

        worsened = comparison[
            comparison["MAEIncrease"] > 1e-10
        ].copy()

        records.append(worsened)

    worsened = pd.concat(
        records,
        ignore_index=True
    )

    examples = worsened[
        worsened["AdditionalNeighbors"] > 0
    ].sort_values(
        "MAEIncrease",
        ascending=False
    ).drop_duplicates(
        subset=["UserID"]
    ).head(5)

    return worsened, examples


# ==========================================
# 12. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)

    print(
        "CASE STUDY 3 - NEIGHBORHOOD SIZE"
    )

    print("=" * 60)

    (
        train,
        validation,
        test,
        similarities,
        best_beta
    ) = load_data()

    print("Training ratings:", len(train))

    print(
        "Target validation ratings:",
        len(validation)
    )

    print("Target test ratings:", len(test))

    print("\n--- SELECTED BETA VALUES ---")

    similarities, beta_map = (
        prepare_similarities(
            similarities,
            best_beta
        )
    )

    verify_similarities(similarities)

    profiles, user_means = (
        pred.build_user_profiles(train)
    )

    predictions, metrics = run_experiments(
        validation,
        test,
        similarities,
        profiles,
        user_means,
        beta_map
    )

    verify_baseline(metrics, beta_map)

    evidence = analyze_evidence(
        predictions
    )

    common_metrics = evaluate_common_pairs(
        predictions
    )

    best_k = select_best_k(metrics)

    selected_test = metrics[
        metrics["Split"] == "Test"
    ].merge(
        best_k[["Method", "K"]],
        on=["Method", "K"],
        how="inner"
    )

    user_metrics = analyze_user_performance(
        predictions
    )

    worsened, examples = find_worsened_users(
        user_metrics
    )

    # ======================================
    # 13. SAVE ALL RESULTS
    # ======================================

    outputs = {

        "neighborhood_predictions.csv":
            predictions,

        "neighborhood_metrics.csv":
            metrics,

        "neighbor_evidence_summary.csv":
            evidence,

        "common_pair_metrics.csv":
            common_metrics,

        "best_k_validation.csv":
            best_k,

        "selected_k_test_results.csv":
            selected_test,

        "user_level_metrics.csv":
            user_metrics,

        "worsened_user_comparisons.csv":
            worsened,

        "worsened_user_examples.csv":
            examples

    }

    for filename, data in outputs.items():

        data.to_csv(
            RESULTS_DIR / filename,
            index=False
        )

    # ======================================
    # 14. PRINT RESULTS
    # ======================================

    columns = [
        "Method",
        "Beta",
        "K",
        "SuccessfulPredictions",
        "MAE",
        "RMSE",
        "CoveragePercent"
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

    print("\n--- BEST K USING VALIDATION ---")

    print(
        best_k[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- SELECTED CONFIGURATION TEST RESULTS ---")

    print(
        selected_test[columns]
        .round(4)
        .to_string(index=False)
    )

    print("\n--- TEST NEIGHBOR EVIDENCE ---")

    print(
        evidence[
            evidence["Split"] == "Test"
        ].round(4).to_string(index=False)
    )

    print("\n--- USERS WITH WORSENED ACCURACY ---")

    example_columns = [
        "Method",
        "UserID",
        "SmallK",
        "LargeK",
        "MAE_Small",
        "MAE_Large",
        "MAEIncrease",
        "AdditionalNeighbors"
    ]

    print(
        examples[example_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)

    print(
        "CASE STUDY 3 - NEIGHBORHOOD SIZE COMPLETED"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
