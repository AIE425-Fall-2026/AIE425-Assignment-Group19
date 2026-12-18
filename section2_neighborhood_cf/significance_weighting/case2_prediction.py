#Toaa Kilany 223106085
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"

CASE1_DIR = ROOT / "results" / "section2" / "case1"

RESULTS_DIR = ROOT / "results" / "section2" / "case2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

USER_BASED_DIR = (
    ROOT / "section2_neighborhood_cf" / "user_based"
)

sys.path.insert(0, str(USER_BASED_DIR))

from prediction import (
    build_user_profiles,
    generate_predictions,
    evaluate_predictions
)

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson"
]

BETAS = [0, 5, 10, 20, 40]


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

    original_neighbors = pd.read_csv(
        CASE1_DIR / "top10_neighbors.csv"
    )

    discounted_neighbors = pd.read_csv(
        RESULTS_DIR / "discounted_neighbors.csv"
    )

    return (
        train,
        validation,
        test,
        original_neighbors,
        discounted_neighbors
    )


# ==========================================
# 3. VERIFY NEIGHBOR CONFIGURATIONS
# ==========================================

def verify_neighbors(neighbors):

    assert neighbors["Similarity"].notna().all()

    assert (neighbors["Similarity"] > 0).all()

    assert not neighbors.duplicated(
        subset=[
            "TargetUserID",
            "Method",
            "NeighborUserID"
        ]
    ).any()

    counts = neighbors.groupby(
        ["TargetUserID", "Method"]
    ).size()

    assert (counts <= 10).all()


# ==========================================
# 4. RUN RATING PREDICTIONS
# ==========================================

def run_experiments(
    validation,
    test,
    original_neighbors,
    discounted_neighbors,
    profiles,
    user_means
):

    # Prediction needs all candidate pairs, not the global top-ten tables.
    # Use the same CSV parser as Case 1.  The beta=0 baseline must reproduce
    # Case 1 predictions exactly, including its established tie behaviour.
    original_similarities = pd.read_csv(CASE1_DIR / "all_similarities.csv")
    discounted_similarities = pd.read_csv(RESULTS_DIR / "discounted_similarities.csv")

    all_predictions = []
    all_metrics = []

    for split_name, data in [
        ("Validation", validation),
        ("Test", test)
    ]:

        for beta in BETAS:

            print("\n" + "=" * 60)

            print("Data split:", split_name)

            if beta == 0:

                print("Baseline - No Discounting")

                neighbors = original_similarities.copy()

            else:

                print("Beta:", beta)

                neighbors = discounted_similarities[
                    discounted_similarities["Beta"] == beta
                ].copy()

            assert not neighbors.duplicated(["TargetUserID", "NeighborUserID"]).any()
            assert len(neighbors) == len(original_similarities)
            assert set(METHODS).issubset(neighbors.columns)

            predictions = generate_predictions(
                data,
                neighbors,
                profiles,
                user_means
            )

            metrics = evaluate_predictions(
                predictions
            )

            predictions["Beta"] = beta
            predictions["Split"] = split_name

            metrics["Beta"] = beta
            metrics["Split"] = split_name

            all_predictions.append(predictions)
            all_metrics.append(metrics)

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
# 5. VERIFY CASE 1 BASELINE
# ==========================================

def verify_baseline(metrics):

    old = pd.read_csv(
        CASE1_DIR / "evaluation_metrics.csv"
    )

    new = metrics[
        (metrics["Beta"] == 0)
        & (metrics["Split"] == "Test")
    ]

    columns = [
        "Method",
        "SuccessfulPredictions",
        "MAE",
        "RMSE",
        "CoveragePercent"
    ]

    old = old[columns].sort_values(
        "Method"
    ).reset_index(drop=True)

    new = new[columns].sort_values(
        "Method"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(
        old,
        new,
        check_dtype=False,
        rtol=1e-9,
        atol=1e-9
    )

    print("\nCase 1 prediction baseline verified.")


# ==========================================
# 6. COMPARE BEFORE AND AFTER DISCOUNTING
# ==========================================

def compare_predictions(predictions):

    baseline = predictions[
        predictions["Beta"] == 0
    ].copy()

    discounted = predictions[
        predictions["Beta"] > 0
    ].copy()

    baseline = baseline[[
        "UserID",
        "MovieID",
        "Method",
        "Split",
        "ActualRating",
        "PredictedRating",
        "UsedNeighbors"
    ]].rename(columns={

        "PredictedRating":
            "BaselinePrediction",

        "UsedNeighbors":
            "BaselineUsedNeighbors"
    })

    comparison = discounted.merge(
        baseline,
        on=[
            "UserID",
            "MovieID",
            "Method",
            "Split",
            "ActualRating"
        ],
        how="inner"
    )

    comparison = comparison.dropna(
        subset=[
            "PredictedRating",
            "BaselinePrediction"
        ]
    ).copy()

    comparison["BaselineError"] = abs(
        comparison["ActualRating"]
        - comparison["BaselinePrediction"]
    )

    comparison["DiscountedError"] = abs(
        comparison["ActualRating"]
        - comparison["PredictedRating"]
    )

    comparison["ErrorImprovement"] = (
        comparison["BaselineError"]
        - comparison["DiscountedError"]
    )

    return comparison


# ==========================================
# 7. COMMON-PAIR EVALUATION
# ==========================================

def evaluate_common_pairs(comparison):

    records = []

    for (split, method, beta), group in (
        comparison.groupby(
            ["Split", "Method", "Beta"]
        )
    ):

        records.append({

            "Split": split,

            "Method": method,

            "Beta": beta,

            "CommonPairs": len(group),

            "BaselineMAE":
                group["BaselineError"].mean(),

            "DiscountedMAE":
                group["DiscountedError"].mean(),

            "BaselineRMSE": np.sqrt(
                np.mean(
                    group["BaselineError"] ** 2
                )
            ),

            "DiscountedRMSE": np.sqrt(
                np.mean(
                    group["DiscountedError"] ** 2
                )
            ),

            "MeanErrorImprovement":
                group["ErrorImprovement"].mean()
        })

    return pd.DataFrame(records)


# ==========================================
# 8. NEIGHBOR OVERLAP ANALYSIS
# ==========================================

def analyze_overlap(
    original_neighbors,
    discounted_neighbors
):

    original = original_neighbors.copy()

    original["Beta"] = 0

    combined = pd.concat(
        [original, discounted_neighbors],
        ignore_index=True
    )

    summary = combined.groupby(
        ["Method", "Beta"]
    )["CommonRatings"].agg(
        ["mean", "median", "min", "max"]
    ).reset_index()

    summary = summary.rename(columns={

        "mean": "MeanCommonRatings",

        "median": "MedianCommonRatings",

        "min": "MinimumCommonRatings",

        "max": "MaximumCommonRatings"
    })

    return summary


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("CASE STUDY 2 - RATING PREDICTION")
    print("=" * 60)

    (
        train,
        validation,
        test,
        original_neighbors,
        discounted_neighbors
    ) = load_data()

    print("Training ratings:", len(train))

    print("Target validation ratings:", len(validation))

    print("Target test ratings:", len(test))

    profiles, user_means = build_user_profiles(
        train
    )

    predictions, metrics = run_experiments(
        validation,
        test,
        original_neighbors,
        discounted_neighbors,
        profiles,
        user_means
    )

    verify_baseline(metrics)

    comparison = compare_predictions(
        predictions
    )

    common_metrics = evaluate_common_pairs(
        comparison
    )

    overlap_summary = analyze_overlap(
        original_neighbors,
        discounted_neighbors
    )

    # ======================================
    # 10. SAVE RESULTS
    # ======================================

    predictions.to_csv(
        RESULTS_DIR / "discount_predictions.csv",
        index=False
    )

    metrics.to_csv(
        RESULTS_DIR / "discount_metrics.csv",
        index=False
    )

    comparison.to_csv(
        RESULTS_DIR / "prediction_comparison.csv",
        index=False
    )

    common_metrics.to_csv(
        RESULTS_DIR / "matched_pair_metrics.csv",
        index=False
    )

    overlap_summary.to_csv(
        RESULTS_DIR / "neighbor_overlap_summary.csv",
        index=False
    )

    # ======================================
    # 11. PRINT RESULTS
    # ======================================

    columns = [
        "Method",
        "Beta",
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

    print("\n--- MATCHED TEST PAIR RESULTS ---")

    print(
        common_metrics[
            common_metrics["Split"] == "Test"
        ].round(4).to_string(index=False)
    )

    print("\n--- GLOBAL TOP-10 NEIGHBOR OVERLAP SUMMARY ---")

    print(
        overlap_summary.round(4).to_string(
            index=False
        )
    )

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)
    print("CASE STUDY 2 - RATING PREDICTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
