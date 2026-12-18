#Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

CASE1_DIR = ROOT / "results" / "section2" / "case1"

RESULTS_DIR = ROOT / "results" / "section2" / "case2"

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson"
]

BETAS = [5, 10, 20, 40]

# ==========================================
# 2. LOAD EXPERIMENTAL RESULTS
# ==========================================

metrics = pd.read_csv(
    RESULTS_DIR / "discount_metrics.csv"
)

comparison = pd.read_csv(
    RESULTS_DIR / "prediction_comparison.csv"
)

similarities = pd.read_csv(
    CASE1_DIR / "all_similarities.csv"
)

print("=" * 60)
print("CASE STUDY 2 - DETAILED ANALYSIS")
print("=" * 60)

# ==========================================
# 3. SELECT BEST BETA USING VALIDATION
# ==========================================

validation = metrics[
    (metrics["Split"] == "Validation")
    & (metrics["Beta"] > 0)
].dropna(subset=["MAE", "RMSE"]).copy()

# Primary criterion: minimum MAE.
# Secondary criterion: minimum RMSE.

best_beta = validation.sort_values(
    ["Method", "MAE", "RMSE", "Beta"],
    ascending=[True, True, True, True]
).groupby("Method").head(1).copy()

best_beta.to_csv(
    RESULTS_DIR / "best_beta_validation.csv",
    index=False
)

print("\n--- BEST BETA USING VALIDATION ---")

print(
    best_beta[[
        "Method",
        "Beta",
        "MAE",
        "RMSE",
        "CoveragePercent"
    ]].round(4).to_string(index=False)
)

# ==========================================
# 4. EVALUATE SELECTED CONFIGURATIONS
# ==========================================

selected = best_beta[[
    "Method", "Beta"
]]

test = metrics[
    metrics["Split"] == "Test"
].copy()

baseline = test[
    test["Beta"] == 0
][[
    "Method",
    "MAE",
    "RMSE",
    "CoveragePercent"
]].rename(columns={
    "MAE": "BaselineMAE",
    "RMSE": "BaselineRMSE",
    "CoveragePercent": "BaselineCoverage"
})

selected_test = test.merge(
    selected,
    on=["Method", "Beta"],
    how="inner"
)

selected_test = selected_test.merge(
    baseline,
    on="Method",
    how="inner"
)

selected_test["MAEImprovementPercent"] = (
    (
        selected_test["BaselineMAE"]
        - selected_test["MAE"]
    )
    / selected_test["BaselineMAE"]
    * 100
)

selected_test["RMSEImprovementPercent"] = (
    (
        selected_test["BaselineRMSE"]
        - selected_test["RMSE"]
    )
    / selected_test["BaselineRMSE"]
    * 100
)

selected_test.to_csv(
    RESULTS_DIR / "selected_beta_test_results.csv",
    index=False
)

print("\n--- SELECTED BETA TEST RESULTS ---")

print(
    selected_test[[
        "Method",
        "Beta",
        "BaselineMAE",
        "MAE",
        "MAEImprovementPercent",
        "BaselineRMSE",
        "RMSE",
        "RMSEImprovementPercent",
        "CoveragePercent"
    ]].round(4).to_string(index=False)
)

# ==========================================
# 5. FILTER VALIDATION-SELECTED BETAS
# ==========================================

test_comparison = comparison[
    comparison["Split"] == "Test"
].merge(
    selected,
    on=["Method", "Beta"],
    how="inner"
)

test_comparison["AbsoluteErrorChange"] = (
    test_comparison["BaselineError"]
    - test_comparison["DiscountedError"]
)

# ==========================================
# 6. IDENTIFY IMPROVED PREDICTIONS
# ==========================================

improved = test_comparison[
    test_comparison["AbsoluteErrorChange"] > 1e-10
].sort_values(
    "AbsoluteErrorChange",
    ascending=False
).drop_duplicates(
    subset=["UserID", "MovieID"]
).head(2).copy()

improved.to_csv(
    RESULTS_DIR / "improved_examples.csv",
    index=False
)

# ==========================================
# 7. IDENTIFY WORSENED PREDICTIONS
# ==========================================

worsened = test_comparison[
    test_comparison["AbsoluteErrorChange"] < -1e-10
].sort_values(
    "AbsoluteErrorChange",
    ascending=True
).drop_duplicates(
    subset=["UserID", "MovieID"]
).head(2).copy()

worsened.to_csv(
    RESULTS_DIR / "worsened_examples.csv",
    index=False
)

example_columns = [
    "UserID",
    "MovieID",
    "Method",
    "Beta",
    "ActualRating",
    "BaselinePrediction",
    "PredictedRating",
    "BaselineError",
    "DiscountedError",
    "AbsoluteErrorChange"
]

print("\n--- TWO IMPROVED PREDICTIONS ---")

print(
    improved[example_columns]
    .round(4)
    .to_string(index=False)
)

print("\n--- TWO WORSENED PREDICTIONS ---")

print(
    worsened[example_columns]
    .round(4)
    .to_string(index=False)
)

# ==========================================
# 8. PREDICTION CHANGE STATISTICS
# ==========================================

change_summary = []

for method, group in test_comparison.groupby("Method"):

    changes = group["AbsoluteErrorChange"]

    improved_count = int(
        (changes > 1e-10).sum()
    )

    worsened_count = int(
        (changes < -1e-10).sum()
    )

    unchanged_count = int(
        (changes.abs() <= 1e-10).sum()
    )

    total = len(group)

    change_summary.append({

        "Method": method,

        "Beta": group["Beta"].iloc[0],

        "TotalComparedPredictions": total,

        "ImprovedPredictions": improved_count,

        "WorsenedPredictions": worsened_count,

        "UnchangedPredictions": unchanged_count,

        "ImprovedPercent":
            improved_count / total * 100,

        "WorsenedPercent":
            worsened_count / total * 100

    })

change_summary = pd.DataFrame(change_summary)

change_summary.to_csv(
    RESULTS_DIR / "prediction_change_summary.csv",
    index=False
)

print("\n--- PREDICTION CHANGE SUMMARY ---")

print(
    change_summary.round(4).to_string(index=False)
)

# ==========================================
# 9. NEGATIVE SIMILARITY ANALYSIS
# ==========================================

negative_records = []
negative_examples = []

for method in METHODS:

    negative = similarities[
        similarities[method] < 0
    ].copy()

    for beta in BETAS:

        factor = np.minimum(
            negative["CommonRatings"] / beta,
            1.0
        )

        discounted = negative[method] * factor

        negative_records.append({

            "Method": method,

            "Beta": beta,

            "NegativePairs": len(negative),

            "MeanOriginalMagnitude":
                negative[method].abs().mean(),

            "MeanDiscountedMagnitude":
                discounted.abs().mean(),

            "ReducedMagnitudePairs":
                int((factor < 1).sum()),

            "SignChanges":
                int((discounted >= 0).sum())

        })

    # Extract a strongly negative similarity
    # with limited co-rating evidence.

    low_overlap = negative[
        negative["CommonRatings"] < 5
    ].sort_values(method)

    if not low_overlap.empty:

        row = low_overlap.iloc[0]

        for beta in BETAS:

            factor = min(
                row["CommonRatings"] / beta,
                1.0
            )

            negative_examples.append({

                "Method": method,

                "TargetUserID":
                    row["TargetUserID"],

                "NeighborUserID":
                    row["NeighborUserID"],

                "CommonRatings":
                    row["CommonRatings"],

                "Beta": beta,

                "OriginalSimilarity":
                    row[method],

                "DiscountFactor": factor,

                "DiscountedSimilarity":
                    row[method] * factor

            })

negative_summary = pd.DataFrame(
    negative_records
)

negative_examples = pd.DataFrame(
    negative_examples
)

negative_summary.to_csv(
    RESULTS_DIR / "negative_similarity_analysis.csv",
    index=False
)

negative_examples.to_csv(
    RESULTS_DIR / "negative_similarity_examples.csv",
    index=False
)

print("\n--- NEGATIVE SIMILARITY ANALYSIS ---")

print(
    negative_summary.round(4)
    .to_string(index=False)
)

print("\n--- NEGATIVE SIMILARITY EXAMPLES ---")

print(
    negative_examples.round(4)
    .to_string(index=False)
)

# ==========================================
# 10. FINAL MESSAGE
# ==========================================

print("\nResults saved to:", RESULTS_DIR)

print("=" * 60)
print("CASE STUDY 2 - DETAILED ANALYSIS COMPLETED")
print("=" * 60)
