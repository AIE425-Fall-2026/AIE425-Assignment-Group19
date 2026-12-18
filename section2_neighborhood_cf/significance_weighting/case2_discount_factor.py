#Toaa Kilany 223106085
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

CASE1_DIR = ROOT / "results" / "section2" / "case1"

RESULTS_DIR = ROOT / "results" / "section2" / "case2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

USER_BASED_DIR = (
    ROOT / "section2_neighborhood_cf" / "user_based"
)

sys.path.insert(0, str(USER_BASED_DIR))

from case1_similarity_rankings import select_top_neighbors

SEED = 425
TOP_K = 10

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson"
]

THRESHOLDS = [5, 10, 20, 40]


# ==========================================
# 2. LOAD CASE STUDY 1 RESULTS
# ==========================================

def load_data():

    similarities = pd.read_csv(
        CASE1_DIR / "all_similarities.csv",
        # Similarity ties determine the top-k list.  Round-trip parsing keeps
        # the saved IEEE-754 values unchanged when this stage is rerun.
        float_precision="round_trip",
    )

    original_neighbors = pd.read_csv(
        CASE1_DIR / "top10_neighbors.csv"
    )

    return similarities, original_neighbors


# ==========================================
# 3. APPLY DISCOUNT FACTOR
# ==========================================

def apply_discount(similarities, beta):

    discounted = similarities.copy()

    discounted["Beta"] = beta

    discounted["DiscountFactor"] = np.minimum(
        discounted["CommonRatings"] / beta,
        1.0
    )

    for method in METHODS:

        discounted["Original_" + method] = (
            discounted[method]
        )

        discounted[method] = (
            discounted[method]
            * discounted["DiscountFactor"]
        )

    return discounted


# ==========================================
# 4. SELECT DISCOUNTED NEIGHBORS
# ==========================================

def select_discounted_neighbors(discounted, beta):

    # Reuse the same ranking function as Case 1
    # to preserve mathematical consistency.

    neighbors = select_top_neighbors(discounted)

    neighbors["Beta"] = beta

    return neighbors


# ==========================================
# 5. CALCULATE NEIGHBOR REPLACEMENT
# ==========================================

def calculate_replacement(
    original_neighbors,
    discounted_neighbors,
    beta
):

    records = []

    for (user_id, method), group in (
        original_neighbors.groupby(
            ["TargetUserID", "Method"]
        )
    ):

        before = set(
            group["NeighborUserID"]
        )

        after = set(
            discounted_neighbors.loc[
                (
                    discounted_neighbors["TargetUserID"]
                    == user_id
                )
                & (
                    discounted_neighbors["Method"]
                    == method
                ),
                "NeighborUserID"
            ]
        )

        common = len(before & after)

        replaced = len(before - after)

        replacement_percent = (
            replaced / len(before) * 100
            if len(before) > 0 else np.nan
        )

        records.append({

            "TargetUserID": user_id,

            "Method": method,

            "Beta": beta,

            "OriginalNeighbors": len(before),

            "DiscountedNeighbors": len(after),

            "CommonNeighbors": common,

            "ReplacedNeighbors": replaced,

            "ReplacementPercent":
                replacement_percent

        })

    return pd.DataFrame(records)


# ==========================================
# 6. VERIFY BASELINE CONSISTENCY
# ==========================================

def verify_baseline(
    similarities,
    original_neighbors
):

    recalculated = select_top_neighbors(
        similarities
    )

    columns = [
        "TargetUserID",
        "Method",
        "Rank",
        "NeighborUserID"
    ]

    expected = (
        original_neighbors[columns]
        .sort_values(columns)
        .reset_index(drop=True)
    )

    actual = (
        recalculated[columns]
        .sort_values(columns)
        .reset_index(drop=True)
    )

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False
    )

    print("Case 1 baseline verification passed.")


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)
    print("CASE STUDY 2 - DISCOUNT FACTOR")
    print("=" * 60)

    similarities, original_neighbors = load_data()

    print(
        "Target users:",
        similarities["TargetUserID"].nunique()
    )

    print(
        "Eligible user pairs:",
        len(similarities)
    )

    print(
        "Original neighbor records:",
        len(original_neighbors)
    )

    verify_baseline(
        similarities,
        original_neighbors
    )

    all_neighbors = []
    all_replacements = []
    all_discounted = []

    for beta in THRESHOLDS:

        print("\n" + "=" * 60)
        print("Testing Beta:", beta)
        print("=" * 60)

        discounted = apply_discount(
            similarities,
            beta
        )

        neighbors = select_discounted_neighbors(
            discounted,
            beta
        )

        replacement = calculate_replacement(
            original_neighbors,
            neighbors,
            beta
        )

        all_discounted.append(discounted)
        all_neighbors.append(neighbors)
        all_replacements.append(replacement)

        print(
            "Discounted user pairs:",
            len(discounted)
        )

        print(
            "Top neighbor records:",
            len(neighbors)
        )

        print("\nAverage neighbor replacement (%)")

        print(
            replacement.groupby(
                "Method"
            )["ReplacementPercent"]
            .mean()
            .round(4)
        )

    # ======================================
    # 8. COMBINE AND SAVE RESULTS
    # ======================================

    discounted_results = pd.concat(
        all_discounted,
        ignore_index=True
    )

    neighbor_results = pd.concat(
        all_neighbors,
        ignore_index=True
    )

    replacement_results = pd.concat(
        all_replacements,
        ignore_index=True
    )

    summary = (
        replacement_results.groupby(
            ["Method", "Beta"],
            as_index=False
        )["ReplacementPercent"].mean()
    )

    discounted_results.to_csv(
        RESULTS_DIR / "discounted_similarities.csv",
        index=False
    )

    neighbor_results.to_csv(
        RESULTS_DIR / "discounted_neighbors.csv",
        index=False
    )

    replacement_results.to_csv(
        RESULTS_DIR / "neighbor_replacement.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "replacement_summary.csv",
        index=False
    )

    print("\n--- FINAL REPLACEMENT SUMMARY ---")

    print(
        summary.round(4).to_string(index=False)
    )

    print(
        "\nResults saved to:",
        RESULTS_DIR
    )

    print("=" * 60)
    print("DISCOUNT FACTOR - STAGE 1 COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
