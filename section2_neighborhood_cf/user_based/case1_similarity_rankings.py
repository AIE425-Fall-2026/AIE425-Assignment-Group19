# Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd

from similarity import (
    raw_cosine,
    mean_centered_cosine,
    pearson_correlation
)

# =====================================
# 1. PROJECT PATHS AND SETTINGS
# =====================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"

RESULTS_DIR = (
    ROOT / "results" / "section2" / "case1"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 425
TOP_K = 10
MIN_COMMON = 2

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson"
]

# =====================================
# 2. LOAD PROCESSED DATA
# =====================================

def load_data():

    train = pd.read_csv(DATA_DIR / "train.csv")

    target_users = pd.read_csv(
        DATA_DIR / "target_users.csv"
    )

    print("Training ratings:", len(train))
    print("Target users:", len(target_users))

    return train, target_users


# =====================================
# 3. BUILD USER RATING PROFILES
# =====================================

def build_user_profiles(train):

    profiles = {}

    for user_id, group in train.groupby("UserID"):

        profiles[user_id] = dict(
            zip(group["MovieID"], group["Rating"])
        )

    user_means = train.groupby(
        "UserID"
    )["Rating"].mean().to_dict()

    return profiles, user_means


# =====================================
# 4. CALCULATE USER SIMILARITIES
# =====================================

def calculate_similarities(
    target_users, profiles, user_means
):

    records = []

    for index, target_id in enumerate(
        target_users["UserID"], start=1
    ):

        print(
            f"Processing target user "
            f"{index}/{len(target_users)}: {target_id}"
        )

        target_ratings = profiles[target_id]

        for neighbor_id, neighbor_ratings in profiles.items():

            # Do not compare a user with themselves
            if target_id == neighbor_id:
                continue

            # Find commonly rated movies
            common_movies = sorted(
                target_ratings.keys()
                & neighbor_ratings.keys()
            )

            overlap = len(common_movies)

            if overlap < MIN_COMMON:
                continue

            a = np.array([
                target_ratings[m]
                for m in common_movies
            ], dtype=float)

            b = np.array([
                neighbor_ratings[m]
                for m in common_movies
            ], dtype=float)

            raw = raw_cosine(a, b)

            centered = mean_centered_cosine(
                a,
                b,
                user_means[target_id],
                user_means[neighbor_id]
            )

            pearson = pearson_correlation(a, b)

            records.append({
                "TargetUserID": target_id,
                "NeighborUserID": neighbor_id,
                "CommonRatings": overlap,
                "RawCosine": raw,
                "MeanCenteredCosine": centered,
                "Pearson": pearson
            })

    return pd.DataFrame(records)


# =====================================
# 5. SELECT TOP 10 NEIGHBORS
# =====================================


def select_top_neighbors(similarities):

    results = []

    for method in METHODS:

        valid = similarities.dropna(
            subset=[method]
        ).copy()

        valid = valid[valid[method] > 0].copy()

        ranked = valid.sort_values(
            [
                "TargetUserID",
                method,
                "NeighborUserID"
            ],
            ascending=[True, False, True]
        )

        top_neighbors = ranked.groupby(
            "TargetUserID"
        ).head(TOP_K).copy()

        top_neighbors["Rank"] = (
            top_neighbors.groupby(
                "TargetUserID"
            ).cumcount() + 1
        )

        top_neighbors["Method"] = method

        top_neighbors["Similarity"] = (
            top_neighbors[method]
        )

        results.append(top_neighbors)

    return pd.concat(
        results, ignore_index=True
    )


# =====================================
# 6. COMPARE NEIGHBOR RANKINGS
# =====================================

def compare_rankings(top_neighbors):

    comparisons = []

    method_pairs = [
        ("RawCosine", "MeanCenteredCosine"),
        ("RawCosine", "Pearson"),
        ("MeanCenteredCosine", "Pearson")
    ]

    for user_id, group in top_neighbors.groupby(
        "TargetUserID"
    ):

        for method_a, method_b in method_pairs:

            neighbors_a = group[
                group["Method"] == method_a
            ].sort_values("Rank")[
                "NeighborUserID"
            ].tolist()

            neighbors_b = group[
                group["Method"] == method_b
            ].sort_values("Rank")[
                "NeighborUserID"
            ].tolist()

            common = len(
                set(neighbors_a)
                & set(neighbors_b)
            )

            full_lists = (
                len(neighbors_a) == TOP_K
                and len(neighbors_b) == TOP_K
            )

            replacement = (
                (TOP_K - common) / TOP_K * 100
                if full_lists else np.nan
            )

            comparisons.append({
                "TargetUserID": user_id,
                "MethodA": method_a,
                "MethodB": method_b,
                "NeighborsA": len(neighbors_a),
                "NeighborsB": len(neighbors_b),
                "CommonNeighbors": common,
                "ReplacementPercent": replacement,
                "RankingChanged":
                    neighbors_a != neighbors_b
            })

    return pd.DataFrame(comparisons)


# =====================================
# 7. MAIN FUNCTION
# =====================================

def main():

    print("=" * 60)
    print("CASE STUDY 1 - SIMILARITY RANKINGS")
    print("=" * 60)

    train, target_users = load_data()

    profiles, user_means = build_user_profiles(
        train
    )

    similarities = calculate_similarities(
        target_users,
        profiles,
        user_means
    )

    top_neighbors = select_top_neighbors(
        similarities
    )

    comparisons = compare_rankings(
        top_neighbors
    )

    similarities.to_csv(
        RESULTS_DIR / "all_similarities.csv",
        index=False
    )

    top_neighbors.to_csv(
        RESULTS_DIR / "top10_neighbors.csv",
        index=False
    )

    comparisons.to_csv(
        RESULTS_DIR / "ranking_comparison.csv",
        index=False
    )

    changed = comparisons[
        comparisons["RankingChanged"]
    ]

    changed.to_csv(
        RESULTS_DIR / "ranking_changes.csv",
        index=False
    )

    print("\n--- Summary ---")

    print("Target users:", len(target_users))

    print(
        "Eligible user pairs:",
        len(similarities)
    )

    print(
        "Top neighbor records:",
        len(top_neighbors)
    )

    print(
        "Ranking comparisons:",
        len(comparisons)
    )

    print(
        "Changed rankings:",
        len(changed)
    )

    print("\nAverage neighbor replacement (%)")

    print(
        comparisons.groupby(
            ["MethodA", "MethodB"]
        )["ReplacementPercent"].mean()
    )

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)
    print("SIMILARITY RANKINGS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
