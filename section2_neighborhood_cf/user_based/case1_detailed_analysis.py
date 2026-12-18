# Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR = ROOT / "results" / "section2" / "case1"

train = pd.read_csv(DATA_DIR / "train.csv")

similarities = pd.read_csv(
    RESULTS_DIR / "all_similarities.csv"
)

neighbors = pd.read_csv(
    RESULTS_DIR / "top10_neighbors.csv"
)

changes = pd.read_csv(
    RESULTS_DIR / "ranking_changes.csv"
)

# =====================================
# 1. SELECT FIVE DIFFERENT TARGET USERS
# =====================================

examples = changes.sort_values(
    ["ReplacementPercent", "TargetUserID"],
    ascending=[False, True]
).drop_duplicates(
    subset=["TargetUserID"]
).head(5)

examples.to_csv(
    RESULTS_DIR / "five_ranking_examples.csv",
    index=False
)

print("=" * 60)
print("FIVE RANKING CHANGE EXAMPLES")
print("=" * 60)

print(examples.to_string(index=False))


# =====================================
# 2. BUILD USER RATING PROFILES
# =====================================

profiles = {}

for user_id, group in train.groupby("UserID"):

    profiles[user_id] = dict(
        zip(group["MovieID"], group["Rating"])
    )

means = train.groupby(
    "UserID"
)["Rating"].mean().to_dict()


# =====================================
# 3. DETAILED NUMERICAL ANALYSIS
# =====================================

details = []
summaries = []

for example in examples.head(2).itertuples():

    user_id = example.TargetUserID

    method_a = example.MethodA
    method_b = example.MethodB

    group_a = neighbors[
        (neighbors["TargetUserID"] == user_id)
        & (neighbors["Method"] == method_a)
    ].sort_values("Rank")

    group_b = neighbors[
        (neighbors["TargetUserID"] == user_id)
        & (neighbors["Method"] == method_b)
    ].sort_values("Rank")

    # Select the highest-ranked neighbor
    # from each method.

    selected = {
        group_a.iloc[0]["NeighborUserID"],
        group_b.iloc[0]["NeighborUserID"]
    }

    print("\n" + "=" * 60)
    print("Target user:", user_id)
    print("Comparing:", method_a, "vs", method_b)

    for neighbor_id in sorted(selected):

        common_movies = sorted(
            profiles[user_id].keys()
            & profiles[neighbor_id].keys()
        )

        a = np.array([
            profiles[user_id][m]
            for m in common_movies
        ], dtype=float)

        b = np.array([
            profiles[neighbor_id][m]
            for m in common_movies
        ], dtype=float)

        mean_a = means[user_id]
        mean_b = means[neighbor_id]

        centered_a = a - mean_a
        centered_b = b - mean_b

        pearson_a = a - np.mean(a)
        pearson_b = b - np.mean(b)

        scores = similarities[
            (similarities["TargetUserID"] == user_id)
            & (similarities["NeighborUserID"] == neighbor_id)
        ].iloc[0]

        ranks = {}

        for method in [
            "RawCosine",
            "MeanCenteredCosine",
            "Pearson"
        ]:

            match = neighbors[
                (neighbors["TargetUserID"] == user_id)
                & (neighbors["NeighborUserID"] == neighbor_id)
                & (neighbors["Method"] == method)
            ]

            ranks[method] = (
                match.iloc[0]["Rank"]
                if not match.empty else "Outside Top 10"
            )

        summary = {
            "TargetUserID": user_id,
            "NeighborUserID": neighbor_id,
            "CommonRatings": len(common_movies),

            "TargetTrainingMean": mean_a,
            "NeighborTrainingMean": mean_b,

            "TargetCommonMean": np.mean(a),
            "NeighborCommonMean": np.mean(b),

            "RawNumerator": np.sum(a * b),

            "RawDenominator":
                np.sqrt(np.sum(a ** 2))
                * np.sqrt(np.sum(b ** 2)),

            "CenteredNumerator":
                np.sum(centered_a * centered_b),

            "CenteredDenominator":
                np.sqrt(np.sum(centered_a ** 2))
                * np.sqrt(np.sum(centered_b ** 2)),

            "PearsonNumerator":
                np.sum(pearson_a * pearson_b),

            "PearsonDenominator":
                np.sqrt(np.sum(pearson_a ** 2))
                * np.sqrt(np.sum(pearson_b ** 2)),

            "RawCosine": scores["RawCosine"],

            "MeanCenteredCosine":
                scores["MeanCenteredCosine"],

            "Pearson": scores["Pearson"],

            "RawCosineRank": ranks["RawCosine"],

            "CenteredCosineRank":
                ranks["MeanCenteredCosine"],

            "PearsonRank": ranks["Pearson"]
        }

        summaries.append(summary)

        for index, movie_id in enumerate(
            common_movies
        ):

            details.append({

                "TargetUserID": user_id,

                "NeighborUserID": neighbor_id,

                "MovieID": movie_id,

                "TargetRating": a[index],

                "NeighborRating": b[index],

                "TargetCenteredRating":
                    centered_a[index],

                "NeighborCenteredRating":
                    centered_b[index],

                "TargetPearsonCentered":
                    pearson_a[index],

                "NeighborPearsonCentered":
                    pearson_b[index]

            })

        print("\nNeighbor:", neighbor_id)
        print("Common ratings:", len(common_movies))
        print("Target training mean:", round(mean_a, 4))
        print("Neighbor training mean:", round(mean_b, 4))

        print(
            "Raw cosine:",
            round(scores["RawCosine"], 4)
        )

        print(
            "Mean-centered cosine:",
            round(scores["MeanCenteredCosine"], 4)
        )

        print(
            "Pearson:",
            round(scores["Pearson"], 4)
        )

        print("Ranks:", ranks)


# =====================================
# 4. SAVE RESULTS
# =====================================

pd.DataFrame(details).to_csv(
    RESULTS_DIR / "detailed_common_ratings.csv",
    index=False
)

pd.DataFrame(summaries).to_csv(
    RESULTS_DIR / "detailed_similarity_calculations.csv",
    index=False
)

print("\nResults saved to:", RESULTS_DIR)

print("=" * 60)
print("DETAILED ANALYSIS COMPLETED")
print("=" * 60)
