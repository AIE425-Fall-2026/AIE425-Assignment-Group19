# Mariam Ahmed Mohamed 223102757
# Toaa Khaled Khalil Kilany 223106085
# Ali Emad Said 223102707

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from item_similarity import adjusted_cosine

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"

RESULTS_DIR = (
    ROOT / "results" / "section2" / "item_based" / "case1"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 10

MIN_COMMON = 2

ITEMS_PER_GROUP = 10


# ==========================================
# 2. LOAD TRAINING DATA
# ==========================================

def load_data():

    train = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    required = {
        "UserID", "MovieID", "Rating"
    }

    assert required.issubset(train.columns)

    assert not train.duplicated(
        ["UserID", "MovieID"]
    ).any()

    assert train["Rating"].between(1, 5).all()

    return train


# ==========================================
# 3. BUILD ITEM PROFILES AND USER MEANS
# ==========================================

def build_profiles(train):

    item_profiles = {

        movie_id: dict(
            zip(group["UserID"], group["Rating"])
        )

        for movie_id, group in train.groupby("MovieID")

    }

    user_means = (
        train.groupby("UserID")["Rating"]
        .mean()
        .to_dict()
    )

    return item_profiles, user_means


# ==========================================
# 4. CALCULATE ITEM STATISTICS
# ==========================================

def calculate_item_statistics(train):

    statistics = train.groupby(
        "MovieID",
        as_index=False
    ).agg(

        RatingCount=("Rating", "size"),

        MeanRating=("Rating", "mean"),

        RatingStd=(
            "Rating",
            lambda x: np.std(x, ddof=0)
        )

    )

    return statistics


# ==========================================
# 5. CALCULATE ITEM-ITEM SIMILARITIES
# ==========================================

def calculate_item_similarities(
    target_movie,
    item_profiles,
    user_means
):

    target_ratings = item_profiles[target_movie]

    records = []

    for neighbor_movie, neighbor_ratings in (
        item_profiles.items()
    ):

        if target_movie == neighbor_movie:
            continue

        common_users = sorted(

            target_ratings.keys()

            & neighbor_ratings.keys()

        )

        overlap = len(common_users)

        if overlap < MIN_COMMON:
            continue

        ratings_i = [

            target_ratings[u]

            for u in common_users

        ]

        ratings_j = [

            neighbor_ratings[u]

            for u in common_users

        ]

        means = [

            user_means[u]

            for u in common_users

        ]

        similarity = adjusted_cosine(

            ratings_i,

            ratings_j,

            means

        )

        records.append({

            "TargetMovieID": target_movie,

            "NeighborMovieID": neighbor_movie,

            "CommonRaters": overlap,

            "AdjustedCosine": similarity

        })

    return pd.DataFrame(

        records,

        columns=[

            "TargetMovieID",

            "NeighborMovieID",

            "CommonRaters",

            "AdjustedCosine"

        ]

    )


# ==========================================
# 6. SELECT 20 TARGET MOVIES
# ==========================================

def select_target_items(
    statistics,
    item_profiles,
    user_means
):

    eligible = statistics[

        statistics["RatingCount"] >= MIN_COMMON

    ].copy()

    selected = []

    similarity_tables = []

    selected_ids = set()

    for category, ascending in [

        ("Popular", False),

        ("Infrequent", True)

    ]:

        ordered = eligible.sort_values(

            ["RatingCount", "MovieID"],

            ascending=[ascending, True]

        )

        count = 0

        for row in ordered.itertuples():

            movie_id = row.MovieID

            if movie_id in selected_ids:
                continue

            similarities = calculate_item_similarities(

                movie_id,

                item_profiles,

                user_means

            )

            valid_count = int(

                np.isfinite(
                    similarities["AdjustedCosine"]
                ).sum()

            )

            if valid_count == 0:
                continue

            positive_count = int(

                (
                    similarities["AdjustedCosine"] > 0
                ).sum()

            )

            selected.append({

                "MovieID": movie_id,

                "PopularityGroup": category,

                "RatingCount": row.RatingCount,

                "MeanRating": row.MeanRating,

                "RatingStd": row.RatingStd,

                "DefinedSimilarities": valid_count,

                "PositiveSimilarities": positive_count

            })

            similarities["PopularityGroup"] = category

            similarity_tables.append(similarities)

            selected_ids.add(movie_id)

            count += 1

            print(

                category,

                "| Movie:", movie_id,

                "| Ratings:", row.RatingCount,

                "| Defined neighbors:", valid_count,

                "| Positive neighbors:", positive_count

            )

            if count == ITEMS_PER_GROUP:
                break

        if count != ITEMS_PER_GROUP:

            raise ValueError(

                f"Could not select 10 {category} items."

            )

    targets = pd.DataFrame(selected)

    all_similarities = pd.concat(

        similarity_tables,

        ignore_index=True

    )

    return targets, all_similarities


# ==========================================
# 7. SELECT TOP-10 SIMILAR ITEMS
# ==========================================

def select_top_neighbors(similarities):

    valid = similarities[

        np.isfinite(similarities["AdjustedCosine"])

        & (similarities["AdjustedCosine"] > 0)

    ].copy()

    ranked = valid.sort_values(

        [

            "TargetMovieID",

            "AdjustedCosine",

            "NeighborMovieID"

        ],

        ascending=[True, False, True]

    )

    top_neighbors = ranked.groupby(

        "TargetMovieID"

    ).head(TOP_K).copy()

    top_neighbors["Rank"] = (

        top_neighbors.groupby("TargetMovieID")

        .cumcount() + 1

    )

    return top_neighbors


# ==========================================
# 8. ANALYZE NEIGHBOR EVIDENCE
# ==========================================

def summarize_neighbors(
    targets,
    similarities,
    top_neighbors
):

    records = []

    for row in targets.itertuples():

        movie_id = row.MovieID

        candidates = similarities[

            similarities["TargetMovieID"] == movie_id

        ]

        neighbors = top_neighbors[

            top_neighbors["TargetMovieID"] == movie_id

        ]

        records.append({

            "MovieID": movie_id,

            "PopularityGroup": row.PopularityGroup,

            "RatingCount": row.RatingCount,

            "CandidatePairs": len(candidates),

            "DefinedSimilarities": int(

                np.isfinite(
                    candidates["AdjustedCosine"]
                ).sum()

            ),

            "UndefinedSimilarities": int(

                candidates["AdjustedCosine"].isna().sum()

            ),

            "PositiveSimilarities": int(

                (candidates["AdjustedCosine"] > 0).sum()

            ),

            "NegativeSimilarities": int(

                (candidates["AdjustedCosine"] < 0).sum()

            ),

            "SelectedNeighbors": len(neighbors),

            "MeanCommonRaters":

                neighbors["CommonRaters"].mean(),

            "MeanTopSimilarity":

                neighbors["AdjustedCosine"].mean(),

            "MaximumSimilarity":

                neighbors["AdjustedCosine"].max()

        })

    return pd.DataFrame(records)


# ==========================================
# 9. VERIFY RESULTS
# ==========================================

def verify_results(
    train,
    statistics,
    targets,
    similarities,
    neighbors
):

    assert len(targets) == 20

    assert targets["MovieID"].nunique() == 20

    assert (

        targets["PopularityGroup"].value_counts() == 10

    ).all()

    assert statistics["RatingCount"].sum() == len(train)

    assert (

        similarities["TargetMovieID"]

        != similarities["NeighborMovieID"]

    ).all()

    assert (

        similarities["CommonRaters"] >= MIN_COMMON

    ).all()

    assert not similarities.duplicated(

        ["TargetMovieID", "NeighborMovieID"]

    ).any()

    defined = similarities["AdjustedCosine"].dropna()

    assert defined.between(-1, 1).all()

    assert np.isfinite(neighbors["AdjustedCosine"]).all()

    assert (neighbors["AdjustedCosine"] > 0).all()

    counts = neighbors.groupby("TargetMovieID").size()

    assert (counts <= TOP_K).all()

    expected = targets.set_index(

        "MovieID"

    )["PositiveSimilarities"].clip(upper=TOP_K)

    actual = counts.reindex(

        expected.index,

        fill_value=0

    )

    assert np.array_equal(

        expected.to_numpy(),

        actual.to_numpy()

    )

    for _, group in neighbors.groupby("TargetMovieID"):

        assert group["AdjustedCosine"].is_monotonic_decreasing

    print("\nItem similarity verification passed.")


# ==========================================
# 10. MAIN EXPERIMENT
# ==========================================

def main():

    print("=" * 60)

    print("ITEM-BASED CF - CASE STUDY 1")

    print("ADJUSTED COSINE AND ITEM RELATIONSHIPS")

    print("=" * 60)

    train = load_data()

    print("Training ratings:", len(train))

    print("Training users:", train["UserID"].nunique())

    print("Training movies:", train["MovieID"].nunique())

    statistics = calculate_item_statistics(train)

    item_profiles, user_means = build_profiles(train)

    print("\n--- SELECTING TARGET MOVIES ---")

    start = perf_counter()

    targets, similarities = select_target_items(

        statistics,

        item_profiles,

        user_means

    )

    neighbors = select_top_neighbors(similarities)

    ranking_time = perf_counter() - start

    summary = summarize_neighbors(

        targets,

        similarities,

        neighbors

    )

    verify_results(

        train,

        statistics,

        targets,

        similarities,

        neighbors

    )

    group_summary = summary.groupby(

        "PopularityGroup",

        as_index=False

    ).agg(

        TargetItems=("MovieID", "size"),

        MeanRatingCount=("RatingCount", "mean"),

        MeanCandidatePairs=("CandidatePairs", "mean"),

        MeanSelectedNeighbors=("SelectedNeighbors", "mean"),

        MeanCommonRaters=("MeanCommonRaters", "mean"),

        MeanTopSimilarity=("MeanTopSimilarity", "mean")

    )

    runtime = pd.DataFrame([{

        "TargetItems": len(targets),

        "CandidatePairs": len(similarities),

        "SelectionAndRankingSeconds": ranking_time

    }])

    outputs = {

        "training_item_statistics.csv": statistics,

        "target_items.csv": targets,

        "all_item_similarities.csv": similarities,

        "top10_item_neighbors.csv": neighbors,

        "item_neighbor_summary.csv": summary,

        "popularity_group_summary.csv": group_summary,

        "item_ranking_runtime.csv": runtime

    }

    for filename, data in outputs.items():

        data.to_csv(

            RESULTS_DIR / filename,

            index=False

        )

    print("\n--- SELECTED TARGET ITEMS ---")

    print(targets.round(4).to_string(index=False))

    print("\n--- ITEM NEIGHBOR SUMMARY ---")

    print(summary.round(4).to_string(index=False))

    print("\n--- POPULARITY GROUP SUMMARY ---")

    print(group_summary.round(4).to_string(index=False))

    print("\nTotal target movies:", len(targets))

    print("Total candidate pairs:", len(similarities))

    print("Total top-10 records:", len(neighbors))

    print("Ranking time:", round(ranking_time, 4))

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)

    print("ITEM SIMILARITY RANKINGS COMPLETED")

    print("=" * 60)


if __name__ == "__main__":
    main()
