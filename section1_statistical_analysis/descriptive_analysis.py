# Ali Emad
# 223102707
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 1. PATHS AND SETTINGS
# =========================================================

SEED = 425

ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = ROOT / "dataset" / "processed"

RESULTS_DIR = (
    ROOT / "results" / "section1" / "descriptive_analysis"
)

PLOTS_DIR = RESULTS_DIR / "plots"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

DATA_FILE = DATASET_DIR / "cleaned_ratings.csv"

# Minimum ratings required before comparing user histories
MIN_USER_RATINGS = 20

# Similar-mean users: maximum difference between their means
MEAN_TOLERANCE = 0.10

# Editable behavior-category thresholds
STRICT_MAX = 3.0
GENEROUS_MIN = 4.0


# =========================================================
# 2. LOAD DATA
# =========================================================

print("\n========== MEMBER 1: SECTION 1 PART 1 ==========")

ratings = pd.read_csv(DATA_FILE)

required_columns = {"UserID", "MovieID", "Rating"}

if not required_columns.issubset(ratings.columns):
    raise ValueError(
        f"Dataset must contain these columns: {required_columns}"
    )

ratings = ratings[["UserID", "MovieID", "Rating"]].copy()

ratings["Rating"] = pd.to_numeric(
    ratings["Rating"], errors="raise"
)

print("Dataset loaded successfully.")
print("Ratings shape:", ratings.shape)


# =========================================================
# 3. GENERAL DATASET STATISTICS
# =========================================================

number_of_ratings = len(ratings)
number_of_users = ratings["UserID"].nunique()
number_of_movies = ratings["MovieID"].nunique()

possible_ratings = number_of_users * number_of_movies

density = number_of_ratings / possible_ratings
sparsity = 1 - density

overall_mean = ratings["Rating"].mean()
overall_median = ratings["Rating"].median()
overall_std = ratings["Rating"].std()
overall_min = ratings["Rating"].min()
overall_max = ratings["Rating"].max()
overall_skewness = ratings["Rating"].skew()

summary = {
    "Number of Ratings": int(number_of_ratings),
    "Number of Users": int(number_of_users),
    "Number of Movies": int(number_of_movies),
    "Possible User-Movie Pairs": int(possible_ratings),
    "Density": float(density),
    "Sparsity": float(sparsity),
    "Mean Rating": float(overall_mean),
    "Median Rating": float(overall_median),
    "Standard Deviation": float(overall_std),
    "Minimum Rating": float(overall_min),
    "Maximum Rating": float(overall_max),
    "Rating Skewness": float(overall_skewness),
}

print("\n--- General Statistics ---")

for key, value in summary.items():
    print(f"{key}: {value}")

with open(RESULTS_DIR / "general_statistics.json", "w") as file:
    json.dump(summary, file, indent=4)


# =========================================================
# 4. RATING DISTRIBUTION
# =========================================================

rating_distribution = (
    ratings["Rating"]
    .value_counts()
    .reindex([1, 2, 3, 4, 5], fill_value=0)
    .rename_axis("Rating")
    .reset_index(name="Count")
)

rating_distribution["Percentage"] = (
    rating_distribution["Count"] / number_of_ratings * 100
)

rating_distribution.to_csv(
    RESULTS_DIR / "rating_distribution.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(
    rating_distribution["Rating"].astype(str),
    rating_distribution["Count"]
)
plt.title("MovieLens Rating Distribution")
plt.xlabel("Rating")
plt.ylabel("Number of Ratings")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "rating_distribution.png", dpi=300)
plt.close()


# =========================================================
# 5. USER STATISTICS
# =========================================================

user_stats = (
    ratings.groupby("UserID")
    .agg(
        RatingCount=("Rating", "count"),
        MeanRating=("Rating", "mean"),
        StdRating=("Rating", "std"),
        MinRating=("Rating", "min"),
        MaxRating=("Rating", "max"),
        UniqueMovies=("MovieID", "nunique")
    )
    .reset_index()
)

user_stats.to_csv(
    RESULTS_DIR / "user_statistics.csv",
    index=False
)

# Distribution of number of ratings per user
plt.figure(figsize=(8, 5))
plt.hist(user_stats["RatingCount"], bins=30)
plt.title("Distribution of Ratings per User")
plt.xlabel("Number of Ratings")
plt.ylabel("Number of Users")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "ratings_per_user.png", dpi=300)
plt.close()

# Relationship between activity and average rating
plt.figure(figsize=(8, 5))
plt.scatter(
    user_stats["RatingCount"],
    user_stats["MeanRating"],
    alpha=0.4
)
plt.title("User Rating Count vs. Average Rating")
plt.xlabel("Number of Ratings per User")
plt.ylabel("Average Rating")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "user_count_vs_mean.png", dpi=300)
plt.close()


# =========================================================
# 6. ITEM / MOVIE STATISTICS
# =========================================================

item_stats = (
    ratings.groupby("MovieID")
    .agg(
        RatingCount=("Rating", "count"),
        MeanRating=("Rating", "mean"),
        StdRating=("Rating", "std"),
        UniqueUsers=("UserID", "nunique")
    )
    .reset_index()
)

item_stats.to_csv(
    RESULTS_DIR / "item_statistics.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.hist(item_stats["RatingCount"], bins=30)
plt.title("Distribution of Ratings per Movie")
plt.xlabel("Number of Ratings per Movie")
plt.ylabel("Number of Movies")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "ratings_per_movie.png", dpi=300)
plt.close()


# =========================================================
# 7. TOP 10% MOST-RATED MOVIES
# =========================================================

top_10_percent_count = max(
    1, math.ceil(0.10 * len(item_stats))
)

top_movies = item_stats.nlargest(
    top_10_percent_count, "RatingCount"
).copy()

top_movies_rating_share = (
    top_movies["RatingCount"].sum() / number_of_ratings
)

top_movies["RatingShare"] = (
    top_movies["RatingCount"] / number_of_ratings
)

top_movies.to_csv(
    RESULTS_DIR / "top_10_percent_movies.csv",
    index=False
)

top_10_summary = pd.DataFrame([{
    "Number of Movies in Top 10 Percent": top_10_percent_count,
    "Ratings Received by Top 10 Percent": int(
        top_movies["RatingCount"].sum()
    ),
    "Share of All Ratings": float(top_movies_rating_share)
}])

top_10_summary.to_csv(
    RESULTS_DIR / "top_10_percent_summary.csv",
    index=False
)

plt.figure(figsize=(8, 5))
top_movies_sorted = top_movies.sort_values(
    "RatingCount", ascending=False
).head(20)

plt.bar(
    top_movies_sorted["MovieID"].astype(str),
    top_movies_sorted["RatingCount"]
)
plt.title("Top 20 Most-Rated Movies")
plt.xlabel("Movie ID")
plt.ylabel("Number of Ratings")
plt.xticks(rotation=90)
plt.tight_layout()
plt.savefig(PLOTS_DIR / "top_20_movies.png", dpi=300)
plt.close()


# =========================================================
# 8. STRICT, MODERATE, AND GENEROUS USERS
# =========================================================

def classify_user(mean_rating):

    if mean_rating < STRICT_MAX:
        return "Strict"

    elif mean_rating <= GENEROUS_MIN:
        return "Moderate"

    return "Generous"


user_stats["BehaviorCategory"] = (
    user_stats["MeanRating"].apply(classify_user)
)

user_stats.to_csv(
    RESULTS_DIR / "user_statistics_with_categories.csv",
    index=False
)

category_stats = (
    user_stats.groupby("BehaviorCategory")
    .agg(
        NumberOfUsers=("UserID", "count"),
        AverageActivity=("RatingCount", "mean"),
        MedianActivity=("RatingCount", "median"),
        AverageRating=("MeanRating", "mean")
    )
    .reset_index()
)

category_stats["UserPercentage"] = (
    category_stats["NumberOfUsers"] / number_of_users * 100
)

category_stats.to_csv(
    RESULTS_DIR / "behavior_category_statistics.csv",
    index=False
)

plt.figure(figsize=(8, 5))
plt.bar(
    category_stats["BehaviorCategory"],
    category_stats["NumberOfUsers"]
)
plt.title("Number of Users by Rating Behavior")
plt.xlabel("User Behavior")
plt.ylabel("Number of Users")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "behavior_categories.png", dpi=300)
plt.close()

plt.figure(figsize=(8, 5))
plt.bar(
    category_stats["BehaviorCategory"],
    category_stats["AverageActivity"]
)
plt.title("Average User Activity by Behavior Category")
plt.xlabel("User Behavior")
plt.ylabel("Average Number of Ratings")
plt.tight_layout()
plt.savefig(PLOTS_DIR / "category_activity.png", dpi=300)
plt.close()


# =========================================================
# 9. THREE USERS WITH SIMILAR MEANS, DIFFERENT HISTORIES
# =========================================================

eligible_users = user_stats[
    user_stats["RatingCount"] >= MIN_USER_RATINGS
].copy()

eligible_users = eligible_users.sort_values(
    "MeanRating"
).reset_index(drop=True)

user_movie_sets = (
    ratings.groupby("UserID")["MovieID"]
    .apply(set)
    .to_dict()
)


def calculate_jaccard(user_a, user_b):

    movies_a = user_movie_sets[user_a]
    movies_b = user_movie_sets[user_b]

    union = movies_a | movies_b

    if len(union) == 0:
        return 0.0

    intersection = movies_a & movies_b

    return len(intersection) / len(union)


best_group = None
best_average_jaccard = float("inf")

for i in range(len(eligible_users) - 2):

    group = eligible_users.iloc[i:i + 3]

    mean_range = (
        group["MeanRating"].max()
        - group["MeanRating"].min()
    )

    if mean_range > MEAN_TOLERANCE:
        continue

    ids = group["UserID"].tolist()

    pair_jaccards = [
        calculate_jaccard(ids[0], ids[1]),
        calculate_jaccard(ids[0], ids[2]),
        calculate_jaccard(ids[1], ids[2])
    ]

    average_jaccard = np.mean(pair_jaccards)

    if average_jaccard < best_average_jaccard:

        best_average_jaccard = average_jaccard
        best_group = group.copy()


if best_group is not None:

    selected_ids = best_group["UserID"].tolist()

    selected_users = best_group[
        [
            "UserID",
            "RatingCount",
            "MeanRating",
            "StdRating"
        ]
    ].copy()

    selected_users.to_csv(
        RESULTS_DIR / "similar_mean_users.csv",
        index=False
    )

    pair_results = []

    for i in range(len(selected_ids)):
        for j in range(i + 1, len(selected_ids)):

            user_a = selected_ids[i]
            user_b = selected_ids[j]

            movies_a = user_movie_sets[user_a]
            movies_b = user_movie_sets[user_b]

            common_movies = len(movies_a & movies_b)
            union_movies = len(movies_a | movies_b)

            jaccard = (
                common_movies / union_movies
                if union_movies else 0
            )

            pair_results.append({
                "UserA": user_a,
                "UserB": user_b,
                "CommonMovies": common_movies,
                "UnionMovies": union_movies,
                "Jaccard": jaccard
            })

    pd.DataFrame(pair_results).to_csv(
        RESULTS_DIR / "similar_mean_users_overlap.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    plt.bar(
        selected_users["UserID"].astype(str),
        selected_users["MeanRating"]
    )
    plt.title("Three Users with Similar Average Ratings")
    plt.xlabel("User ID")
    plt.ylabel("Average Rating")
    plt.ylim(1, 5)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "similar_mean_users.png", dpi=300)
    plt.close()

else:
    print(
        "\nNo group of three eligible users was found "
        f"within mean tolerance {MEAN_TOLERANCE}."
    )


# =========================================================
# 10. FINAL SUMMARY
# =========================================================

print("\n========== ANALYSIS COMPLETED ==========")

print("Number of users:", number_of_users)
print("Number of movies:", number_of_movies)
print("Number of ratings:", number_of_ratings)

print(f"Density: {density:.4%}")
print(f"Sparsity: {sparsity:.4%}")

print(
    "Top 10% movies rating share:",
    f"{top_movies_rating_share:.2%}"
)

print("\nBehavior categories:")
print(category_stats.to_string(index=False))

print("\nResults saved in:")
print(RESULTS_DIR)
print("\nPlots saved in:")
print(PLOTS_DIR)