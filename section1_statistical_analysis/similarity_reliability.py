# Name: Mariam Ahmed Mohamed
# ID: 223102757

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SEED = 425
ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR = ROOT / "results" / "section1_statistical_analysis" / "similarity_reliability"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load the training dataset
train = pd.read_csv(DATASET_DIR / "train.csv")

# Load the selected 30 target users
target_users = pd.read_csv(
    DATASET_DIR / "target_users.csv")
target_user_ids = target_users["UserID"].tolist()

# ==============================================
# Task 1: Calculate the number of co-rated items
# ==============================================

# Build user rating profile
user_profiles = {}

for user_id, group in train.groupby("UserID"):
    user_profiles[user_id] = dict(                # dict: converts this into a dictionary and store it by number of user
        zip(group["MovieID"], group["Rating"])    # zip: ties every movieID w/ its rating
    )

print("\nUser profiles created successfully.")

print("Number of user profiles:", len(user_profiles))
print("\nExample user profile:")
print(user_profiles[target_user_ids[0]])


# Calculate co-rated items
co_rated_results = []

for target_id in target_user_ids:
    target_movies = set(
        user_profiles[target_id].keys())   # keys gets movieID from dict

    for neighbor_id, neighbor_ratings in user_profiles.items():
        if target_id == neighbor_id:
            continue

        neighbor_movies = set(
            neighbor_ratings.keys())

        common_movies = target_movies.intersection(
            neighbor_movies)

        overlap = len(common_movies)

        co_rated_results.append({
            "TargetUser": target_id,
            "NeighborUser": neighbor_id,
            "TargetRatings": len(target_movies),
            "NeighborRatings": len(neighbor_movies),
            "CoRatedItems": overlap
        })

# convert results into a dataframe
co_rated_df = pd.DataFrame(co_rated_results)

print("\n--- Task 1: Co-Rating Results ---")

print(co_rated_df.head(10))

print("\nTotal user pair comparisons:",
      len(co_rated_df))

# co-rated statistics
print("\n---Co-Rated statistics ---")
print(co_rated_df["CoRatedItems"].describe())

zero_overlap = (
    co_rated_df["CoRatedItems"] == 0      
).sum()

positive_overlap = (
    co_rated_df["CoRatedItems"] > 0
).sum()

print("\nPairs with zero overlap:", zero_overlap)

print("Pairs with positive overlap:", positive_overlap)


# Save Task 1 results
co_rated_df.to_csv(
    RESULTS_DIR / "co_rated_statistics.csv",
    index=False)
print("\nTask 1 results saved successfully.")


# ==========================================
# TASK 2: SMALL OVERLAP AND HIGH RAW COSINE
# ==========================================

def raw_cosine_similarity(ratings_a, ratings_b):

    common_movies = sorted(
        ratings_a.keys() & ratings_b.keys()
    )

    if len(common_movies) == 0:
        return np.nan

    vector_a = np.array(
        [ratings_a[movie] for movie in common_movies],
        dtype=float
    )

    vector_b = np.array(
        [ratings_b[movie] for movie in common_movies],
        dtype=float
    )

    dot_product = np.sum(vector_a * vector_b)

    norm_a = np.sqrt(np.sum(vector_a ** 2))
    norm_b = np.sqrt(np.sum(vector_b ** 2))

    denominator = norm_a * norm_b

    if denominator == 0:
        return np.nan

    similarity = dot_product / denominator

    return float(np.clip(similarity, -1.0, 1.0))


# Test raw cosine implementation
test_a = {100: 5, 200: 4, 300: 3}
test_b = {100: 5, 200: 4, 400: 2}
test_c = {500: 4, 600: 2}
print("\n--- Testing Raw Cosine ---")

print("Identical common ratings:",
      raw_cosine_similarity(test_a, test_b))

print("No common ratings:",
      raw_cosine_similarity(test_a, test_c))

assert np.isclose(
    raw_cosine_similarity(test_a, test_b), 1.0
)

assert np.isnan(
    raw_cosine_similarity(test_a, test_c)
)

print("\nRaw Cosine function tests passed.")


# Calculate Raw Cosine for all user pairs
cosine_scores = []

for row in co_rated_df.itertuples(index=False):

    target_id = row.TargetUser
    neighbor_id = row.NeighborUser

    target_ratings = user_profiles[target_id]
    neighbor_ratings = user_profiles[neighbor_id]

    cosine = raw_cosine_similarity(
        target_ratings,
        neighbor_ratings
    )

    cosine_scores.append(cosine)

# Add Raw Cosine column to the existing table

co_rated_df["RawCosine"] = cosine_scores

print("\n--- Raw Cosine Results ---")
print(co_rated_df.head(10))

print("\n--- Raw Cosine Statistics ---")
print(co_rated_df["RawCosine"].describe())


# Define thresholds
LOW_OVERLAP_MIN = 2
LOW_OVERLAP_MAX = 5
HIGH_COSINE_MIN = 0.95

# Find pairs with small overlap and high cosine

low_overlap_candidates = co_rated_df[
    (co_rated_df["CoRatedItems"] >= LOW_OVERLAP_MIN)   #at least 2 common movies
    & (co_rated_df["CoRatedItems"] <= LOW_OVERLAP_MAX) #at most 5 common movies
    & (co_rated_df["RawCosine"] >= HIGH_COSINE_MIN)    #at least 0.95 cosine similarity
].copy()


# Sort the qualifying pairs

low_overlap_candidates = low_overlap_candidates.sort_values(
    by=[
        "CoRatedItems",
        "RawCosine",
        "TargetUser",
        "NeighborUser"
    ],
    ascending=[True, False, True, True]
)


# Remove reversed duplicate pairs

low_overlap_candidates["PairKey"] = [
    tuple(sorted((u, v)))
    for u, v in zip(
        low_overlap_candidates["TargetUser"],
        low_overlap_candidates["NeighborUser"]
    )
]

low_overlap_candidates = low_overlap_candidates.drop_duplicates(
    subset="PairKey"
)


# Select five distinct user pairs

low_overlap_pairs = low_overlap_candidates.head(5).copy()

low_overlap_pairs = low_overlap_pairs.drop(
    columns="PairKey"
)

if len(low_overlap_pairs) < 5:
    raise ValueError(
        "Fewer than five qualifying user pairs."
    )


# Display Task 2 results

print("\n--- TASK 2: Low Overlap and High Raw Cosine ---")

print(
    "Number of qualifying pairs:",
    len(low_overlap_candidates)
)

print("\nSelected five user pairs:")

print(low_overlap_pairs.to_string(index=False))


# Save Task 2 results

co_rated_df.to_csv(
    RESULTS_DIR / "raw_cosine_results.csv",
    index=False
)

low_overlap_pairs.to_csv(
    RESULTS_DIR / "low_overlap_pairs.csv",
    index=False
)

print("\nTask 2 results saved successfully.")
print("TASK 2 COMPLETED SUCCESSFULLY")


# ==========================================
# TASK 3: LARGE OVERLAP USER PAIRS
# ==========================================

# Large overlap threshold
HIGH_OVERLAP_MIN = 30

# Filter user pairs with large overlap

high_overlap_candidates = co_rated_df[
    (co_rated_df["CoRatedItems"] >= HIGH_OVERLAP_MIN)
    & (co_rated_df["RawCosine"].notna())
].copy()

high_overlap_candidates = high_overlap_candidates.sort_values(
    by=[
        "CoRatedItems",
        "TargetUser",
        "NeighborUser"
    ],
    ascending=[False, True, True]
)

# Remove reversed duplicate pairs

high_overlap_candidates["PairKey"] = [
    tuple(sorted((u, v)))
    for u, v in zip(
        high_overlap_candidates["TargetUser"],
        high_overlap_candidates["NeighborUser"]
    )
]

high_overlap_candidates = high_overlap_candidates.drop_duplicates(
    subset="PairKey"
)

# Select five distinct user pairs

high_overlap_pairs = high_overlap_candidates.head(5).copy()

high_overlap_pairs = high_overlap_pairs.drop(
    columns="PairKey"
)

if len(high_overlap_pairs) < 5:
    raise ValueError(
        "Fewer than five large-overlap user pairs."
    )

# Display the selected pairs
print("\n--- TASK 3: Large Overlap User Pairs ---")
print("Number of qualifying pairs:", len(high_overlap_candidates))
print("\nSelected five user pairs:")
print(high_overlap_pairs.to_string(index=False))

# Compare small and large overlap pairs
low_comparison = low_overlap_pairs.copy()

low_comparison["OverlapGroup"] = "Low"

high_comparison = high_overlap_pairs.copy()

high_comparison["OverlapGroup"] = "High"

comparison_df = pd.concat(    #merge the 2 tables
    [low_comparison, high_comparison],
    ignore_index=True
)
print("\n--- Low vs High Overlap Comparison ---")
print(comparison_df.to_string(index=False))

# Calculate comparison statistics
overlap_summary = comparison_df.groupby(
    "OverlapGroup"
).agg(
    NumberOfPairs=("CoRatedItems", "size"),
    AverageOverlap=("CoRatedItems", "mean"),
    AverageCosine=("RawCosine", "mean"),
    MinimumCosine=("RawCosine", "min"),
    MaximumCosine=("RawCosine", "max")
).reset_index()

print("\n--- Overlap Comparison Summary ---")
print(overlap_summary.to_string(index=False))

# Save Task 3 results
high_overlap_pairs.to_csv(
    RESULTS_DIR / "high_overlap_pairs.csv",
    index=False)

comparison_df.to_csv(
    RESULTS_DIR / "overlap_comparison.csv",
    index=False)

overlap_summary.to_csv(
    RESULTS_DIR / "overlap_summary.csv",
    index=False)
print("\nTask 3 results saved successfully.")
print("TASK 3 COMPLETED SUCCESSFULLY")


#============================
# Task 4: Jaccard Similarity
#============================

def jaccard_similarity(target_count, neighbor_count, overlap):

    union = target_count + neighbor_count - overlap

    if union == 0:
        return np.nan

    similarity = overlap / union

    return similarity

# Test the Jaccard function
assert np.isclose(
    jaccard_similarity(4, 3, 2), 0.4)     #2/(4+3-2)=0.4
assert np.isclose(
    jaccard_similarity(3, 3, 3), 1.0)
assert np.isclose(
    jaccard_similarity(4, 3, 0), 0.0)
print("\nJaccard function tests passed.")

# Calculate Jaccard for all user pairs
jaccard_scores = []

for row in co_rated_df.itertuples(index=False):

    jaccard = jaccard_similarity(
        row.TargetRatings,
        row.NeighborRatings,
        row.CoRatedItems
    )
    jaccard_scores.append(jaccard)

co_rated_df["Jaccard"] = jaccard_scores   # add column 'Jaccard'

# Calculate Jaccard for the 10 pairs
comparison_df["Jaccard"] = [
    jaccard_similarity(
        row.TargetRatings,
        row.NeighborRatings,
        row.CoRatedItems
    )
    for row in comparison_df.itertuples(index=False)
]

print("\n--- TASK 4: Jaccard Similarity ---")
print(comparison_df.to_string(index=False))

# Calculate comparison statistics
jaccard_summary = comparison_df.groupby(
    "OverlapGroup"
).agg(
    NumberOfPairs=("Jaccard", "size"),
    AverageOverlap=("CoRatedItems", "mean"),
    AverageCosine=("RawCosine", "mean"),
    AverageJaccard=("Jaccard", "mean"),
    MinimumJaccard=("Jaccard", "min"),
    MaximumJaccard=("Jaccard", "max")
).reset_index()

print("\n--- Jaccard Comparison Summary ---")
print(jaccard_summary.to_string(index=False))


co_rated_df.to_csv(
    RESULTS_DIR / "all_similarity_results.csv",
    index=False)
comparison_df.to_csv(
    RESULTS_DIR / "jaccard_comparison.csv",
    index=False)
jaccard_summary.to_csv(
    RESULTS_DIR / "jaccard_summary.csv",
    index=False)
print("\nTask 4 results saved successfully.")
print("TASK 4 COMPLETED SUCCESSFULLY")


# ==========================================
# TASK 5: COSINE VS OVERLAP SCATTER PLOT
# ==========================================

# Select pairs with valid cosine similarity
plot_df = co_rated_df[
    (co_rated_df["CoRatedItems"] > 0)
    & (co_rated_df["RawCosine"].notna())
].copy()

# Divide pairs into overlap groups
low_overlap_plot = plot_df[
    plot_df["CoRatedItems"] <= LOW_OVERLAP_MAX    #less than or equal 5
]

medium_overlap_plot = plot_df[
    (plot_df["CoRatedItems"] > LOW_OVERLAP_MAX)
    & (plot_df["CoRatedItems"] < HIGH_OVERLAP_MIN)  #[5-30]
]                             

high_overlap_plot = plot_df[
    plot_df["CoRatedItems"] >= HIGH_OVERLAP_MIN     #+30
]

print("\n--- TASK 5: Scatter Plot ---")

print("Low overlap pairs:", len(low_overlap_plot))
print("Medium overlap pairs:", len(medium_overlap_plot))
print("High overlap pairs:", len(high_overlap_plot))
print("Total plotted pairs:", len(plot_df))

# Create the figure
plt.figure(figsize=(12, 7))
plt.scatter(
    medium_overlap_plot["CoRatedItems"],
    medium_overlap_plot["RawCosine"],
    color="gray",
    alpha=0.15,
    s=10,
    label="Medium Overlap (6-29)"
)

# Plot low-overlap pairs
plt.scatter(
    low_overlap_plot["CoRatedItems"],
    low_overlap_plot["RawCosine"],
    color="orange",
    alpha=0.2,
    s=10,
    label="Low Overlap (1-5)"
)

# Plot high-overlap pairs
plt.scatter(
    high_overlap_plot["CoRatedItems"],
    high_overlap_plot["RawCosine"],
    color="blue",
    alpha=0.3,
    s=10,
    label="High Overlap (30+)"
)

# Add overlap threshold lines
plt.axvline(
    x=LOW_OVERLAP_MAX + 0.5,
    color="orange",
    linestyle="--",
    linewidth=1
)

plt.axvline(
    x=HIGH_OVERLAP_MIN - 0.5,
    color="blue",
    linestyle="--",
    linewidth=1
)

plt.xlabel("Number of Co-Rated Items")
plt.ylabel("Raw Cosine Similarity")
plt.title(
    "Raw Cosine Similarity vs. Number of Co-Rated Items"
)

plt.ylim(0, 1.05)
plt.xlim(left=0)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "cosine_vs_overlap.png",
    dpi=300,
    bbox_inches="tight"
)
print("\nScatter plot saved successfully.")
plt.show()
plt.close()
print("TASK 5 COMPLETED SUCCESSFULLY")


# ==========================================
# TASK 6: COMPARE COSINE AND JACCARD
# ==========================================

# Define Jaccard thresholds
LOW_JACCARD_MAX = 0.05
HIGH_JACCARD_MIN = 0.30

# Select pairs with valid similarity values
valid_similarity_df = co_rated_df[
    co_rated_df["RawCosine"].notna()
    & co_rated_df["Jaccard"].notna()
].copy()

# Remove reversed duplicate pairs
valid_similarity_df["PairKey"] = [
    tuple(sorted((u, v)))
    for u, v in zip(
        valid_similarity_df["TargetUser"],
        valid_similarity_df["NeighborUser"]
    )
]

valid_similarity_df = valid_similarity_df.drop_duplicates(
    subset="PairKey"
).drop(columns="PairKey")

# Find all pairs with high cosine
high_cosine_pairs = valid_similarity_df[
    valid_similarity_df["RawCosine"] >= HIGH_COSINE_MIN
].copy()

# Find high cosine and low Jaccard pairs
high_cosine_low_jaccard = high_cosine_pairs[
    high_cosine_pairs["Jaccard"] <= LOW_JACCARD_MAX
].copy()

# Find high cosine and high Jaccard pairs
high_cosine_high_jaccard = high_cosine_pairs[
    high_cosine_pairs["Jaccard"] >= HIGH_JACCARD_MIN
].copy()

# Calculate percentages
total_high_cosine = len(high_cosine_pairs)
if total_high_cosine > 0:

    low_jaccard_percentage = (
        len(high_cosine_low_jaccard)
        / total_high_cosine
    ) * 100

    high_jaccard_percentage = (
        len(high_cosine_high_jaccard)
        / total_high_cosine
    ) * 100

else:
    low_jaccard_percentage = np.nan
    high_jaccard_percentage = np.nan

# Display statistical results
print("\n--- TASK 6: Cosine vs Jaccard ---")
print("Total valid unique pairs:",
      len(valid_similarity_df))
print("High cosine pairs:",
      total_high_cosine)
print("High cosine and low Jaccard pairs:",
      len(high_cosine_low_jaccard))
print("High cosine and high Jaccard pairs:",
      len(high_cosine_high_jaccard))
print(f"Low Jaccard percentage: "
      f"{low_jaccard_percentage:.2f}%")
print(f"High Jaccard percentage: "
      f"{high_jaccard_percentage:.2f}%")

# Select five examples
cosine_jaccard_examples = (
    high_cosine_low_jaccard.sort_values(
        by=["Jaccard", "RawCosine",
            "TargetUser", "NeighborUser"],
        ascending=[True, False, True, True]
    ).head(5).copy()
)

print("\nExamples of high cosine and low Jaccard:")
print(cosine_jaccard_examples.to_string(index=False))

# Statistical summary
cosine_jaccard_summary = pd.DataFrame({
    "Category": [
        "High Cosine",
        "High Cosine and Low Jaccard",
        "High Cosine and High Jaccard"
    ],

    "NumberOfPairs": [
        total_high_cosine,
        len(high_cosine_low_jaccard),
        len(high_cosine_high_jaccard)
    ],

    "PercentageOfHighCosine": [
        100.0 if total_high_cosine > 0 else np.nan,
        low_jaccard_percentage,
        high_jaccard_percentage
    ]
})
print("\n--- Cosine and Jaccard Summary ---")
print(cosine_jaccard_summary.to_string(index=False))

# Cosine vs Jaccard scatter plot
plt.figure(figsize=(10, 6))
plt.scatter(
    valid_similarity_df["RawCosine"],
    valid_similarity_df["Jaccard"],
    color="gray",
    alpha=0.15,
    s=10,
    label="All Valid Pairs"
)

plt.scatter(
    high_cosine_low_jaccard["RawCosine"],
    high_cosine_low_jaccard["Jaccard"],
    color="orange",
    alpha=0.3,
    s=10,
    label="High Cosine and Low Jaccard"
)

plt.scatter(
    high_cosine_high_jaccard["RawCosine"],
    high_cosine_high_jaccard["Jaccard"],
    color="blue",
    alpha=0.4,
    s=10,
    label="High Cosine and High Jaccard"
)

plt.axvline(
    x=HIGH_COSINE_MIN,
    color="red",
    linestyle="--",
    linewidth=1
)

plt.axhline(
    y=LOW_JACCARD_MAX,
    color="orange",
    linestyle="--",
    linewidth=1
)

plt.axhline(
    y=HIGH_JACCARD_MIN,
    color="blue",
    linestyle="--",
    linewidth=1
)

plt.xlabel("Raw Cosine Similarity")
plt.ylabel("Jaccard Similarity")
plt.title("Raw Cosine Similarity vs. Jaccard Similarity")
plt.xlim(0, 1.05)
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()
plt.savefig(
    RESULTS_DIR / "cosine_vs_jaccard.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close()

cosine_jaccard_examples.to_csv(
    RESULTS_DIR / "cosine_jaccard_examples.csv",
    index=False)
cosine_jaccard_summary.to_csv(
    RESULTS_DIR / "cosine_jaccard_summary.csv",
    index=False)
print("\nTask 6 results saved successfully.")
print("TASK 6 COMPLETED SUCCESSFULLY")


# ==========================================
# TASK 7: HIGH AGREEMENT AND LOW OVERLAP
# ==========================================

# Additional thresholds
MAX_RATING_DIFFERENCE = 0.5
MAX_RELATIVE_OVERLAP = 10.0

# Select candidate pairs from Task 6
agreement_candidates = high_cosine_low_jaccard[
    high_cosine_low_jaccard["CoRatedItems"] >= 2
].copy()

# Calculate relative overlap percentages
agreement_candidates["TargetOverlapPercent"] = (
    agreement_candidates["CoRatedItems"]
    / agreement_candidates["TargetRatings"]
) * 100

agreement_candidates["NeighborOverlapPercent"] = (
    agreement_candidates["CoRatedItems"]
    / agreement_candidates["NeighborRatings"]
) * 100

# Filter pairs with low relative overlap
agreement_candidates = agreement_candidates[
    (
        agreement_candidates["TargetOverlapPercent"]
        <= MAX_RELATIVE_OVERLAP
    )
    & (
        agreement_candidates["NeighborOverlapPercent"]
        <= MAX_RELATIVE_OVERLAP
    )
].copy()

# Calculate actual rating differences
def mean_rating_difference(ratings_a, ratings_b):

    common_movies = sorted(
        ratings_a.keys() & ratings_b.keys()
    )

    if len(common_movies) == 0:
        return np.nan

    differences = [
        abs(ratings_a[movie] - ratings_b[movie])
        for movie in common_movies
    ]

    return sum(differences) / len(differences)

# Apply rating difference function
rating_differences = []

for row in agreement_candidates.itertuples(index=False):

    target_ratings = user_profiles[row.TargetUser]
    neighbor_ratings = user_profiles[row.NeighborUser]
    difference = mean_rating_difference(
        target_ratings,
        neighbor_ratings
    )

    rating_differences.append(difference)

agreement_candidates["MeanAbsoluteRatingDifference"] = (
    rating_differences
)

# Find pairs with high actual rating agreement
high_agreement_pairs = agreement_candidates[
    agreement_candidates["MeanAbsoluteRatingDifference"]
    <= MAX_RATING_DIFFERENCE
].copy()

# Sort qualifying pairs
high_agreement_pairs = high_agreement_pairs.sort_values(
    by=[
        "MeanAbsoluteRatingDifference",
        "Jaccard",
        "RawCosine",
        "TargetUser",
        "NeighborUser"
    ],
    ascending=[True, True, False, True, True]
)

# Select five counterexamples
counterexamples = high_agreement_pairs.head(5).copy()
print("\n--- TASK 7: High Agreement and Low Overlap ---")
print("Number of qualifying pairs:",
      len(high_agreement_pairs))
print("\nSelected counterexamples:")
print(counterexamples.to_string(index=False))

if len(counterexamples) < 5:
    print(
        "Warning: Fewer than five pairs satisfy "
        "the selected thresholds."
    )

# Extract actual common movie ratings
detailed_examples = []
for row in counterexamples.itertuples(index=False):

    target_id = row.TargetUser
    neighbor_id = row.NeighborUser

    target_ratings = user_profiles[target_id]
    neighbor_ratings = user_profiles[neighbor_id]

    common_movies = sorted(
        target_ratings.keys()
        & neighbor_ratings.keys()
    )

    for movie in common_movies:

        target_rating = target_ratings[movie]

        neighbor_rating = neighbor_ratings[movie]

        detailed_examples.append({
            "TargetUser": target_id,
            "NeighborUser": neighbor_id,
            "MovieID": movie,
            "TargetRating": target_rating,
            "NeighborRating": neighbor_rating,
            "AbsoluteDifference": abs(
                target_rating - neighbor_rating
            )
        })

# Convert detailed results into DataFrame
detailed_examples_df = pd.DataFrame(
    detailed_examples,
    columns=[
        "TargetUser",
        "NeighborUser",
        "MovieID",
        "TargetRating",
        "NeighborRating",
        "AbsoluteDifference"
    ])

print("\n--- Actual Ratings of Common Movies ---")
print(detailed_examples_df.to_string(index=False))

high_agreement_pairs.to_csv(
    RESULTS_DIR / "high_agreement_low_overlap.csv",
    index=False)
counterexamples.to_csv(
    RESULTS_DIR / "similarity_counterexamples.csv",
    index=False)
detailed_examples_df.to_csv(
    RESULTS_DIR / "counterexample_rating_details.csv",
    index=False)
print("\nTask 7 results saved successfully.")
print("TASK 7 COMPLETED SUCCESSFULLY")