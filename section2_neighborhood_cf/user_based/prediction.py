# Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd

# =====================================
# 1. PROJECT PATHS AND SETTINGS
# =====================================

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "dataset" / "processed"
RESULTS_DIR = ROOT / "results" / "section2" / "case1"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

METHODS = [
    "RawCosine",
    "MeanCenteredCosine",
    "Pearson"
]

SIMILARITY_COLUMNS = {
    "RawCosine": "RawCosine",
    "MeanCenteredCosine": "MeanCenteredCosine",
    "Pearson": "Pearson"
}

TOP_K = 10


# =====================================
# 2. LOAD DATA
# =====================================

def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "target_test.csv")

    # Load ALL pairwise similarities, not the preselected global Top-10 list.
    similarities = pd.read_csv(
        RESULTS_DIR / "all_similarities.csv"
    )

    return train, test, similarities


# =====================================
# 3. BUILD USER PROFILES
# =====================================

def build_user_profiles(train):
    profiles = {}

    for user_id, group in train.groupby("UserID"):
        profiles[user_id] = dict(
            zip(group["MovieID"], group["Rating"])
        )

    user_means = train.groupby("UserID")["Rating"].mean().to_dict()

    return profiles, user_means


# =====================================
# 4. SELECT TOP-K ELIGIBLE NEIGHBORS
# =====================================

def select_eligible_neighbors(
    user_id,
    movie_id,
    method,
    similarity_groups,
    profiles
):
    """Select the Top-K most similar users who rated the target movie."""

    candidates = similarity_groups.get(user_id)

    if candidates is None or candidates.empty:
        return pd.DataFrame(
            columns=["NeighborUserID", "Similarity"]
        ), 0

    # Keep only neighbors with a valid, positive similarity.
    # This preserves the same positive-neighbor policy used in Case 1 ranking.
    candidates = candidates[
        np.isfinite(candidates["Similarity"])
        & (candidates["Similarity"] > 0)
    ].copy()

    # A neighbor is eligible only if they rated the target movie.
    candidates = candidates[
        candidates["NeighborUserID"].map(
            lambda neighbor_id: movie_id in profiles.get(neighbor_id, {})
        )
    ].copy()

    eligible_count = len(candidates)

    # Rank eligible neighbors, then keep at most TOP_K.
    candidates = candidates.sort_values(
        ["Similarity", "NeighborUserID"],
        ascending=[False, True]
    ).head(TOP_K)

    return candidates, eligible_count


# =====================================
# 5. PREDICT A SINGLE RATING
# =====================================

def predict_rating(
    user_id,
    movie_id,
    neighbors,
    profiles,
    user_means,
    method
):
    numerator = 0.0
    denominator = 0.0
    used_neighbors = 0

    for row in neighbors.itertuples():
        neighbor_id = row.NeighborUserID
        similarity = row.Similarity

        if not np.isfinite(similarity) or similarity <= 0:
            continue

        # This is also checked during neighbor selection.
        if movie_id not in profiles.get(neighbor_id, {}):
            continue

        rating = profiles[neighbor_id][movie_id]

        if method == "RawCosine":
            numerator += similarity * rating
        else:
            centered_rating = rating - user_means[neighbor_id]
            numerator += similarity * centered_rating

        denominator += abs(similarity)
        used_neighbors += 1

    if denominator == 0:
        return np.nan, 0

    prediction = numerator / denominator

    if method != "RawCosine":
        prediction += user_means[user_id]

    prediction = np.clip(prediction, 1, 5)

    return float(prediction), used_neighbors


# =====================================
# 6. GENERATE ALL PREDICTIONS
# =====================================

def generate_predictions(
    test,
    similarities,
    profiles,
    user_means
):
    records = []

    for method in METHODS:
        print("Evaluating:", method)

        # Extract this method's similarity values and rename consistently.
        method_neighbors = similarities[
            ["TargetUserID", "NeighborUserID", SIMILARITY_COLUMNS[method]]
        ].rename(
            columns={SIMILARITY_COLUMNS[method]: "Similarity"}
        )

        # Organize candidate neighbors by target user for faster lookup.
        similarity_groups = {
            user_id: group[["NeighborUserID", "Similarity"]].copy()
            for user_id, group in method_neighbors.groupby("TargetUserID")
        }

        for row in test.itertuples():
            user_id = row.UserID
            movie_id = row.MovieID
            actual = row.Rating

            # Crucial correction: filter by target movie BEFORE applying Top-K.
            eligible_neighbors, eligible_count = select_eligible_neighbors(
                user_id,
                movie_id,
                method,
                similarity_groups,
                profiles
            )

            prediction, used = predict_rating(
                user_id,
                movie_id,
                eligible_neighbors,
                profiles,
                user_means,
                method
            )

            records.append({
                "UserID": user_id,
                "MovieID": movie_id,
                "Method": method,
                "ActualRating": actual,
                "PredictedRating": prediction,
                "EligibleNeighbors": eligible_count,
                "SelectedNeighbors": len(eligible_neighbors),
                "UsedNeighbors": used
            })

    return pd.DataFrame(records)


# =====================================
# 7. EVALUATION METRICS
# =====================================

def evaluate_predictions(predictions):
    results = []

    for method in METHODS:
        group = predictions[predictions["Method"] == method]
        successful = group.dropna(subset=["PredictedRating"])

        total = len(group)
        predicted = len(successful)

        coverage = predicted / total * 100 if total > 0 else np.nan

        if predicted == 0:
            mae = np.nan
            rmse = np.nan
        else:
            errors = successful["ActualRating"] - successful["PredictedRating"]
            mae = np.mean(np.abs(errors))
            rmse = np.sqrt(np.mean(errors ** 2))

        results.append({
            "Method": method,
            "TotalTestRatings": total,
            "SuccessfulPredictions": predicted,
            "MissingPredictions": total - predicted,
            "MAE": mae,
            "RMSE": rmse,
            "CoveragePercent": coverage
        })

    return pd.DataFrame(results)


# =====================================
# 8. COMMON TEST PAIR EVALUATION
# =====================================

def evaluate_common_pairs(predictions):
    available = predictions.dropna(subset=["PredictedRating"])

    common = available.groupby(
        ["UserID", "MovieID"]
    )["Method"].nunique()

    common = common[
        common == len(METHODS)
    ].reset_index()[["UserID", "MovieID"]]

    matched = available.merge(
        common,
        on=["UserID", "MovieID"],
        how="inner"
    )

    results = evaluate_predictions(matched)

    return matched, results


# =====================================
# 9. MAIN FUNCTION
# =====================================

def main():
    print("=" * 60)
    print("CASE STUDY 1 - RATING PREDICTION (ELIGIBLE TOP-K FIX)")
    print("=" * 60)

    train, test, similarities = load_data()

    print("Training ratings:", len(train))
    print("Target test ratings:", len(test))
    print("Similarity records:", len(similarities))

    profiles, user_means = build_user_profiles(train)

    predictions = generate_predictions(
        test,
        similarities,
        profiles,
        user_means
    )

    evaluation = evaluate_predictions(predictions)
    common_predictions, common_evaluation = evaluate_common_pairs(predictions)

    predictions.to_csv(
        RESULTS_DIR / "rating_predictions.csv",
        index=False
    )
    evaluation.to_csv(
        RESULTS_DIR / "evaluation_metrics.csv",
        index=False
    )
    common_predictions.to_csv(
        RESULTS_DIR / "common_predictions.csv",
        index=False
    )
    common_evaluation.to_csv(
        RESULTS_DIR / "common_evaluation.csv",
        index=False
    )

    print("\n--- Overall Evaluation ---")
    print(evaluation.round(4).to_string(index=False))

    print("\n--- Common Test Pair Evaluation ---")
    print(common_evaluation.round(4).to_string(index=False))

    print("\n--- Neighbor Selection Audit ---")
    print(
        predictions.groupby("Method")[[
            "EligibleNeighbors", "SelectedNeighbors", "UsedNeighbors"
        ]].mean().round(2).to_string()
    )

    print("\nResults saved to:", RESULTS_DIR)
    print("=" * 60)
    print("RATING PREDICTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
