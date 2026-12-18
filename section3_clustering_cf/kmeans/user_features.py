# Toaa Kilany 223106085
from pathlib import Path
import numpy as np
import pandas as pd

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "dataset" / "processed"

RESULTS_DIR = ROOT / "results" / "section3" / "part1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_COLUMNS = [
    "MeanRating",
    "LogRatingCount",
    "RatingStd"
]

STANDARDIZED_COLUMNS = [
    "Z_MeanRating",
    "Z_LogRatingCount",
    "Z_RatingStd"
]


# ==========================================
# 2. LOAD TRAINING DATA ONLY
# ==========================================

def load_data():

    train = pd.read_csv(
        DATA_DIR / "train.csv"
    )

    required_columns = [
        "UserID",
        "MovieID",
        "Rating"
    ]

    assert set(required_columns).issubset(
        train.columns
    )

    assert train[
        required_columns
    ].notna().all().all()

    assert train["Rating"].between(
        1, 5
    ).all()

    return train


# ==========================================
# 3. EXTRACT USER FEATURES
# ==========================================

def extract_user_features(train):

    features = train.groupby(
        "UserID",
        as_index=False
    ).agg(

        MeanRating=(
            "Rating", "mean"
        ),

        RatingCount=(
            "Rating", "size"
        ),

        RatingStd=(
            "Rating",
            lambda ratings: np.std(
                ratings.to_numpy(dtype=float),
                ddof=0
            )
        )

    )

    features["LogRatingCount"] = np.log1p(
        features["RatingCount"]
    )

    features = features[[
        "UserID",
        "RatingCount",
        "MeanRating",
        "LogRatingCount",
        "RatingStd"
    ]]

    return features


# ==========================================
# 4. MANUAL Z-SCORE STANDARDIZATION
# ==========================================

def standardize_features(features):

    standardized = features[
        ["UserID"]
    ].copy()

    parameters = []

    for column, z_column in zip(
        FEATURE_COLUMNS,
        STANDARDIZED_COLUMNS
    ):

        values = features[
            column
        ].to_numpy(dtype=float)

        mean = np.mean(values)

        std = np.std(
            values,
            ddof=0
        )

        if std == 0:

            standardized[z_column] = 0.0

        else:

            standardized[z_column] = (
                values - mean
            ) / std

        parameters.append({

            "Feature": column,

            "Mean": mean,

            "StandardDeviation": std

        })

    parameters = pd.DataFrame(
        parameters
    )

    return standardized, parameters


# ==========================================
# 5. VERIFY USER FEATURES
# ==========================================

def verify_features(
    train,
    features,
    standardized,
    parameters
):

    assert len(features) == train[
        "UserID"
    ].nunique()

    assert not features[
        "UserID"
    ].duplicated().any()

    assert features[
        "RatingCount"
    ].sum() == len(train)

    assert features[
        "MeanRating"
    ].between(1, 5).all()

    assert (
        features["RatingStd"] >= 0
    ).all()

    assert np.isfinite(
        features[FEATURE_COLUMNS].to_numpy()
    ).all()

    assert np.isfinite(
        standardized[
            STANDARDIZED_COLUMNS
        ].to_numpy()
    ).all()

    for column, z_column in zip(
        FEATURE_COLUMNS,
        STANDARDIZED_COLUMNS
    ):

        original_std = parameters.loc[
            parameters["Feature"] == column,
            "StandardDeviation"
        ].iloc[0]

        values = standardized[
            z_column
        ].to_numpy()

        assert np.isclose(
            np.mean(values),
            0,
            atol=1e-10
        )

        if original_std > 0:

            assert np.isclose(
                np.std(values, ddof=0),
                1,
                atol=1e-10
            )

        else:

            assert np.allclose(
                values, 0
            )

    print(
        "User feature verification passed."
    )

    print(
        "Z-score standardization verified."
    )


# ==========================================
# 6. GENERATE FEATURE STATISTICS
# ==========================================

def summarize_features(data, columns):

    records = []

    for column in columns:

        values = data[
            column
        ].to_numpy(dtype=float)

        records.append({

            "Feature": column,

            "Mean": np.mean(values),

            "StandardDeviation":
                np.std(values, ddof=0),

            "Minimum": np.min(values),

            "Median": np.median(values),

            "Maximum": np.max(values)

        })

    return pd.DataFrame(records)


# ==========================================
# 7. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 60)

    print(
        "SECTION 3 - PART 1: USER FEATURE EXTRACTION"
    )

    print("=" * 60)

    train = load_data()

    print(
        "Training ratings:",
        len(train)
    )

    print(
        "Training users:",
        train["UserID"].nunique()
    )

    features = extract_user_features(
        train
    )

    standardized, parameters = (
        standardize_features(features)
    )

    verify_features(
        train,
        features,
        standardized,
        parameters
    )

    original_summary = summarize_features(

        features,

        [
            "RatingCount",
            "MeanRating",
            "LogRatingCount",
            "RatingStd"
        ]

    )

    standardized_summary = (
        summarize_features(

            standardized,

            STANDARDIZED_COLUMNS

        )
    )

    # ======================================
    # 8. SAVE RESULTS
    # ======================================

    outputs = {

        "user_features.csv":
            features,

        "standardized_user_features.csv":
            standardized,

        "standardization_parameters.csv":
            parameters,

        "original_feature_summary.csv":
            original_summary,

        "standardized_feature_summary.csv":
            standardized_summary

    }

    for filename, data in outputs.items():

        data.to_csv(
            RESULTS_DIR / filename,
            index=False
        )

    # ======================================
    # 9. PRINT RESULTS
    # ======================================

    print("\n--- ORIGINAL USER FEATURES ---")

    print(
        features.head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n--- ORIGINAL FEATURE SUMMARY ---")

    print(
        original_summary.round(4)
        .to_string(index=False)
    )

    print("\n--- STANDARDIZATION PARAMETERS ---")

    print(
        parameters.round(4)
        .to_string(index=False)
    )

    print("\n--- STANDARDIZED USER FEATURES ---")

    print(
        standardized.head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n--- STANDARDIZED FEATURE SUMMARY ---")

    print(
        standardized_summary.round(6)
        .to_string(index=False)
    )

    print(
        "\nTotal user feature records:",
        len(features)
    )

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)

    print(
        "USER FEATURE EXTRACTION COMPLETED"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
