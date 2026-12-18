'''
Mariam Ahmed Mohamed 223102757
Toaa Khaled Khalil Kilany 223106085
Ali Emad Said 223102707
'''

from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, save_npz

SEED = 425
ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
OUTPUT_DIR = DATASET_DIR / "processed"
RESULTS_DIR = ROOT / "results" / "preprocessing"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RATINGS_PATH = DATASET_DIR / "ratings.dat"

#==================================
# 1. LOAD MOVIELENS DATASET
#==================================

def load_dataset():
    ratings = pd.read_csv(
        RATINGS_PATH,
        sep="::",
        engine="python",
        names=[
            "UserID",
            "MovieID",
            "Rating",
            "Timestamp"
        ],
        encoding="latin-1"
    )

    print("\n--- Original Dataset ---")
    print(ratings.head())
    print("\nDataset shape:", ratings.shape)
    print("\nMissing values:")
    print(ratings.isnull().sum())

    return ratings

#==================================
# 2. DATA CLEANING
#==================================

def clean_dataset(ratings):
    ratings = ratings.copy()

    original_count = len(ratings)

    columns = [
        "UserID",
        "MovieID",
        "Rating",
        "Timestamp"
    ]

    for column in columns:
        ratings[column] = pd.to_numeric(
            ratings[column],
            errors="coerce"
        )

    ratings = ratings.dropna(subset=columns)

    ratings = ratings[
        (ratings["UserID"] > 0)
        & (ratings["MovieID"] > 0)
        & (ratings["Timestamp"] >= 0)
        & (ratings["Rating"].isin([1, 2, 3, 4, 5]))
        & (ratings["UserID"] % 1 == 0)
        & (ratings["MovieID"] % 1 == 0)
        & (ratings["Timestamp"] % 1 == 0)
    ].copy()

    invalid_removed = original_count - len(ratings)

    ratings[columns] = ratings[columns].astype("int64")

    before_duplicates = len(ratings)

    # Keep the most recent rating for each user-movie pair
    ratings = ratings.sort_values(
        "Timestamp",
        kind="stable"
    )

    ratings = ratings.drop_duplicates(
        subset=["UserID", "MovieID"],
        keep="last"
    )

    duplicates_removed = before_duplicates - len(ratings)

    ratings = ratings.sort_values(
        ["UserID", "MovieID"]
    ).reset_index(drop=True)

    cleaning_report = {
        "original_records": int(original_count),
        "invalid_records_removed": int(invalid_removed),
        "duplicate_records_removed": int(duplicates_removed),
        "cleaned_records": int(len(ratings)),
        "conflict_resolution":
            "Keep the latest rating by timestamp. "
            "For timestamp ties, keep the last source record."
    }

    print("\n--- Data Cleaning ---")

    for key, value in cleaning_report.items():
        print(f"{key}: {value}")

    return ratings, cleaning_report


#==================================
# 3. VERIFY DATASET REQUIREMENTS
#==================================

def verify_dataset(ratings):
    n_users = ratings["UserID"].nunique()
    n_items = ratings["MovieID"].nunique()
    n_ratings = len(ratings)

    possible_ratings = n_users * n_items

    density = n_ratings / possible_ratings * 100
    sparsity = 100 - density

    checks = {
        "minimum_users": bool(n_users >= 1000),
        "minimum_items": bool(n_items >= 500),
        "minimum_ratings": bool(n_ratings >= 100000),
        "valid_rating_scale": bool(
            ratings["Rating"].between(1, 5).all()
        ),
        "missing_entries": bool(
            n_ratings < possible_ratings
        )
    }

    statistics = {
        "dataset": "MovieLens 1M",
        "users": int(n_users),
        "items": int(n_items),
        "observed_ratings": int(n_ratings),
        "minimum_rating": int(ratings["Rating"].min()),
        "maximum_rating": int(ratings["Rating"].max()),
        "possible_ratings": int(possible_ratings),
        "density_percent": float(density),
        "sparsity_percent": float(sparsity),
        "requirements": checks
    }

    print("\n--- Dataset Statistics ---")

    for key, value in statistics.items():
        print(f"{key}: {value}")

    if not all(checks.values()):
        raise ValueError(
            "Dataset does not meet all assignment requirements."
        )

    print("\nAll dataset selection requirements passed.")

    return statistics

#====================================
# 4. CREATE A SPARSE USER-ITEM MATRIX
#====================================

def create_id_mappings(ratings):
    user_ids = np.sort(ratings["UserID"].unique())
    movie_ids = np.sort(ratings["MovieID"].unique())

    user_mapping = {
        user_id: index
        for index, user_id in enumerate(user_ids)
    }

    movie_mapping = {
        movie_id: index
        for index, movie_id in enumerate(movie_ids)
    }

    return user_mapping, movie_mapping


def construct_sparse_matrix(
    ratings,
    user_mapping,
    movie_mapping
):
    rows = ratings["UserID"].map(user_mapping).to_numpy()

    cols = ratings["MovieID"].map(movie_mapping).to_numpy()

    values = ratings["Rating"].to_numpy(
        dtype=np.float64
    )

    matrix = csr_matrix(
        (values, (rows, cols)),
        shape=(
            len(user_mapping),
            len(movie_mapping)
        )
    )

    print("\nSparse matrix shape:", matrix.shape)
    print("Observed entries:", matrix.nnz)

    return matrix

#======================================
# 5. TRAIN, VALIDATION, AND TEST SPLIT
#======================================

def constrained_split(ratings, holdout_fraction, seed):
    ratings = ratings.reset_index(drop=True)

    rng = np.random.default_rng(seed)

    target_size = round(
        len(ratings) * holdout_fraction
    )

    users = ratings["UserID"].to_numpy()
    items = ratings["MovieID"].to_numpy()

    user_counts = ratings["UserID"].value_counts().to_dict()
    item_counts = ratings["MovieID"].value_counts().to_dict()

    shuffled_indices = rng.permutation(len(ratings))

    holdout_indices = []

    for index in shuffled_indices:
        user = users[index]
        item = items[index]

        # Keep at least one rating for each user and item
        if user_counts[user] > 1 and item_counts[item] > 1:

            holdout_indices.append(index)

            user_counts[user] -= 1
            item_counts[item] -= 1

        if len(holdout_indices) == target_size:
            break

    if len(holdout_indices) != target_size:
        raise ValueError(
            "Unable to achieve the required split "
            "while preserving user and item eligibility."
        )

    holdout_mask = np.zeros(
        len(ratings),
        dtype=bool
    )

    holdout_mask[holdout_indices] = True

    remaining = ratings.loc[
        ~holdout_mask
    ].reset_index(drop=True)

    holdout = ratings.loc[
        holdout_mask
    ].reset_index(drop=True)

    return remaining, holdout


def split_dataset(ratings):
    # Reserve 20% for the final test set
    train_full, test = constrained_split(
        ratings,
        holdout_fraction=0.20,
        seed=SEED
    )

    # Reserve 20% of the remaining 80% for validation
    train, validation = constrained_split(
        train_full,
        holdout_fraction=0.20,
        seed=SEED
    )

    print("\n--- Dataset Splitting ---")

    for name, data in [
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
        ("Full Training", train_full)
    ]:
        percentage = len(data) / len(ratings) * 100

        print(
            f"{name}: {len(data):,} ratings "
            f"({percentage:.2f}%)"
        )

    return train, validation, test, train_full

#=======================
# 6. VERIFY THE SPLITS
#=======================

def verify_splits(
    ratings,
    train,
    validation,
    test,
    train_full
):
    def rating_pairs(data):
        return pd.MultiIndex.from_frame(
            data[["UserID", "MovieID"]]
        )

    train_pairs = rating_pairs(train)
    validation_pairs = rating_pairs(validation)
    test_pairs = rating_pairs(test)

    assert len(
        train_pairs.intersection(test_pairs)
    ) == 0

    assert len(
        train_pairs.intersection(validation_pairs)
    ) == 0

    assert len(
        validation_pairs.intersection(test_pairs)
    ) == 0

    assert (
        len(train) + len(validation) + len(test)
        == len(ratings)
    )

    assert len(train_full) == len(train) + len(validation)

    for name, data in [
        ("Validation", validation),
        ("Test", test)
    ]:
        assert set(data["UserID"]).issubset(
            set(train["UserID"])
        )

        assert set(data["MovieID"]).issubset(
            set(train["MovieID"])
        )

        print(f"{name} eligibility check passed.")

    print("\nAll split verification checks passed.")


#==================================
# 7. SELECTING TARGET USERS (30)
#==================================

def select_target_users(train, test):
    train_counts = train.groupby("UserID").size()
    test_counts = test.groupby("UserID").size()

    user_statistics = pd.DataFrame({
        "TrainingRatings": train_counts,
        "TestRatings": test_counts
    }).fillna(0).astype(int)

    eligible = user_statistics[
        (user_statistics["TrainingRatings"] >= 20)
        & (user_statistics["TestRatings"] >= 10)
    ].copy()

    if len(eligible) < 30:
        raise ValueError(
            "Fewer than 30 eligible target users. "
            "Review the split or seek TA approval."
        )

    eligible = eligible.reset_index()

    eligible = eligible.sort_values(
        ["TrainingRatings", "UserID"]
    ).reset_index(drop=True)

    # Divide eligible users into three ranked activity groups
    groups = np.array_split(
        np.arange(len(eligible)),
        3
    )

    rng = np.random.default_rng(SEED)

    selected_groups = []

    for activity, indices in zip(
        ["Low", "Medium", "High"],
        groups
    ):
        group = eligible.iloc[indices].copy()

        if len(group) < 10:
            raise ValueError(
                f"Not enough users in {activity} group."
            )

        selected_indices = rng.choice(
            group.index.to_numpy(),
            size=10,
            replace=False
        )

        selected = group.loc[
            selected_indices
        ].copy()

        selected["ActivityLevel"] = activity

        selected_groups.append(selected)

    target_users = pd.concat(
        selected_groups,
        ignore_index=True
    )

    assert len(target_users) == 30
    assert target_users["UserID"].nunique() == 30
    assert (target_users["TrainingRatings"] >= 20).all()
    assert (target_users["TestRatings"] >= 10).all()

    print("\n--- Target Users ---")
    print("Eligible users:", len(eligible))
    print(target_users.to_string(index=False))

    print("\nActivity distribution:")
    print(target_users["ActivityLevel"].value_counts())

    return target_users

#============================
# 8. SAVE DATA AND REPORTS
#============================
def save_outputs(
    ratings, train, validation,
    test, train_full, target_users,
    user_mapping, movie_mapping, statistics, cleaning_report
):
    datasets = {
        "cleaned_ratings": ratings,
        "train": train,
        "validation": validation,
        "test": test,
        "train_full": train_full
    }

    for name, data in datasets.items():
        data.to_csv(
            OUTPUT_DIR / f"{name}.csv",
            index=False
        )

        matrix = construct_sparse_matrix(
            data,
            user_mapping,
            movie_mapping
        )

        save_npz(
            OUTPUT_DIR / f"{name}_matrix.npz",
            matrix
        )

    target_users.to_csv(
        OUTPUT_DIR / "target_users.csv",
        index=False
    )

    target_test = test[
        test["UserID"].isin(target_users["UserID"])
    ]

    target_test.to_csv(
        OUTPUT_DIR / "target_test.csv",
        index=False
    )

    pd.DataFrame(
        list(user_mapping.items()),
        columns=["UserID", "MatrixIndex"]
    ).to_csv(
        OUTPUT_DIR / "user_mapping.csv",
        index=False
    )

    pd.DataFrame(
        list(movie_mapping.items()),
        columns=["MovieID", "MatrixIndex"]
    ).to_csv(
        OUTPUT_DIR / "movie_mapping.csv",
        index=False
    )

    report = {
        "random_seed": SEED,
        "dataset_statistics": statistics,
        "cleaning": cleaning_report,
        "splitting_method":
            "Seeded randomized constrained holdout. "
            "Preserve at least one training rating "
            "for every user and item.",
        "split_sizes": {
            "training": len(train),
            "validation": len(validation),
            "test": len(test),
            "full_training": len(train_full)
        },
        "target_selection": {
            "number_of_users": len(target_users),
            "minimum_training_ratings": 20,
            "minimum_test_ratings": 10,
            "activity_groups":
                "Three ranked groups of eligible users "
                "based on training rating counts.",
            "users_per_group": 10
        }
    }

    with open(
        RESULTS_DIR / "preprocessing_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(report, file, indent=4)

    print("\nAll preprocessing outputs saved.")



## MAIN FUNCTION
def main():
    print("=" * 60)
    print("MovieLens 1M - Dataset Preprocessing")
    print("=" * 60)

    ratings = load_dataset()

    ratings, cleaning_report = clean_dataset(ratings)

    statistics = verify_dataset(ratings)

    user_mapping, movie_mapping = create_id_mappings(
        ratings
    )

    train, validation, test, train_full = split_dataset(
        ratings
    )

    verify_splits(
        ratings,
        train,
        validation,
        test,
        train_full
    )

    target_users = select_target_users(
        train,
        test
    )

    save_outputs(
        ratings,
        train,
        validation,
        test,
        train_full,
        target_users,
        user_mapping,
        movie_mapping,
        statistics,
        cleaning_report
    )

    print("\n" + "=" * 60)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    main()