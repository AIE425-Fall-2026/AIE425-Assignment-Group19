# Mariam Ahmed Mohamed 223102757
# Toaa Khaled Khalil Kilany 223106085
# Ali Emad Said 223102707

import numpy as np

MIN_COMMON = 2


# ==========================================
# 1. ADJUSTED COSINE SIMILARITY
# ==========================================

def adjusted_cosine(
    ratings_i,
    ratings_j,
    user_means
):

    ratings_i = np.asarray(
        ratings_i, dtype=float
    )

    ratings_j = np.asarray(
        ratings_j, dtype=float
    )

    user_means = np.asarray(
        user_means, dtype=float
    )

    if (
        ratings_i.ndim != 1
        or ratings_j.ndim != 1
        or user_means.ndim != 1
        or ratings_i.shape != ratings_j.shape
        or ratings_i.shape != user_means.shape
    ):

        raise ValueError(
            "Input arrays must have the same shape."
        )

    if len(ratings_i) < MIN_COMMON:
        return np.nan

    if not (
        np.isfinite(ratings_i).all()
        and np.isfinite(ratings_j).all()
        and np.isfinite(user_means).all()
    ):

        return np.nan

    # Center each rating using the
    # corresponding user's training mean.

    centered_i = ratings_i - user_means

    centered_j = ratings_j - user_means

    # Calculate numerator manually.

    numerator = np.sum(
        centered_i * centered_j
    )

    # Calculate Euclidean norms manually.

    norm_i = np.sqrt(
        np.sum(centered_i ** 2)
    )

    norm_j = np.sqrt(
        np.sum(centered_j ** 2)
    )

    denominator = norm_i * norm_j

    if denominator == 0:
        return np.nan

    similarity = numerator / denominator

    return float(
        np.clip(similarity, -1.0, 1.0)
    )


# ==========================================
# 2. SIGNIFICANCE WEIGHTING
# ==========================================

def discounted_similarity(
    similarity,
    common_raters,
    beta
):

    if not np.isfinite(similarity):
        return np.nan

    if beta < 0 or common_raters < 0:
        raise ValueError(
            "Beta and overlap cannot be negative."
        )

    # Beta = 0 represents no discounting.

    if beta == 0:
        return float(similarity)

    discount_factor = min(
        common_raters / beta,
        1.0
    )

    return float(
        similarity * discount_factor
    )


# ==========================================
# 3. VERIFY THE IMPLEMENTATION
# ==========================================

def run_tests():

    print("=" * 60)

    print("ADJUSTED COSINE SIMILARITY TESTS")

    print("=" * 60)

    # Test 1: Identical centered ratings.

    result = adjusted_cosine(
        [5, 4, 2],
        [5, 4, 2],
        [3, 3, 3]
    )

    assert np.isclose(result, 1.0)

    print(
        "Test 1 - Identical patterns:",
        round(result, 6)
    )

    # Test 2: Opposite centered ratings.

    result = adjusted_cosine(
        [5, 4, 2],
        [1, 2, 4],
        [3, 3, 3]
    )

    assert np.isclose(result, -1.0)

    print(
        "Test 2 - Opposite patterns:",
        round(result, 6)
    )

    # Test 3: Insufficient overlap.

    result = adjusted_cosine(
        [5],
        [4],
        [3]
    )

    assert np.isnan(result)

    print(
        "Test 3 - Insufficient overlap:",
        result
    )

    # Test 4: Zero denominator.

    result = adjusted_cosine(
        [3, 3, 3],
        [5, 4, 2],
        [3, 3, 3]
    )

    assert np.isnan(result)

    print(
        "Test 4 - Zero denominator:",
        result
    )

    # Test 5: Numerical example.

    result = adjusted_cosine(
        [5, 3, 2],
        [4, 5, 1],
        [3, 4, 3]
    )

    expected = 3 / np.sqrt(36)

    assert np.isclose(result, expected)

    print(
        "Test 5 - Numerical example:",
        round(result, 6)
    )

    # Test 6: Positive discounting.

    result = discounted_similarity(
        0.9, 5, 20
    )

    assert np.isclose(result, 0.225)

    print(
        "Test 6 - Positive discounting:",
        round(result, 6)
    )

    # Test 7: Negative discounting.

    result = discounted_similarity(
        -0.8, 5, 20
    )

    assert np.isclose(result, -0.2)

    print(
        "Test 7 - Negative discounting:",
        round(result, 6)
    )

    # Test 8: Overlap exceeds beta.

    result = discounted_similarity(
        0.8, 50, 20
    )

    assert np.isclose(result, 0.8)

    print(
        "Test 8 - No discount required:",
        round(result, 6)
    )

    # Test 9: Baseline without discounting.

    result = discounted_similarity(
        0.75, 3, 0
    )

    assert np.isclose(result, 0.75)

    print(
        "Test 9 - Baseline similarity:",
        round(result, 6)
    )

    # Test 10: Undefined similarity.

    result = discounted_similarity(
        np.nan, 5, 20
    )

    assert np.isnan(result)

    print(
        "Test 10 - Undefined similarity:",
        result
    )

    print("\nAll 10 tests passed.")

    print("=" * 60)


if __name__ == "__main__":
    run_tests()
