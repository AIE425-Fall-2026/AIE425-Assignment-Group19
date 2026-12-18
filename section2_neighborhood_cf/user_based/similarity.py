# Toaa Kilany 223106085
import numpy as np


# ==========================================
# 1. RAW COSINE SIMILARITY
# ==========================================

def raw_cosine(user_a, user_b):

    a = np.asarray(user_a, dtype=float)
    b = np.asarray(user_b, dtype=float)

    if len(a) != len(b):
        raise ValueError("Vectors must have equal length")

    if len(a) < 2:
        return np.nan

    numerator = np.sum(a * b)

    denominator = (
        np.sqrt(np.sum(a ** 2))
        * np.sqrt(np.sum(b ** 2))
    )

    if denominator == 0:
        return np.nan

    return float(numerator / denominator)


# ==========================================
# 2. MEAN-CENTERED COSINE SIMILARITY
# ==========================================

def mean_centered_cosine(user_a, user_b, mean_a, mean_b):

    a = np.asarray(user_a, dtype=float)
    b = np.asarray(user_b, dtype=float)

    a_centered = a - mean_a
    b_centered = b - mean_b

    return raw_cosine(a_centered, b_centered)


# ==========================================
# 3. PEARSON CORRELATION
# ==========================================

def pearson_correlation(user_a, user_b):

    a = np.asarray(user_a, dtype=float)
    b = np.asarray(user_b, dtype=float)

    if len(a) != len(b):
        raise ValueError("Vectors must have equal length")

    if len(a) < 2:
        return np.nan

    mean_a = np.mean(a)
    mean_b = np.mean(b)

    a_centered = a - mean_a
    b_centered = b - mean_b

    return raw_cosine(a_centered, b_centered)


# ==========================================
# 4. TEST THE SIMILARITY FUNCTIONS
# ==========================================

if __name__ == "__main__":

    user_a = np.array([1, 2, 3, 4])
    user_b = np.array([4, 3, 2, 1])

    print("=" * 50)
    print("SIMILARITY FUNCTIONS TEST")
    print("=" * 50)

    print("Raw Cosine Similarity:",
          round(raw_cosine(user_a, user_b), 4))

    print("Mean-Centered Cosine Similarity:",
          round(mean_centered_cosine(
              user_a,
              user_b,
              np.mean(user_a),
              np.mean(user_b)
          ), 4))

    print("Pearson Correlation:",
          round(pearson_correlation(user_a, user_b), 4))

    print("=" * 50)
    print("SIMILARITY TEST COMPLETED")
    print("=" * 50)
