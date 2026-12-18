# Toaa Kilany 223106085
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

# ==========================================
# 1. PROJECT PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "results" / "section3" / "part1"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 425

K_VALUES = [5, 10, 15, 20, 30, 50]

MAX_ITER = 300

N_INIT = 5

FEATURE_COLUMNS = [
    "Z_MeanRating",
    "Z_LogRatingCount",
    "Z_RatingStd"
]


# ==========================================
# 2. LOAD STANDARDIZED FEATURES
# ==========================================

def load_data():

    features = pd.read_csv(
        RESULTS_DIR / "standardized_user_features.csv"
    )

    original_features = pd.read_csv(
        RESULTS_DIR / "user_features.csv"
    )

    assert not features["UserID"].duplicated().any()

    assert set(features["UserID"]) == set(
        original_features["UserID"]
    )

    X = features[
        FEATURE_COLUMNS
    ].to_numpy(dtype=float)

    assert np.isfinite(X).all()

    assert np.allclose(
        X.mean(axis=0),
        0,
        atol=1e-10
    )

    assert np.allclose(
        X.std(axis=0),
        1,
        atol=1e-10
    )

    return features, original_features, X


# ==========================================
# 3. K-MEANS++ INITIALIZATION
# ==========================================

def initialize_centroids(X, K, rng):

    n_samples, n_features = X.shape

    centroids = np.empty(
        (K, n_features)
    )

    first_index = rng.integers(
        n_samples
    )

    centroids[0] = X[first_index]

    closest_distances = np.sum(
        (X - centroids[0]) ** 2,
        axis=1
    )

    for j in range(1, K):

        total = closest_distances.sum()

        if total <= 0:

            index = rng.integers(
                n_samples
            )

        else:

            probabilities = (
                closest_distances / total
            )

            index = rng.choice(
                n_samples,
                p=probabilities
            )

        centroids[j] = X[index]

        new_distances = np.sum(
            (X - centroids[j]) ** 2,
            axis=1
        )

        closest_distances = np.minimum(
            closest_distances,
            new_distances
        )

    return centroids


# ==========================================
# 4. ASSIGN USERS TO NEAREST CENTROIDS
# ==========================================

def assign_clusters(X, centroids):

    distances = np.sum(
        (
            X[:, None, :]
            - centroids[None, :, :]
        ) ** 2,
        axis=2
    )

    labels = np.argmin(
        distances,
        axis=1
    )

    return labels, distances


# ==========================================
# 5. HANDLE EMPTY CLUSTERS
# ==========================================

def repair_empty_clusters(
    labels,
    distances,
    K
):

    labels = labels.copy()

    counts = np.bincount(
        labels,
        minlength=K
    )

    for cluster in range(K):

        if counts[cluster] != 0:
            continue

        assigned_distances = distances[
            np.arange(len(labels)),
            labels
        ].copy()

        # Do not move the only member
        # of another cluster.

        assigned_distances[
            counts[labels] <= 1
        ] = -np.inf

        index = np.argmax(
            assigned_distances
        )

        if not np.isfinite(
            assigned_distances[index]
        ):

            raise RuntimeError(
                "Cannot repair empty cluster."
            )

        old_cluster = labels[index]

        labels[index] = cluster

        counts[old_cluster] -= 1
        counts[cluster] += 1

    return labels


# ==========================================
# 6. UPDATE CENTROIDS
# ==========================================

def update_centroids(X, labels, K):

    centroids = np.empty(
        (K, X.shape[1])
    )

    for cluster in range(K):

        members = X[
            labels == cluster
        ]

        if len(members) == 0:

            raise RuntimeError(
                "Empty cluster detected."
            )

        centroids[cluster] = (
            members.mean(axis=0)
        )

    return centroids


# ==========================================
# 7. CALCULATE WCSS
# ==========================================

def calculate_wcss(
    X,
    labels,
    centroids
):

    residuals = (
        X - centroids[labels]
    )

    return float(
        np.sum(residuals ** 2)
    )


# ==========================================
# 8. SINGLE K-MEANS RUN
# ==========================================

def kmeans_single_run(X, K, seed):

    rng = np.random.default_rng(
        seed
    )

    centroids = initialize_centroids(
        X,
        K,
        rng
    )

    previous_labels = None

    converged = False

    history = []

    for iteration in range(
        1, MAX_ITER + 1
    ):

        labels, distances = (
            assign_clusters(
                X,
                centroids
            )
        )

        labels = repair_empty_clusters(
            labels,
            distances,
            K
        )

        new_centroids = update_centroids(
            X,
            labels,
            K
        )

        wcss = calculate_wcss(
            X,
            labels,
            new_centroids
        )

        history.append({

            "Iteration": iteration,

            "WCSS": wcss

        })

        unchanged = (
            previous_labels is not None
            and np.array_equal(
                labels,
                previous_labels
            )
        )

        centroids = new_centroids

        if unchanged:

            converged = True

            break

        previous_labels = labels.copy()

    return {

        "Labels": labels,

        "Centroids": centroids,

        "WCSS": wcss,

        "Iterations": iteration,

        "Converged": converged,

        "History": history

    }


# ==========================================
# 9. MULTIPLE K-MEANS INITIALIZATIONS
# ==========================================

def run_kmeans(X, K):

    best = None

    initialization_records = []

    for run in range(N_INIT):

        run_seed = (
            SEED + K * 1000 + run
        )

        result = kmeans_single_run(
            X,
            K,
            run_seed
        )

        initialization_records.append({

            "K": K,

            "Run": run + 1,

            "Seed": run_seed,

            "WCSS": result["WCSS"],

            "Iterations":
                result["Iterations"],

            "Converged":
                result["Converged"]

        })

        if result["Converged"]:

            if (
                best is None
                or result["WCSS"] < best["WCSS"]
            ):

                best = result

                best["BestRun"] = run + 1

    if best is None:

        raise RuntimeError(
            f"No converged run for K={K}"
        )

    return best, initialization_records


# ==========================================
# 10. MANUAL SILHOUETTE SCORE
# ==========================================

def calculate_silhouette(
    X,
    labels,
    K,
    batch_size=256
):

    n_samples = len(X)

    cluster_indices = [

        np.flatnonzero(
            labels == cluster
        )

        for cluster in range(K)

    ]

    sizes = np.array([

        len(indices)

        for indices in cluster_indices

    ])

    scores = np.zeros(
        n_samples
    )

    for start in range(
        0,
        n_samples,
        batch_size
    ):

        end = min(
            start + batch_size,
            n_samples
        )

        # Euclidean distances only.
        # Silhouette calculations are manual.

        distances = cdist(
            X[start:end],
            X,
            metric="euclidean"
        )

        batch_labels = labels[
            start:end
        ]

        own_sizes = sizes[
            batch_labels
        ]

        a = np.zeros(
            end - start
        )

        b = np.full(
            end - start,
            np.inf
        )

        for cluster in range(K):

            indices = cluster_indices[
                cluster
            ]

            distance_sum = distances[
                :, indices
            ].sum(axis=1)

            own = (
                batch_labels == cluster
            )

            other = ~own

            valid_own = (
                own
                & (own_sizes > 1)
            )

            a[valid_own] = (

                distance_sum[valid_own]

                / (
                    own_sizes[valid_own] - 1
                )

            )

            b[other] = np.minimum(

                b[other],

                distance_sum[other]
                / sizes[cluster]

            )

        denominator = np.maximum(
            a,
            b
        )

        valid = (
            (own_sizes > 1)
            & (denominator > 0)
            & np.isfinite(denominator)
        )

        batch_scores = np.zeros(
            end - start
        )

        batch_scores[valid] = (

            (b[valid] - a[valid])

            / denominator[valid]

        )

        # Singleton clusters have score 0.

        scores[start:end] = batch_scores

    return float(
        scores.mean()
    ), scores


# ==========================================
# 11. VERIFY CLUSTERING RESULTS
# ==========================================

def verify_clustering(
    X,
    labels,
    centroids,
    K,
    silhouette_scores
):

    assert len(labels) == len(X)

    assert len(
        np.unique(labels)
    ) == K

    assert np.isfinite(
        centroids
    ).all()

    assert np.isfinite(
        silhouette_scores
    ).all()

    assert (
        silhouette_scores >= -1 - 1e-10
    ).all()

    assert (
        silhouette_scores <= 1 + 1e-10
    ).all()

    nearest, distances = assign_clusters(
        X,
        centroids
    )

    assigned_distance = distances[
        np.arange(len(X)),
        labels
    ]

    minimum_distance = distances.min(
        axis=1
    )

    assert np.allclose(
        assigned_distance,
        minimum_distance,
        atol=1e-10,
        rtol=1e-10
    )

    for cluster in range(K):

        expected = X[
            labels == cluster
        ].mean(axis=0)

        assert np.allclose(
            centroids[cluster],
            expected
        )


# ==========================================
# 12. CHARACTERIZE CLUSTERS
# ==========================================

def characterize_clusters(
    assignments,
    original_features,
    K
):

    merged = assignments.merge(
        original_features,
        on="UserID",
        how="inner"
    )

    assert len(merged) == len(
        assignments
    )

    summary = merged.groupby(
        "Cluster",
        as_index=False
    ).agg(

        ClusterSize=(
            "UserID", "size"
        ),

        MeanRating=(
            "MeanRating", "mean"
        ),

        MeanRatingCount=(
            "RatingCount", "mean"
        ),

        MeanLogRatingCount=(
            "LogRatingCount", "mean"
        ),

        MeanRatingStd=(
            "RatingStd", "mean"
        ),

        MeanSilhouette=(
            "Silhouette", "mean"
        )

    )

    summary["ClusterPercent"] = (

        summary["ClusterSize"]

        / len(merged) * 100

    )

    summary["K"] = K

    return summary


# ==========================================
# 13. MAIN EXPERIMENT
# ==========================================

def main():

    print("=" * 60)

    print(
        "SECTION 3 - PART 1: K-MEANS CLUSTERING"
    )

    print("=" * 60)

    features, original_features, X = (
        load_data()
    )

    print("Total users:", len(X))

    print("Number of features:", X.shape[1])

    print("Initialization runs:", N_INIT)

    print("Random seed:", SEED)

    metrics_records = []

    all_assignments = []

    all_centroids = []

    all_profiles = []

    all_histories = []

    all_initializations = []

    for K in K_VALUES:

        print("\n" + "=" * 60)

        print("Testing K =", K)

        print("=" * 60)

        start = perf_counter()

        result, initialization_records = (
            run_kmeans(X, K)
        )

        clustering_time = (
            perf_counter() - start
        )

        labels = result["Labels"]

        centroids = result["Centroids"]

        print(
            "Calculating silhouette score..."
        )

        start = perf_counter()

        silhouette, individual_scores = (
            calculate_silhouette(
                X,
                labels,
                K
            )
        )

        silhouette_time = (
            perf_counter() - start
        )

        verify_clustering(

            X,

            labels,

            centroids,

            K,

            individual_scores

        )

        sizes = np.bincount(
            labels,
            minlength=K
        )

        metrics_records.append({

            "K": K,

            "WCSS": result["WCSS"],

            "SilhouetteScore": silhouette,

            "Iterations":
                result["Iterations"],

            "BestRun":
                result["BestRun"],

            "Converged":
                result["Converged"],

            "MinClusterSize":
                sizes.min(),

            "MaxClusterSize":
                sizes.max(),

            "MeanClusterSize":
                sizes.mean(),

            "ClusteringTimeSeconds":
                clustering_time,

            "SilhouetteTimeSeconds":
                silhouette_time

        })

        assignments = pd.DataFrame({

            "UserID":
                features["UserID"],

            "K": K,

            "Cluster": labels,

            "Silhouette":
                individual_scores

        })

        centroid_table = pd.DataFrame(
            centroids,
            columns=FEATURE_COLUMNS
        )

        centroid_table["Cluster"] = (
            np.arange(K)
        )

        centroid_table["K"] = K

        profiles = characterize_clusters(
            assignments,
            original_features,
            K
        )

        history = pd.DataFrame(
            result["History"]
        )

        history["K"] = K

        history["BestRun"] = (
            result["BestRun"]
        )

        all_assignments.append(
            assignments
        )

        all_centroids.append(
            centroid_table
        )

        all_profiles.append(
            profiles
        )

        all_histories.append(
            history
        )

        all_initializations.extend(
            initialization_records
        )

        print("Best run:", result["BestRun"])

        print(
            "Converged:",
            result["Converged"]
        )

        print(
            "Iterations:",
            result["Iterations"]
        )

        print(
            "WCSS:",
            round(result["WCSS"], 4)
        )

        print(
            "Silhouette Score:",
            round(silhouette, 4)
        )

        print(
            "Minimum cluster size:",
            sizes.min()
        )

        print(
            "Maximum cluster size:",
            sizes.max()
        )

        print(
            "Clustering time:",
            round(clustering_time, 4),
            "seconds"
        )

        print(
            "Clustering verification passed."
        )

    # ======================================
    # 14. COMBINE EXPERIMENTAL RESULTS
    # ======================================

    metrics = pd.DataFrame(
        metrics_records
    )

    metrics["WCSSReductionPercent"] = (

        -metrics["WCSS"].pct_change()
        * 100

    )

    assignments = pd.concat(
        all_assignments,
        ignore_index=True
    )

    centroids = pd.concat(
        all_centroids,
        ignore_index=True
    )

    profiles = pd.concat(
        all_profiles,
        ignore_index=True
    )

    histories = pd.concat(
        all_histories,
        ignore_index=True
    )

    initializations = pd.DataFrame(
        all_initializations
    )

    # ======================================
    # 15. SAVE RESULTS
    # ======================================

    outputs = {

        "clustering_metrics.csv":
            metrics,

        "cluster_assignments.csv":
            assignments,

        "cluster_centroids.csv":
            centroids,

        "cluster_profiles.csv":
            profiles,

        "kmeans_convergence_history.csv":
            histories,

        "kmeans_initialization_results.csv":
            initializations

    }

    for filename, data in outputs.items():

        data.to_csv(
            RESULTS_DIR / filename,
            index=False
        )

    # ======================================
    # 16. PRINT FINAL SUMMARY
    # ======================================

    print("\n--- CLUSTERING QUALITY SUMMARY ---")

    print(
        metrics.round(4)
        .to_string(index=False)
    )

    best_silhouette = metrics.loc[
        metrics["SilhouetteScore"].idxmax()
    ]

    best_wcss = metrics.loc[
        metrics["WCSS"].idxmin()
    ]

    print("\n--- HIGHEST SILHOUETTE SCORE ---")

    print(
        "K =", int(best_silhouette["K"])
    )

    print(
        "Silhouette:",
        round(
            best_silhouette["SilhouetteScore"],
            4
        )
    )

    print("\n--- LOWEST WCSS ---")

    print(
        "K =", int(best_wcss["K"])
    )

    print(
        "WCSS:",
        round(
            best_wcss["WCSS"],
            4
        )
    )

    print(
        "\nFinal K selection requires "
        "joint analysis of WCSS, silhouette "
        "and cluster sizes."
    )

    print(
        "\nTotal cluster assignment records:",
        len(assignments)
    )

    print("\nResults saved to:", RESULTS_DIR)

    print("=" * 60)

    print(
        "K-MEANS CLUSTERING COMPLETED"
    )

    print("=" * 60)


if __name__ == "__main__":
    main()
