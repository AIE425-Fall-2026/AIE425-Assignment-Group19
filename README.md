# AIE425 – Intelligent Recommender Systems

**Project:** Neighborhood-Based and Clustering-Based Collaborative Filtering Under Real-World Constraints  
**Course:** AIE425 – Intelligent Recommender Systems  
**Semester:** Fall 2026–2027  
**Group:** 19  
**Dataset:** MovieLens 1M

This repository contains the implementation, experiments, evaluation outputs, and report material for the AIE425 group assignment. The project studies how recommendation quality and computational efficiency are affected by rating sparsity, similarity reliability, neighborhood selection, significance weighting, and user clustering.

---

## 1. Project Objectives

The project aims to:

1. Examine the rating distribution and user behaviour in a real-world numerical ratings dataset.
2. Investigate whether the number of co-rated items is sufficient evidence for trusting user-similarity scores.
3. Implement and compare user-based and item-based collaborative filtering.
4. Study significance weighting and neighborhood-size effects.
5. Build user clusters from training-only behavioural features.
6. Measure how clustering changes the availability of useful neighbors.
7. Compare global, strict-cluster, and boundary-relaxed collaborative filtering in terms of accuracy, coverage, runtime, and memory.
8. Make an evidence-based final engineering recommendation.

The work follows the assignment's three main technical sections: statistical analysis and rating reliability, neighborhood-based collaborative filtering, and clustering-based collaborative filtering and computational efficiency.

---

## 2. Dataset

The project uses the **MovieLens 1M** numerical ratings dataset.

| Property | Value |
|---|---:|
| Users | 6,040 |
| Movies/items | 3,706 |
| Observed ratings | 1,000,209 |
| Rating scale | 1–5 |
| Possible user–movie pairs | 22,384,240 |
| Matrix density | 4.47% |
| Matrix sparsity | 95.53% |
| Mean rating | 3.5816 |
| Median rating | 4.0 |

The data is sparse: most users have rated only a small fraction of all movies. This makes it important to consider overlap, missing predictions, and recommendation coverage rather than evaluating prediction error alone.

### Dataset location

Place the original MovieLens 1M `ratings.dat` file here:

```text
dataset/ratings.dat
```

The preprocessing script expects the file at this location. The dataset should be obtained from the official GroupLens MovieLens 1M distribution. Do not commit large raw data files to a public repository unless the dataset's terms and the course instructions permit it. If the raw data is omitted from the repository, explain how to obtain it here.

---

## 3. Data Preprocessing and Experimental Protocol

Preprocessing uses a fixed random seed of **425**.

### Cleaning

The preprocessing pipeline:

- Loads `ratings.dat`.
- Checks numeric fields and the allowed rating scale.
- Removes invalid records if any are found.
- Resolves repeated user–movie records by keeping the latest rating timestamp; if timestamps tie, the last source record is retained.
- Creates a sparse user–item matrix and ID mappings.
- Checks that the dataset meets the assignment's minimum size and rating requirements.

For the supplied final run, the cleaning report recorded:

- Invalid records removed: **0**
- Duplicate records removed: **0**
- Final cleaned ratings: **1,000,209**

### Train, validation, and test split

A seeded constrained holdout procedure was used. It preserves at least one training rating for every user and every movie.

| Split | Ratings | Share of all ratings |
|---|---:|---:|
| Training | 640,134 | 64% |
| Validation | 160,033 | 16% |
| Test | 200,042 | 20% |
| Full training set (training + validation) | 800,167 | 80% |

The validation set is used for parameter selection. The test set is reserved for final evaluation.

### Target users

Thirty target users were selected for the experiments:

- 10 users from each of three activity groups.
- At least 20 training ratings per target user.
- At least 10 test ratings per target user.

The target-user evaluation is used for experiments that require detailed neighbor and computational analysis. The report should distinguish target-user measurements from theoretical counts calculated over all 6,040 users.

---

## 4. Project Sections

### Section 1 – Statistical Analysis and Rating Reliability

#### Part 1: Rating Distribution and User Behaviour

This part examines:

- Number of ratings per user and per movie.
- Average user ratings and average movie ratings.
- Rating distribution, mean, median, standard deviation, and skewness.
- Highly rated and frequently rated movies.
- User activity and rating-behaviour categories.
- Whether similar average ratings necessarily imply similar preferences.

The supplied results include summary CSV/JSON files and visualizations such as rating distribution, ratings per user, ratings per movie, top movies, and behaviour-category plots.

#### Part 2: Co-Rating Evidence and Similarity Reliability

This part investigates whether two users' similarity score is reliable when they have rated only a few common movies.

It includes:

- Co-rated item counts for eligible user pairs.
- Raw cosine similarity calculations.
- Jaccard similarity calculations.
- Comparisons between low-overlap and high-overlap user pairs.
- Examples and counterexamples where high cosine similarity is supported by very little overlap.
- Scatter plots and summary statistics.

**Main observation:** a high cosine score does not necessarily imply strong evidence of similar preferences. In the supplied examples, some pairs had cosine similarity of 1.0 based on only two co-rated items, while their Jaccard similarity was very low.

### Section 2 – Neighborhood-Based Collaborative Filtering

#### Part 1: User-Based Collaborative Filtering

The user-based experiments compare:

- Raw Cosine.
- Mean-Centered Cosine.
- Pearson Correlation.

The case studies examine:

1. Similarity ranking and neighbor selection.
2. Significance weighting, which discounts similarity scores based on the amount of common evidence.
3. Neighborhood size and its effect on prediction quality and coverage.

The evaluation uses MAE, RMSE, and prediction coverage. Missing predictions are counted separately; they are not silently treated as correct predictions or replaced with actual ratings.

#### Part 2: Item-Based Collaborative Filtering

The item-based experiments use **Adjusted Cosine Similarity**, which accounts for user rating tendencies when comparing items.

The experiments examine:

- Item–item similarity and top item neighbors.
- Item-based prediction.
- Item-based significance weighting.
- Item popularity and the effect of discounting popular-item relationships.
- Prediction examples and comparisons with user-based collaborative filtering.

### Section 3 – Clustering-Based Collaborative Filtering and Computational Efficiency

#### Part 1: Clustering Quality Versus Recommendation Quality

User features are calculated from training observations only:

- Mean rating.
- Log-transformed number of ratings.
- Rating standard deviation.

The features are standardized using Z-score normalization before K-Means clustering. The tested cluster counts are:

```text
K = 5, 10, 15, 20, 30, 50
```

The supplied experiment selected **K = 5**, based on the silhouette score together with adequate cluster sizes.

| Clustering result | Value |
|---|---:|
| Selected K | 5 |
| Silhouette score | 0.2513 |
| WCSS | 6,819.44 |
| Smallest cluster | 660 users |
| Largest cluster | 1,583 users |

The clustering-based recommender is then compared with the global user-based model.

#### Part 2: The Missing Neighbor Problem

This part checks whether the globally most similar users remain in the same cluster as the target user.

The main measure is Neighbor Preservation at 10:

\[
NP@10(u)=\frac{|N^{global}_{10}(u)\cap C(u)|}{10}
\]

where \(N^{global}_{10}(u)\) is the target user's global top-10 neighbor set and \(C(u)\) is the set of other users in the target user's cluster.

The analysis includes cluster membership, per-user preservation, average NP@10, users with the lowest preservation, prediction comparisons, and the relationship between preservation and prediction error.

For K = 5 with Mean-Centered Cosine, the supplied average NP@10 was **0.0967**. This corresponds to approximately **0.97 of the ten global neighbors** being preserved within the target user's cluster on average. The result illustrates why strict cluster boundaries can exclude useful neighbors.

Boundary relaxation was tested by retaining in-cluster neighbors while allowing a limited number of external neighbors (up to two in the documented experiment).

#### Part 3: Computational Complexity Challenge

The project compares:

- Global user-based CF.
- Strict clustering-based user CF.
- Boundary-relaxed clustering-based user CF.

The analysis includes:

- Theoretical user–user comparison counts.
- Within-cluster comparison counts.
- Percentage reduction in comparisons.
- Measured similarity and prediction runtime.
- Estimated memory for similarity storage.
- Offline preprocessing versus online prediction costs.

For the K = 5, Mean-Centered Cosine target-user benchmark:

| Strategy | Similarity pair checks | End-to-end runtime |
|---|---:|---:|
| Global | 181,170 | 24.41 seconds |
| Strict clustering | 34,188 | 6.46 seconds |
| Boundary-relaxed, full external search | 181,170 | 26.26 seconds |

Strict clustering reduced the measured pair checks by approximately **81.13%** relative to global search in this benchmark.

Memory figures are estimates and depend on the storage representation. For example, the boundary-relaxed sparse Top-10 estimate is not directly equivalent to the dense-matrix estimates.

#### Part 4: Final Engineering Decision

The final decision compares:

- Global user-based CF.
- Global item-based CF.
- Strict clustering-based user CF.
- Boundary-relaxed clustering-based user CF.

The comparison should consider MAE, RMSE, coverage, similarity computations, measured runtime, estimated memory, and principal limitations. The lowest computational cost is not automatically the best choice: prediction quality and coverage must also be considered.

---

## 5. Selected Results at a Glance

### Section 2 – Selected User-Based and Item-Based Models

| Model | Selected similarity | β | K | Test MAE | Test RMSE | Test coverage |
|---|---|---:|---:|---:|---:|---:|
| UserCF | Mean-Centered Cosine | 40 | 20 | 0.7517 | 0.9633 | 100% |
| ItemCF | Adjusted Cosine | 40 | 10 | 0.7719 | 0.9884 | 100% |

Both selected models generated predictions for all 1,244 ratings in the common Section 2 test evaluation. The selected UserCF configuration achieved slightly lower MAE and RMSE in this experiment.

### Section 3 – Global and Cluster-Based Comparison

| Model | K | Test MAE | Test RMSE | Test coverage |
|---|---:|---:|---:|---:|
| GlobalCF | 0 | 0.7517 | 0.9633 | 100.00% |
| ClusterCF | 5 | 0.7663 | 0.9748 | 99.36% |

The selected cluster-based model retained competitive prediction quality while reducing the candidate search space.

**Interpretation:** the tuned global user-based model is the strongest predictive choice among the selected Section 2 models. Strict clustering is attractive when computational efficiency is the priority. No configuration should be selected using accuracy or runtime alone.

All numerical findings are specific to this dataset, split, target-user sample, and selected parameters. They should not be assumed to transfer unchanged to other datasets.

---

## 6. Repository Structure

The assignment specification recommends the following source-code organization. The results archive supplied with the project contains the generated outputs under `results/`.

```text
AIE425-Assignment-Group19/
│
├── dataset/
│   ├── ratings.dat
│   └── processed/
│       ├── cleaned_ratings.csv
│       ├── train.csv
│       ├── validation.csv
│       ├── test.csv
│       ├── train_full.csv
│       ├── target_users.csv
│       ├── target_test.csv
│       ├── user_mapping.csv
│       ├── movie_mapping.csv
│       └── sparse matrix files (*.npz)
│
├── section1_statistical_analysis/
│   ├── descriptive_analysis.py
│   └── similarity_reliability/
│
├── section2_neighborhood_cf/
│   ├── user_based/
│   ├── item_based/
│   └── significance_weighting/
│
├── section3_clustering_cf/
│   ├── kmeans/
│   ├── neighbor_preservation/
│   └── complexity/
│
├── utils/
│   └── preprocessing.py
│
├── results/
│   ├── preprocessing/
│   ├── section1/
│   ├── section1_statistical_analysis/
│   ├── section2/
│   └── section3/
│
├── report/
│
├── README.md
└── requirements.txt
```

The exact filenames inside each source folder should be checked against the submitted repository. Some Section 1 result files appear in both `results/section1/` and `results/section1_statistical_analysis/` in the supplied results archive; these are output folders, not separate assignment sections.

---

## 7. Environment Setup

The project was developed in Python 3.11 using a Conda environment named `aie425`.

### Create and activate the environment

```powershell
conda create -n aie425 python=3.11 -y
conda activate aie425
```

### Install the main dependencies

```powershell
python -m pip install --upgrade pip
pip install numpy pandas scipy scikit-learn matplotlib
```

The project uses:

- **NumPy** for numerical operations.
- **Pandas** for loading, cleaning, grouping, and exporting tabular data.
- **SciPy** for sparse matrices and sparse computations.
- **scikit-learn** for supported preprocessing or evaluation utilities where used.
- **Matplotlib** for plots and result visualizations.

If a `requirements.txt` file is supplied in the repository, install from that file instead:

```powershell
pip install -r requirements.txt
```

---

## 8. Running the Project

Run commands from the repository root, not from an individual source folder. This ensures that relative paths resolve correctly.

### Step 1 – Preprocess the dataset

```powershell
python utils/preprocessing.py
```

This step creates the processed CSV files, sparse matrices, ID mappings, target-user files, and the preprocessing report.

### Step 2 – Run Section 1

```powershell
python section1_statistical_analysis/descriptive_analysis.py
```

Then run the similarity-reliability entry script located in:

```text
section1_statistical_analysis/similarity_reliability/
```

### Step 3 – Run Section 2

Run the user-based case studies from:

```text
section2_neighborhood_cf/user_based/
```

A confirmed neighborhood-size entry point is:

```powershell
python section2_neighborhood_cf/user_based/case3_neighborhood_size.py
```

Run the item-based pipeline in this order:

```powershell
python section2_neighborhood_cf/item_based/item_similarity_rankings.py
python section2_neighborhood_cf/item_based/item_prediction.py
```

The item prediction script depends on the item-similarity output generated by the ranking script. Run the significance-weighting and other case-study entry points in their corresponding folders.

### Step 4 – Run Section 3

First run the K-Means clustering entry point in:

```text
section3_clustering_cf/kmeans/
```

The clustering stage must generate cluster assignments before the neighbor-preservation and complexity experiments are run.

Then run:

```powershell
python section3_clustering_cf/neighbor_preservation/missing_neighbors.py
python section3_clustering_cf/complexity/complexity_analysis.py
```

### Find available Python entry points

If a filename differs in the submitted copy, list the scripts in the relevant folder:

```powershell
Get-ChildItem .\section1_statistical_analysis -Recurse -Filter *.py
Get-ChildItem .\section2_neighborhood_cf -Recurse -Filter *.py
Get-ChildItem .\section3_clustering_cf -Recurse -Filter *.py
```

Run the scripts in dependency order. In particular, preprocessing must run before the experiments, K-Means must run before cluster-based experiments, and item similarity ranking must run before item prediction.

---

## 9. Important Output Files

The final results archive contains CSV, JSON, and PNG outputs. The following files are useful starting points.

### Preprocessing

```text
results/preprocessing/preprocessing_report.json
```

Contains dataset statistics, cleaning information, split sizes, and target-user selection details.

### Section 1

```text
results/section1_statistical_analysis/descriptive_analysis/general_statistics.json
results/section1_statistical_analysis/descriptive_analysis/rating_distribution.csv
results/section1_statistical_analysis/descriptive_analysis/user_statistics.csv
results/section1_statistical_analysis/descriptive_analysis/item_statistics.csv
results/section1_statistical_analysis/descriptive_analysis/behavior_category_statistics.csv
results/section1_statistical_analysis/similarity_reliability/co_rated_statistics.csv
results/section1_statistical_analysis/similarity_reliability/cosine_jaccard_summary.csv
results/section1_statistical_analysis/similarity_reliability/overlap_summary.csv
```

### Section 2

```text
results/section2/case1/evaluation_metrics.csv
results/section2/case2/selected_beta_test_results.csv
results/section2/case3/selected_k_test_results.csv
results/section2/final_comparison/four_method_comparison.csv
results/section2/final_comparison/validation_selected_configurations.csv
results/section2/final_comparison/selected_model_cost.csv
results/section2/item_based/analysis/section2_consolidated_metrics.csv
```

### Section 3

```text
results/section3/kmeans/selected_k_clustering.csv
results/section3/kmeans/selected_global_cluster_comparison.csv
results/section3/kmeans/clustering_metrics.csv
results/section3/neighbor_preservation/neighbor_preservation_summary.csv
results/section3/neighbor_preservation/prediction_comparison_summary.csv
results/section3/neighbor_preservation/preservation_error_correlation.csv
results/section3/complexity/prediction_metrics.csv
results/section3/complexity/runtime_measurements.csv
results/section3/complexity/memory_estimates.csv
results/section3/complexity/theoretical_comparison_counts.csv
results/section3/complexity/offline_online_costs.csv
```

The `figures/` or `plots/` subfolders contain visualizations for the report.

---

## 10. Evaluation Metrics

| Metric | Meaning | Preferred direction |
|---|---|---|
| MAE | Mean absolute difference between actual and predicted ratings | Lower |
| RMSE | Root mean squared prediction error; penalizes larger errors more strongly | Lower |
| Coverage | Percentage of requested ratings for which the model produced a prediction | Higher |
| NP@10 | Fraction of the global top-10 neighbors retained within the target user's cluster | Higher |
| Similarity computations | Number of user-pair or item-pair similarity evaluations | Lower, subject to quality |
| Runtime | Measured execution time for the specified experiment | Lower, subject to quality |
| Estimated memory | Estimated storage needed for similarity data | Lower, subject to representation |

MAE and RMSE are calculated only for successful predictions. Coverage is reported separately. Comparisons on matched prediction pairs should be distinguished from comparisons on each model's full prediction set.

---

## 11. Reproducibility and Fair-Comparison Rules

- Use the fixed random seed **425** for reproducible preprocessing and experiments where applicable.
- Derive clustering features and standardization parameters from training data only.
- Use the same evaluation observations when comparing models.
- Select parameters using validation data; reserve the test set for final evaluation.
- Report missing predictions and coverage explicitly.
- Do not silently replace missing predictions with actual ratings or arbitrary values.
- State the similarity formula and whether ratings are centered.
- Distinguish theoretical comparison counts from measured runtime.
- Distinguish offline preprocessing cost from online prediction cost.
- Treat memory values as estimates and document the storage representation.
- Keep source code, generated results, and report files organized in their designated folders.

---

## 12. Limitations

1. The dataset is highly sparse, so many user pairs have limited co-rating evidence.
2. Similarity scores based on very few co-rated items can be unstable.
3. Strict clustering may exclude useful neighbors located in other clusters.
4. Boundary relaxation can improve access to external neighbors, but its cost depends on how those similarities are obtained and cached.
5. Runtime and memory measurements depend on the machine, implementation, data representation, and benchmark scope.
6. The experiments use a selected set of 30 target users for detailed prediction and runtime analyses; those measurements should not be confused with theoretical all-user counts.
7. Numerical findings are specific to MovieLens 1M and the experimental protocol used here.

---

## 13. Team and Deliverables

The assignment is a three-member group project. The final submission should contain:

- The written report in PDF format.
- Complete source code.
- The dataset or a clear download/source instruction in this README if the dataset is too large to include.
- `README.md` and `requirements.txt`.
- Generated results, plots, and supporting evidence.
- The final recommendation and its quantitative justification.

The report should include the cover page, executive summary, dataset and methodology, all three technical sections, comparative discussion, conclusions and recommendations, references/acknowledgment, and an appendix with supporting calculations or results.

---

## 14. Academic and Technical Note

This project is an experimental comparison, not a claim that one collaborative-filtering strategy is universally best. The appropriate model depends on the data, the available rating evidence, the required coverage, and the available computational resources. The final engineering decision should therefore be justified using prediction accuracy, coverage, runtime, memory, and the reliability of the selected neighbors together.


---

## 15. Slide 12 – Evaluation and Mathematical Consistency

The assignment's evaluation rules apply across Sections 1, 2, and 3. They are essential for fair comparisons and should be checked in both the report and the Python implementation.

### 15.1 Similarity and prediction equations

For every implemented method, document the exact equation used in the source code. This includes:

- Raw Cosine similarity.
- Mean-Centered Cosine similarity.
- Pearson correlation.
- Adjusted Cosine similarity.
- Significance weighting, including the definition of the weighting factor and its parameter (β).
- The rating-prediction equation and its denominator.

For every centered method, explicitly state whether each user's mean rating is calculated from:

1. The user's complete training history; or
2. Only the ratings on items shared by the two users.

For item-based Adjusted Cosine, state exactly how each user's mean is calculated and which common-rater set is used. Do not assume that two implementations use the same convention merely because they have the same method name. The equations and centering convention in the report must match the submitted source code.

**Important source limitation:** `results(1).zip` contains generated result files, not the full Python source repository. Therefore, the exact implementation equations and their centering conventions cannot be verified from this results archive alone. Check the relevant `.py` functions before claiming that a particular convention was used.

### 15.2 Neighborhood selection and eligible neighbors

The neighborhood size \(K\) is the **maximum** number of eligible neighbors, not a guaranteed number.

A neighbor may contribute only when it has usable evidence for the target prediction. For example, the neighbor must have rated the target item, and the similarity and prediction denominator must be valid under the implementation's rules.

The report should explain:

- The minimum co-rating requirement, if one is used.
- Whether zero or negative similarities are eligible.
- How ties are handled.
- Why the number of neighbors actually used may be smaller than \(K\).

Do not describe a model as always using exactly \(K\) neighbors unless the code guarantees that.

### 15.3 Undefined values and missing predictions

The implementation and report must explicitly describe how the following cases are handled:

- A zero-variance user or item vector.
- Too few co-rated items to calculate a similarity.
- A zero denominator in a similarity or prediction formula.
- No eligible neighbors for a target rating.
- A missing prediction.

These cases must not silently be converted into zero similarity or a zero rating. Preserve an undefined value (such as `NaN`) or a missing prediction state, and count the case as unavailable for prediction. If the implementation uses a documented fallback, describe that fallback and report how often it is used.

### 15.4 Evaluation: MAE, RMSE, coverage, and common pairs

MAE and RMSE must be calculated only over ratings for which the model produced a valid prediction:

\[
MAE = \frac{1}{N_p}\sum_{(u,i)\in P}
|r_{ui}-\hat r_{ui}|
\]

\[
RMSE = \sqrt{\frac{1}{N_p}\sum_{(u,i)\in P}
(r_{ui}-\hat r_{ui})^2}
\]

where \(P\) is the set of successfully predicted test pairs and \(N_p=|P|\).

Coverage must be reported separately:

\[
Coverage(\%) =
\frac{\text{Number of successful predictions}}
{\text{Total requested test ratings}}\times 100
\]

The report must distinguish two evaluation views:

- **Full predicted subset:** MAE and RMSE are calculated on all pairs each model successfully predicted. Coverage is reported against the same requested test set.
- **Common test pairs:** all compared models are evaluated only on the intersection of test pairs for which every compared model produced a prediction.

These two views answer different questions. Never present them as if they were the same evaluation. State the number of test pairs used in each comparison.

### 15.5 Clustering protocol

Clustering features and all standardization parameters must be derived from training data only. Validation and test ratings must not be used to calculate user features, means, standard deviations, or scaling parameters.

If the silhouette score is estimated using a sample because a full-data calculation is impractical, record:

- The sampling method.
- Sample size.
- Random seed.
- The selected number of clusters.
- The silhouette score and cluster-size distribution.

The supplied K-Means output records the selected configuration in:

```text
results/section3/kmeans/selected_k_clustering.csv
results/section3/kmeans/clustering_metrics.csv
results/section3/kmeans/cluster_assignments.csv
results/section3/kmeans/standardization_parameters.csv
```

### 15.6 Computational cost

Theoretical pair-count reduction and measured runtime speedup are not interchangeable.

Report these separately:

- Theoretical global and within-cluster pair counts.
- Measured similarity-computation time.
- Neighbor-selection time.
- Prediction time.
- End-to-end runtime.
- Offline preparation cost and online prediction cost.
- Estimated memory, including the storage representation used.

A result such as an 80% reduction in theoretical comparisons does not automatically mean an 80% reduction in measured runtime. Runtime also depends on implementation overhead, caching, data access, and hardware.

Relevant outputs include:

```text
results/section3/complexity/theoretical_comparison_counts.csv
results/section3/complexity/runtime_measurements.csv
results/section3/complexity/memory_estimates.csv
results/section3/complexity/offline_online_costs.csv
```

---

## 16. Required Experimental Evidence – R1 to R10

Slide 12 requires consolidated evidence for all ten deliverables. The following map identifies the corresponding files present in the supplied `results(1).zip` archive.

| Required output | Main evidence files | What the evidence supports |
|---|---|---|
| **R1 – Dataset profile** | `results/preprocessing/preprocessing_report.json`; `results/section1/descriptive_analysis/general_statistics.json`; `rating_distribution.csv`; `user_statistics.csv`; `item_statistics.csv` | Dataset size, rating scale, sparsity, rating distribution, user and item activity. |
| **R2 – Similarity counterexamples** | `results/section1/similarity_reliability/similarity_counterexamples.csv`; `cosine_jaccard_examples.csv`; `counterexample_rating_details.csv`; `co_rated_statistics.csv` | Numerical examples showing that a high similarity score can be based on very little overlap. |
| **R3 – User-based CF** | `results/section2/case1/evaluation_metrics.csv`; `rating_predictions.csv`; `top10_neighbors.csv`; `ranking_comparison.csv`; `results/section2/case3/selected_k_test_results.csv`; `neighborhood_metrics.csv` | Similarity-method comparisons, predictions, neighbor selection, MAE, RMSE, and coverage. |
| **R4 – Significance weighting** | `results/section2/case2/best_beta_validation.csv`; `selected_beta_test_results.csv`; `discount_metrics.csv`; `matched_pair_metrics.csv`; `neighbor_replacement.csv` | Validation-based β selection, test results, changes in neighbors, and matched-pair effects. |
| **R5 – Item-based CF** | `results/section2/item_based/analysis/section2_consolidated_metrics.csv`; `results/section2/item_based/case1/all_item_similarities.csv`; `top10_item_neighbors.csv`; `results/section2/item_based/case2/item_discount_metrics.csv`; `item_discount_popularity_metrics.csv` | Adjusted Cosine results, item neighbors, significance weighting, popularity analysis, and comparison with UserCF. |
| **R6 – K-Means evaluation** | `results/section3/kmeans/selected_k_clustering.csv`; `clustering_metrics.csv`; `cluster_assignments.csv`; `cluster_profiles.csv`; `standardization_parameters.csv`; `clustering_cf_metrics.csv` | WCSS, silhouette score, cluster sizes, user assignments, and recommendation quality. |
| **R7 – Neighbor preservation** | `results/section3/neighbor_preservation/neighbor_preservation_summary.csv`; `neighbor_preservation_per_user.csv`; `neighbor_cluster_membership.csv`; `prediction_comparison_summary.csv`; `preservation_error_correlation.csv` | Preserved and excluded neighbors, NP@10, prediction changes, and error relationships. |
| **R8 – Computational efficiency** | `results/section3/complexity/theoretical_comparison_counts.csv`; `runtime_measurements.csv`; `memory_estimates.csv`; `offline_online_costs.csv`; `prediction_metrics.csv` | Pair counts, measured runtime, memory estimates, online/offline costs, accuracy, and coverage. |
| **R9 – Final comparison** | `results/section2/final_comparison/four_method_comparison.csv`; `selected_matched_metrics.csv`; `selected_model_cost.csv`; `results/section3/kmeans/selected_global_cluster_comparison.csv`; `results/section3/neighbor_preservation/prediction_comparison_summary.csv`; `results/section3/complexity/prediction_metrics.csv` | Model comparison and trade-offs. The evaluation scope and test-pair set must be stated for every table. |
| **R10 – Final recommendation** | Final report's recommendation section, supported by R1–R9 outputs | Evidence-based model choice, quantitative justification, limitations, and dataset-specific versus generalizable conclusions. |

### Important R9 comparison warning

The results archive contains several useful pairwise comparison outputs, but it does **not** contain one consolidated four-configuration table that proves Global UserCF, Global ItemCF, Strict ClusterCF, and Boundary-Relaxed ClusterCF were all evaluated on one identical common-pair set with aligned settings.

In particular:

- `results/section2/final_comparison/selected_matched_metrics.csv` compares the selected Section 2 UserCF and ItemCF models on 1,244 common test pairs.
- `results/section3/kmeans/selected_global_cluster_comparison.csv` compares GlobalCF and ClusterCF for the K-Means experiment.
- `results/section3/complexity/prediction_metrics.csv` compares Global, StrictCluster, and BoundaryRelaxed strategies for the complexity experiment. For K = 5 and Mean-Centered Cosine, the three strategies have different successful-prediction subsets and therefore different coverage.

These are distinct experiments and should be labelled accordingly. Do not combine their MAE/RMSE values into a single ranking without explaining the settings and evaluation subsets. For a strict four-way common-pair comparison, the prediction-level outputs must be aligned and evaluated on the intersection of pairs predicted by all four configurations.

### What the results archive can and cannot establish

The supplied ZIP contains many of the numerical CSV and plot outputs needed for R1–R9. R10 is a written recommendation supported by those results, not necessarily a separate CSV.

However, a results archive alone does not prove that every value was generated by the submitted executable code. The final submission must include the source scripts that generate the outputs. The exact similarity equations, centering convention, undefined-value handling, and reproducibility settings must be verified in those scripts and described in the report.

---

## 17. Final Slide 12 Submission Checklist

Before submitting, confirm that:

- [ ] Every similarity and prediction method has its exact equation in the report.
- [ ] The centering convention is stated for every centered similarity.
- [ ] \(K\) is described as a maximum number of eligible neighbors.
- [ ] The eligibility rule for contributing neighbors is documented.
- [ ] Zero variance, insufficient overlap, zero denominators, and missing predictions are handled explicitly.
- [ ] MAE and RMSE use successful predictions only.
- [ ] Coverage is reported separately.
- [ ] Full-subset and common-pair comparisons are clearly distinguished.
- [ ] Clustering features and scaling parameters are training-only.
- [ ] Any sampled silhouette calculation is reproducible.
- [ ] Theoretical pair counts and measured runtime are reported separately.
- [ ] R1–R10 each have supporting executable output files or a clearly identified report section.
- [ ] Every reported numerical table can be traced to a generated CSV or other output file.
