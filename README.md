# AIE425 – Intelligent Recommender Systems

**Assignment 1:** Neighborhood and Clustering-Based Collaborative Filtering Under Real-World Constraints  
**Semester:** Fall 2026–2027  
**Group:** 19  
**Dataset:** MovieLens 1M

This project investigates how similarity measures, significance weighting, neighborhood size, and user clustering affect rating prediction accuracy, coverage, and computational efficiency. The implementation uses Python and the experiments are organized into three sections.

## 1\. Group members and responsibilities

|Student|Student ID|Assigned work|
|-|-|-|
|Ali Emad Said Mohamed Salem|223102707|Section 1 Part 1; Section 3 Part 3|
|Mariam Ahmed Mohamed Mahmoud Abdallah|223102757|Section 1 Part 2; Section 3 Part 2|
|Toaa Khaled Khalil Kilany|223106085|Section 2 Part 1; Section 3 Part 1|
|Whole group|—|Section 2 Part 2; Section 3 Part 4; integration, report and submission|

## 2\. Dataset

MovieLens 1M is a movie-rating dataset provided by GroupLens Research.

* Official dataset: https://grouplens.org/datasets/movielens/1m/
* Dataset mirror referenced in the report: https://www.kaggle.com/datasets/odedgolden/movielens-1m-dataset

|Property|Value|
|-|-:|
|Users|6,040|
|Movies with observed ratings|3,706|
|Observed ratings|1,000,209|
|Rating scale|1–5|
|Possible user–movie pairs|22,384,240|
|Density|4.47%|
|Sparsity|95.53%|
|Mean rating|3.5816|

The supplied ZIP includes `dataset/ratings.dat`, `movies.dat`, `users.dat` and the original dataset README. If these files are not included in the repository, download MovieLens 1M from the official source, extract it and place the original files directly in the `dataset/` folder. The preprocessing script requires `dataset/ratings.dat`. Follow the dataset's original usage and redistribution terms.

### Experimental preparation

The preprocessing pipeline removes invalid ratings, resolves duplicate user–movie observations by keeping the latest timestamp (last source record breaks ties), generates a sparse rating matrix, and uses a constrained randomized split with **seed 425**. The saved preprocessing report records zero invalid or duplicate records removed.

|Split|Number of ratings|Approximate proportion|
|-|-:|-:|
|Training|640,134|64%|
|Validation|160,033|16%|
|Test|200,042|20%|
|Full training (training + validation)|800,167|80%|

The split reserves 20% of observed ratings for testing and 20% of the remaining observations for validation while maintaining user and item representation in training. Model experiments use `train.csv` for fitting, validation for parameter selection and test observations for final evaluation. Thirty target users are selected (10 per activity group), each with at least 20 training ratings and 10 eligible test ratings. Section 2 and Section 3 Part 1 evaluate 954 target validation ratings and 1,244 target test ratings.

The preprocessing outputs are in `dataset/processed/` and `results/preprocessing/preprocessing\_report.json`.

## 3\. Repository structure
<img width="331" height="492" alt="image" src="https://github.com/user-attachments/assets/c9252267-1058-47c8-9df5-01f990defdf0" />


```text
AIE425\_Assignment\_Group19/
├── dataset/
│   ├── ratings.dat, movies.dat, users.dat, README
│   └── processed/
├── section1_statistical_analysis/
│   ├── descriptive\_analysis.py
│   └── similarity\_reliability.py
├── section2\_neighborhood\_cf/
│   ├── user\_based/
│   ├── significance\_weighting/
│   └── item\_based/
├── section3\_clustering\_cf/
│   ├── kmeans/
│   ├── neighbor\_preservation/
│   └── complexity/
├── utils/
│   └── preprocessing.py
├── results/
│   ├── preprocessing/
│   ├── section1/
│   ├── section2/
│   └── section3/
├── report/
│   └── AIE425\_Assignment\_1\_Group19\_Report.docx
├── README.md
└── requirements.txt
```

The tree describes the supplied archive. The scripts may generate additional result directories as described below.

## 4\. Environment setup

Use **Python 3.11** in **Visual Studio Code**. Open the extracted project folder (the folder containing `README.md`) in VS Code and open its integrated PowerShell terminal. Check that the terminal is in the project root.

```powershell
python --version
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks virtual environment activation, use the environment's interpreter directly instead, for example:

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.txt
```

Select the `.venv` interpreter in VS Code. The required third-party packages are NumPy, Pandas, SciPy and Matplotlib. No Jupyter notebook or Google Colab is required.

## 5\. How to run the assignment

Run the following commands **from the project root**, one at a time, in the listed order. Wait until each script completes successfully before starting the next one. The source code uses paths relative to the project rather than a particular computer's desktop directory.

The archive already includes saved experimental outputs. To reproduce from scratch, keep a backup of the submitted results and run the pipeline in a separate extracted copy, because scripts may overwrite CSV files and figures. Close any interactive Matplotlib plot windows to allow processing to continue.

### Step 1 – Preprocessing

```powershell
python utils/preprocessing.py
```

Generates cleaned ratings, sparse matrices, split datasets, mappings and target-user selections.

### Step 2 – Section 1: Statistical Analysis and Rating Reliability

```powershell
python section1\_statistical\_analysis/descriptive\_analysis.py
python section1\_statistical\_analysis/similarity\_reliability.py
```

* Part 1: rating distributions, sparsity, user activity and rating behavior.
* Part 2: co-rating counts, raw cosine, Jaccard similarity and reliability counterexamples.

### Step 3 – Section 2 Part 1: User-Based CF

**Case Study 1 – Similarity ranking reversal**

```powershell
python section2\_neighborhood\_cf/user\_based/similarity.py
python section2\_neighborhood\_cf/user\_based/case1\_similarity\_rankings.py
python section2\_neighborhood\_cf/user\_based/prediction.py
python section2\_neighborhood\_cf/user\_based/case1\_detailed\_analysis.py
python section2\_neighborhood\_cf/user\_based/case1\_visualization.py
```

**Case Study 2 – Discount factor**

```powershell
python section2\_neighborhood\_cf/significance\_weighting/case2\_discount\_factor.py
python section2\_neighborhood\_cf/significance\_weighting/case2\_prediction.py
python section2\_neighborhood\_cf/significance\_weighting/case2\_detailed\_analysis.py
python section2\_neighborhood\_cf/significance\_weighting/case2\_visualization.py
```

**Case Study 3 – Neighborhood size**

```powershell
python section2\_neighborhood\_cf/user\_based/case3\_neighborhood\_size.py
python section2\_neighborhood\_cf/user\_based/case3\_visualization.py
```

These experiments compare raw cosine, mean-centered cosine and Pearson correlation, apply significance weighting at beta values 5, 10, 20 and 40 (with 0 as the undiscounted baseline), and test neighborhood sizes 5, 10, 20 and 40.

### Step 4 – Section 2 Part 2: Item-Based CF and consolidated comparison

```powershell
python section2\_neighborhood\_cf/item\_based/item\_similarity.py
python section2\_neighborhood\_cf/item\_based/item\_similarity\_rankings.py
python section2\_neighborhood\_cf/item\_based/item\_prediction.py
python section2\_neighborhood\_cf/item\_based/item\_discount\_factor.py
python section2\_neighborhood\_cf/item\_based/item\_detailed\_analysis.py
python section2\_neighborhood\_cf/item\_based/section2\_final\_comparison.py
```

These scripts calculate adjusted cosine similarities, study popular and infrequently rated items, generate predictions, apply discounting and compare the selected user-based and item-based configurations.

### Step 5 – Section 3 Part 1: K-means and clustering-based CF

```powershell
python section3\_clustering\_cf/kmeans/user\_features.py
python section3\_clustering\_cf/kmeans/kmeans\_clustering.py
python section3\_clustering\_cf/kmeans/clustering\_visualization.py
python section3\_clustering\_cf/kmeans/clustering\_based\_cf.py
python section3\_clustering\_cf/kmeans/clustering\_cf\_visualization.py
```

The three user features are mean rating, log(1 + rating count), and rating standard deviation. Features and standardization parameters are calculated using training data only. K-means is evaluated for K = 5, 10, 15, 20, 30 and 50 using WCSS, silhouette score and cluster sizes. Predictions within clusters are compared with global CF.

### Step 6 – Section 3 Part 2 and Part 3

**Required path compatibility step for the supplied code:** The K-means scripts write to `results/section3/part1/`, but the neighbor-preservation and complexity scripts expect cluster assignments under `results/section3\_clustering\_cf/kmeans/`. After Step 5, copy the newly generated assignments to their expected location:

```powershell
New-Item -ItemType Directory -Force -Path "results/section3\_clustering\_cf/kmeans" | Out-Null
Copy-Item "results/section3/part1/cluster\_assignments.csv" "results/section3\_clustering\_cf/kmeans/cluster\_assignments.csv" -Force
```

If running against the supplied saved results without rerunning Step 5, the assignment file is instead in `results/section3/kmeans/cluster\_assignments.csv`; use that as the copy source only if it belongs to the same processed dataset.

```powershell
python section3\_clustering\_cf/neighbor\_preservation/missing\_neighbors.py
python section3\_clustering\_cf/complexity/complexity\_analysis.py
```

Part 2 evaluates neighbor preservation (NP@10) and boundary relaxation allowing up to two external neighbors. Part 3 measures theoretical comparison counts, runtime, memory estimates, cluster imbalance and offline versus online costs.

### Step 7 – Section 3 Part 4: Final Engineering Decision

Review the generated comparison tables and the Final Engineering Decision in the written report. No separate final-decision Python script is present in this archive. The final recommendation should use comparable experimental settings, coverage, accuracy, runtime and memory, and explain the limitations of each approach.

## 6\. Main outputs and supporting evidence

The following paths refer to the saved output files in the supplied archive.

|Evidence|Saved result location|
|-|-|
|R1 – Dataset profile|`results/preprocessing/`, `results/section1/descriptive\_analysis/`|
|R2 – Similarity counterexamples|`results/section1/similarity\_reliability/`, `results/section2/case1/`|
|R3 – User-based CF|`results/section2/case1/`, `results/section2/case3/`|
|R4 – Significance weighting|`results/section2/case2/`|
|R5 – Item-based CF|`results/section2/item\_based/`|
|R6 – K-means evaluation|`results/section3/kmeans/`|
|R7 – Neighbor preservation|`results/section3/neighbor\_preservation/`|
|R8 – Computational efficiency|`results/section3/complexity/`, `results/section3/kmeans/`|
|R9 – Comparative evidence|`results/section2/final\_comparison/` and Section 3 experiment outputs|
|R10 – Final recommendation|Written report (supported by the experimental outputs above)|

For a fresh run, note these differences in output directory names:

|Experiment|Saved archive|Script writes to|
|-|-|-|
|Section 1 similarity reliability|`results/section1/similarity\_reliability/`|`results/section1\_statistical\_analysis/similarity\_reliability/`|
|Section 3 Part 1|`results/section3/kmeans/`|`results/section3/part1/`|
|Section 3 Part 2|`results/section3/neighbor\_preservation/`|`results/section3\_clustering\_cf/neighbor\_preservation/`|
|Section 3 Part 3|`results/section3/complexity/`|`results/section3\_clustering\_cf/complexity/`|

The CSV files provide the numerical evidence behind the report; plots are stored alongside the associated experiment outputs. Important files include `four\_method\_comparison.csv`, `validation\_selected\_configurations.csv`, `selected\_model\_cost.csv`, `clustering\_cf\_metrics.csv`, `neighbor\_preservation\_summary.csv`, `theoretical\_comparison\_counts.csv`, `runtime\_measurements.csv` and `memory\_estimates.csv`.

## 7\. Summary of saved experimental results

### Section 2 – Validation-selected configurations (test results)

|Method|Beta|Neighborhood size (k)|MAE|RMSE|Coverage|
|-|-:|-:|-:|-:|-:|
|Raw cosine|20|20|0.8068|1.0259|100%|
|Mean-centered cosine|40|20|0.7517|0.9633|100%|
|Pearson|40|20|0.7567|0.9673|100%|
|Adjusted cosine (item-based)|40|10|0.7719|0.9884|100%|

Source: `results/section2/final\_comparison/four\_method\_comparison.csv`. All selected configurations predict the same 1,244 test ratings; the selected user-based mean-centered cosine model has the lowest MAE and RMSE in this comparison.

### Section 3 Part 1 – Global versus clustering-based CF

|Configuration|MAE|RMSE|Coverage|
|-|-:|-:|-:|
|Global user-based CF|0.7517|0.9633|100%|
|Strict clustering-based CF (K = 5)|0.7663|0.9748|99.36%|

Both models use mean-centered cosine, beta = 40 and k = 20. K = 5 had the highest silhouette score (0.2513) among the investigated K values. It reduced the mean potential candidate search space by 81.13% and the measured prediction-stage runtime by 45.40% in the saved experiment.

Sources: `results/section3/kmeans/clustering\_cf\_metrics.csv`, `cluster\_search\_space\_summary.csv` and `clustering\_cf\_runtime.csv`.

### Interpretation and limitations

* High similarity based on a small number of common ratings may be unreliable.
* Significance weighting and a suitable neighborhood size improved overall prediction accuracy in Section 2, but individual predictions may still become worse.
* Better cluster compactness does not necessarily imply better recommendations, because useful neighbors may belong to different clusters.
* MAE and RMSE are computed only for successful predictions; coverage is reported separately. Use identical predicted user–item pairs when comparing accuracy across methods with different coverage.
* Section 3 Parts 2 and 3 use a different global top-10 neighbor-list protocol from the item-specific, tuned Section 2 and Section 3 Part 1 experiments. Their accuracy, coverage and runtimes must not be treated as an identical-settings comparison. In particular, the low-coverage global baseline in those files is not the tuned global model with 100% coverage. Interpret the final engineering comparison with this distinction in mind.
* Theoretical full-matrix storage estimates, cached scores, candidate-pair counts and measured runtime are different quantities; do not equate them. Measured times depend on hardware, software versions and which stages were timed.
* These findings are specific to MovieLens 1M and the selected target users; a model that performs well here is not necessarily best for every dataset.

