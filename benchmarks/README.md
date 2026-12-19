# Forge AI ∞ 0.4.0 benchmarks

All **2,268 predictions** across 15 dataset and model pairs agreed with separately fitted scikit-learn estimators. Classification labels matched exactly. Regression used relative tolerance 1e-11 and absolute tolerance 1e-8. All 45 validation scores agreed within tolerance and all 15 sets of holdout metrics matched exactly. These checks cover five small synthetic CSVs on one Windows machine.

## Quality on the reserved holdout

Higher macro F1 is better for dataset, churn and devices. Lower RMSE is better for the housing examples. Default uses a single linear fit. The two search columns report the refitted CV winner on the same reserved data. Each explicit ensemble uses 24 trees or stages per member.

| CSV | Default | auto | Forest | Boosting | Voting | auto_ensemble | Five-family winner |
|---|---:|---:|---:|---:|---:|---:|---|
| dataset | 0.9167 | 0.8748 | 0.8748 | 0.9583 | 0.9161 | 0.8748 | Logistic |
| churn | 0.8743 | 0.8743 | 0.8465 | 0.8730 | 0.8465 | 0.8730 | Boosting |
| housing-numeric | 14230.84 | 14158.60 | 22758.29 | 22790.95 | 22565.79 | 14158.60 | Ridge |
| housing | 5613.35 | 5622.86 | 18746.80 | 21533.45 | 19850.72 | 5622.86 | Ridge |
| devices | 0.9296 | 0.9778 | 0.9778 | 0.9778 | 0.9778 | 0.9778 | Forest |

On devices all three ensembles tied the original selected tree and beat the single logistic fit. On dataset, boosting performed best on the holdout, but development folds favored logistic regression. On churn the five-family search picked boosting and scored slightly below the original linear fit. Ridge had lower RMSE than any of the three ensembles on both housing samples. No selection was changed after inspecting holdout scores.

## Feature importance

On devices, voting assigned 71.1% of native importance to speed. Shuffling speed reduced holdout macro F1 by 0.494 on average. On mixed housing, voting assigned 95.1% to area. Its mean shuffle increased RMSE by 74,344 price units. The two methods sometimes disagree. On dataset, boosting ranked sessions first by impurity and days_idle first by permutation. The [raw results](v0.4.0-ensemble_bench.json) include every original column. These estimates use three shuffles per column on a small holdout.

## Training and inference

Medians after warm-up. Training includes three-fold CV, refitting and evaluation. Forge also validates and saves the model. Prediction and native importance retrieval are in **microseconds**. All other times are in milliseconds. POST uses in-process HTTP. Shuffle measures the complete permutation call including CSV verification. Trainer and server measure export into fresh directories.

| CSV | Family | sklearn fit | Forge fit | Predict µs | POST | Rank µs | Shuffle | Trainer | Server |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dataset | Forest | 186.1 | 246.3 | 19.1 | 1.89 | 5.5 | 79.6 | 14.6 | 16.5 |
| dataset | Boosting | 122.8 | 176.7 | 19.0 | 1.88 | 5.8 | 51.4 | 10.2 | 14.8 |
| dataset | Voting | 234.1 | 292.7 | 38.0 | 2.07 | 5.4 | 76.3 | 11.1 | 18.0 |
| churn | Forest | 168.8 | 241.4 | 22.0 | 2.29 | 9.7 | 97.8 | 8.6 | 18.2 |
| churn | Boosting | 135.6 | 203.5 | 21.6 | 2.10 | 6.2 | 74.4 | 9.3 | 16.8 |
| churn | Voting | 266.2 | 340.2 | 41.8 | 2.11 | 7.3 | 114.6 | 9.6 | 21.8 |
| housing-numeric | Forest | 131.3 | 196.0 | 19.9 | 2.28 | 5.0 | 45.3 | 9.8 | 23.5 |
| housing-numeric | Boosting | 87.0 | 134.2 | 19.8 | 2.04 | 5.0 | 33.8 | 12.7 | 19.0 |
| housing-numeric | Voting | 188.2 | 273.3 | 40.6 | 2.18 | 5.8 | 48.8 | 8.4 | 24.9 |
| housing | Forest | 167.3 | 232.3 | 21.6 | 2.08 | 6.2 | 76.4 | 9.5 | 22.6 |
| housing | Boosting | 101.2 | 161.1 | 21.4 | 2.34 | 6.1 | 56.1 | 9.2 | 16.4 |
| housing | Voting | 207.4 | 279.8 | 40.8 | 2.15 | 6.1 | 81.1 | 11.5 | 24.5 |
| devices | Forest | 180.1 | 240.3 | 18.3 | 2.05 | 5.4 | 81.1 | 8.8 | 16.6 |
| devices | Boosting | 223.3 | 259.8 | 39.7 | 1.93 | 7.1 | 67.4 | 9.3 | 19.5 |
| devices | Voting | 350.9 | 439.9 | 61.2 | 2.32 | 5.4 | 93.7 | 11.1 | 20.9 |

The direct training path finished sooner for all 15 comparisons. Ensemble snapshots ranged from 30,404 to 167,090 bytes. The peak working set of the benchmark process, including both implementations and their dependencies, was 191.0 MiB.

## Automatic selection and compatibility

Six trials in `auto` cover two families with three settings each. Ten trials in `auto_ensemble` cover five families with two settings each. The five-family search does 30 CV fits and one refit. A voting fit trains both members. The CV column shows the winning mean on development folds in the task's score units.

| CSV | auto ms | auto_ensemble ms | Winning CV score |
|---|---:|---:|---:|
| dataset | 158.7 | 601.4 | 0.8458 |
| churn | 181.7 | 690.2 | 0.8777 |
| housing-numeric | 100.6 | 432.3 | 15719.59 |
| housing | 109.5 | 469.4 | 6117.05 |
| devices | 176.9 | 902.7 | 0.9664 |

The four [single-fit revisions](v0.4.0-compare.json) and five [two-family search revisions](v0.4.0-search.json) were byte-identical to [v0.3.0](v0.3.0.md). Single-fit Forge training took 39.4–46.6 ms versus 26.6–33.5 ms for the direct implementation. SQLite CRUD cycles took 50.46 ms in Forge and 49.89 ms in the reference. The original benchmarks also record validation-only, GridSearchCV, export, prediction and API timings.

## Reproduction

Install all extras as described in the [quick start](../README.md), use a shell with FORGE_TOKEN unset and run from the source root. Each script prints JSON and uses temporary storage.

```powershell
& $py benchmarks/ensemble_bench.py
& $py benchmarks/compare.py
& $py benchmarks/search.py
```

- Windows with Python 3.11.9, scikit-learn 1.9.0 and NumPy 2.4.6. Intel family 6 model 154, 12 logical CPUs, 16,802,701,312 bytes RAM. Seed 42, test fraction 0.25, one numerical fitting thread, CPU only.
- The [ensemble reference](ensemble_bench.py) constructs fresh estimators and uses scikit-learn cross_val_score. Both paths share CSV parsing, grouping, split indices, preprocessing and metric helpers. This isolates estimator choice, training orchestration and portable prediction. Common preprocessing errors could affect both paths.
- Each explicit family uses three alternating paired training samples following warm-up. Five-family training and each export and permutation run use three timed repetitions after warm-up. Prediction and ranking use six batches of 100 calls. POST uses 20 requests through TestClient, excluding socket transport. See the [previous methodology](v0.3.0.md) for the unchanged comparison and search scripts.
- A single split and a small sample of warm timings cannot establish generalization, production latency or performance under load. Larger workloads, other operating systems and concurrent training remain unmeasured.
