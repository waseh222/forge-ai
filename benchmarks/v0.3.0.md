# Forge AI 0.3.0 benchmarks

Across five synthetic CSV workloads, Forge and scikit-learn GridSearchCV chose the same parameters. The 30 candidate means matched within numerical tolerance, and final holdout metrics matched exactly. Search improved two holdout scores, tied one and reduced two.

## Quality on reserved data

Higher macro F1 is better for classification. Lower RMSE is better for regression. Price units are synthetic. CV is the mean over three development folds. The other two scores use a separate holdout.

| Dataset | Winning parameters | Mean CV | Default holdout | Selected holdout |
|---|---|---:|---:|---:|
| Original classification | Logistic C 0.1 | 0.8458 | 0.9167 | 0.8748 |
| Mixed churn | Logistic C 1 | 0.8772 | 0.8743 | 0.8743 |
| Numeric housing | Ridge alpha 0.1 | 15,719.59 | 14,230.84 | 14,158.60 |
| Mixed housing | Ridge alpha 0.1 | 6,117.05 | 5,613.35 | 5,622.86 |
| Device state | Tree depth 4 | 0.9565 | 0.9296 | 0.9778 |

The device task rose from 42 to 44 correct predictions out of 45. The original classifier fell from 22 to 21 correct out of 24 when tuned. The default single fit remains available. These results characterize the supplied samples only. The holdout was never used to override a CV winner.

## Median execution time

Warm timings in milliseconds. The first four columns cover read-only comparisons. The last two include refitting and holdout evaluation.

| Workload | One model, 3 folds | Two families | Tune linear | Tune both | Forge full search | GridSearchCV full search |
|---|---:|---:|---:|---:|---:|---:|
| Original classification | 47.83 | 55.05 | 69.86 | 93.20 | 152.84 | 175.91 |
| Mixed churn | 60.63 | 69.29 | 83.32 | 111.25 | 182.56 | 241.38 |
| Numeric housing | 41.56 | 44.61 | 49.30 | 57.52 | 108.27 | 151.24 |
| Mixed housing | 50.41 | 53.70 | 58.88 | 68.39 | 109.70 | 214.16 |
| Device state | 66.52 | 76.44 | 100.51 | 115.06 | 165.75 | 242.99 |

Forge shares one fitted transformation per fold. The reference fits a separate pipeline per candidate and fold with no transformer cache. Forge also serializes the winner and writes local state. The reference leaves its model in memory. These specific paths have different costs. The timing comparison provides no general speed guarantee.

| Selected workload | Prediction, µs | POST /predict, ms | Trainer export, ms | Server export, ms |
|---|---:|---:|---:|---:|
| Original classification | 3.48 | 1.96 | 9.24 | 14.23 |
| Mixed churn | 5.44 | 1.98 | 8.56 | 13.39 |
| Numeric housing | 4.39 | 2.35 | 10.63 | 16.65 |
| Mixed housing | 5.24 | 2.00 | 9.93 | 13.14 |
| Device state | 5.17 | 2.18 | 8.85 | 14.21 |

## Default workflow rerun

All four default fits reproduced the v0.2.0 model digests exactly here. Native training finished sooner in each one-fit comparison. Forge also performs graph and dependency checks, validates the artifact and saves it. Times are medians in milliseconds.

| Workload | Direct recipe | Forge single fit | Forge POST /predict |
|---|---:|---:|---:|
| Original classification | 29.46 | 41.07 | 2.10 |
| Mixed churn | 34.22 | 47.57 | 1.89 |
| Numeric housing | 25.15 | 37.21 | 2.13 |
| Mixed housing | 29.65 | 42.14 | 1.89 |

A SQLite create, read, replace and delete cycle took 48.61 ms with the direct service and 47.21 ms through Forge. The [baseline measurements](v0.3.0-baseline.json) include raw samples, stage timings, environment details and export times. See the [0.2.0 report](v0.2.0.md) and [0.1.0 report](v0.1.0.md) for historical measurements. System load can differ across runs.

## Method and reproduction

Run `python benchmarks/search.py` and `python benchmarks/compare.py` from the source root with all extras installed and FORGE_TOKEN unset. Both print JSON and use temporary state. The [raw search results](v0.3.0-search.json) include fold scores, settings, all timed samples and revisions.

- Windows, Python 3.11.9, scikit-learn 1.9.0, NumPy 2.4.6, Intel family 6 model 154, 12 logical CPUs, 16,802,701,312 bytes RAM. Peak working set was 183.8 MiB in the search process and 183.9 MiB in the baseline process, including both paths and dependencies.
- Seed 42, holdout fraction 0.25, three development folds, one numerical fitting thread, no GPU. The four read-only modes use 1, 2, 3 and 6 candidates. Both full searches use the same six candidates, 18 CV fits plus one refit, identical group assignments, preprocessing and tie order.
- Timed via perf_counter after warm-up. Five samples per read-only mode, five alternating paired full searches, 40 selected-model POST calls, eight batches of 1,000 predictions and five exports of each type. Baseline runs use 12 paired fits, 12 batches of 1,000 predictions, 60 POST pairs, six exports and 24 CRUD pairs.
- TestClient timings include dispatch and JSON handling and exclude socket transport. Separate tests exercise loopback HTTP. The benchmark does not measure large datasets, cold installation, concurrency, other operating systems or the maximum search budget.
