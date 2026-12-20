# Forge AI ∞ 0.5.0 benchmarks

The six new runs matched independent scikit-learn pipelines on **1,800 row-level outputs**. Cluster assignments and anomaly flags matched exactly. PCA coordinates, anomaly scores and numeric diagnostics matched within relative tolerance 1e-10 and absolute tolerance 1e-12. All 29 retained supervised benchmark model revisions matched v0.4.0.

## How well did the models perform?

Both feature-only CSVs contain the same 300 synthetic sensor readings. One adds a mode category and missing cells. The seeded split assigned 225 rows to fitting and 75 to evaluation. The [generator](fixtures.py) supplies separate group and anomaly labels solely for comparison. Neither the CSV files nor the models contain those labels.

| Measure | Numeric | Mixed |
|---|---:|---:|
| K-Means holdout silhouette | 0.5711 | 0.5877 |
| K-Means holdout adjusted Rand index | 1.0000 | 1.0000 |
| Mean squared distance to assigned center | 0.9036 | 1.0332 |
| PCA training variance retained, two axes | 78.31% | 75.19% |
| PCA holdout reconstruction MSE per encoded cell | 0.2296 | 0.1457 |
| Isolation Forest holdout alerts | 2 / 75 | 3 / 75 |
| Injected anomalies found | 2 / 2 | 2 / 2 |
| False alarms | 0 | 1 |

Three deliberately separated groups made clustering easy. Both detectors ranked the two injected holdout anomalies above the ordinary examples. These are the same two events across the two variants. A sample that small cannot establish real-world sensitivity or precision. PCA retained a smaller share of variance in the mixed table. Its error is averaged over seven encoded columns versus four in the numeric table, so the two reconstruction errors have different denominators.

## Execution costs

Warm medians in milliseconds except per-row portable prediction in microseconds. The direct path fits and evaluates a native model in memory. Forge also checks the graph, processes general CSV types, validates a portable model and writes its revision. The direct implementation completed training sooner in each comparison.

| Data | Algorithm | Direct fit | Forge fit | Predict µs | Reload | HTTP POST | Trainer export | Server export |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Numeric | K-Means | 35.98 | 75.40 | 4.4 | 0.73 | 2.97 | 15.12 | 13.06 |
| Numeric | PCA | 29.44 | 70.11 | 6.0 | 0.58 | 2.23 | 10.47 | 15.13 |
| Numeric | Isolation Forest | 92.07 | 237.46 | 49.1 | 12.82 | 2.13 | 9.32 | 41.23 |
| Mixed | K-Means | 39.21 | 94.62 | 5.8 | 0.87 | 2.65 | 12.63 | 16.09 |
| Mixed | PCA | 32.03 | 94.98 | 10.5 | 0.55 | 2.94 | 16.72 | 14.36 |
| Mixed | Isolation Forest | 99.61 | 218.82 | 48.8 | 12.12 | 2.59 | 10.70 | 52.05 |

Isolation Forest incurred the highest inference and reload costs. Its two snapshots were 366,379 and 384,787 bytes. The four other models required 1,356–1,795 bytes. Peak working set for the process including both paths was 194.8 MiB.

## Reproduce and inspect

Install all extras using the [guide](../README.md). From the source root, with FORGE_TOKEN unset, run the following commands. Each prints raw JSON and uses temporary state.

```powershell
$env:LOKY_MAX_CPU_COUNT = "1"
& $py benchmarks/unsupervised_bench.py
& $py benchmarks/compare.py
& $py benchmarks/search.py
& $py benchmarks/ensemble_bench.py
```

- The [independent comparison](unsupervised_bench.py) separately parses the two simple CSVs, splits indices using seed 42, fits standard scikit-learn column transformers and compares all rows and the held-out diagnostics. The simple reference reader assumes these unquoted fixtures. The packaged reader also supports quoted CSV fields and grouped duplicate rows.
- Five alternating pairs of warm fits, six batches of 200 predictions, five loads, 20 in-process POST requests and three fresh exports of each kind per model. HTTP timing excludes network transport. See [raw samples and revision IDs](v0.5.0-unsupervised.json).
- Windows, Python 3.11.9, scikit-learn 1.9.0, NumPy 2.4.6, CPU only, one fitting thread. The [baseline run](v0.5.0-compare.json) records hardware and packages. Large tables, concurrent loads, cold installation and other platforms remain unmeasured.
- The original [four default fits and SQLite cycles](v0.5.0-compare.json), [five tuned searches](v0.5.0-search.json) and [15 explicit ensembles and five expanded searches](v0.5.0-ensemble_bench.json) were rerun. Their revision comparison uses the [v0.4.0 methodology](v0.4.0.md). All 2,268 ensemble reference predictions passed again. Timings vary across runs even when model hashes match.
