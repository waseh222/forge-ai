# Forge AI ∞ 0.6.0 benchmarks

Across three synthetic series, the SDK and an independent NumPy and scikit-learn reference agreed on **190 future values and timestamps**, 72 fold scores, all holdout errors and all model choices. Numeric comparisons use relative and absolute tolerances of 1e-9. The four previous benchmark suites reproduced all 35 saved model revisions from v0.5.0.

## Forecast quality

Each series has 280 observations. The middle four columns show final holdout RMSE for fixed rules. Auto selects the lowest mean validation RMSE and uses the selected rule on that same holdout. All errors are in synthetic target units. Lower values are better.

| Data | Steps | Naive | Drift | Seasonal | Ridge | Selected | Mean CV RMSE | Auto RMSE | Auto MAE |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| weekly | 7 | 19.618 | 19.808 | 0.000 | 0.022 | seasonal_naive | 0.000 | 0.000 | 0.000 |
| hourly | 24 | 15.946 | 14.508 | 5.477 | 2.972 | lag_ridge | 2.998 | 2.972 | 2.169 |
| walk | 7 | 3.705 | 3.095 | 2.667 | 3.068 | naive | 4.872 | 3.705 | 3.411 |

- **Weekly** repeats a seven-day pattern exactly. Repeating the last cycle gives zero error by construction. This checks alignment across weekly boundaries.
- **Hourly** combines a daily cycle with trend and noise. Lagged ridge reduced RMSE from 15.946 for the last-value baseline to 2.972. Its 24-step forecast uses only past observations and earlier predictions in that same forecast.
- **Walk** is a seeded random walk. Selection chose the last value. Each other rule did better on the final seven rows. We retained the validation winner. Results on one short holdout are variable.

The [generator](series_data.py) fixes the seed at 606. These are demonstrations of behavior on known data, with no evidence about accuracy on an unrelated business series.

## Warm median times

Forecast measures a whole horizon in microseconds. All other durations are milliseconds. Both training paths read CSVs, run three expanding folds, score the final horizon and refit on the full history. The direct path uses TimeSeriesSplit, array operations and native pipeline predictions. Forge also checks the workflow, validates the model and saves a revision. See [all samples, forecast points and revisions](v0.6.0-forecast.json).

| Data | Rule | Direct train | Forge train | Forecast µs | Reload | POST | Trainer export | Server export |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| weekly | naive | 14.59 | 45.63 | 6.78 | 0.30 | 1.13 | 5.66 | 11.23 |
| weekly | drift | 14.89 | 43.01 | 7.01 | 0.34 | 1.06 | 6.74 | 12.47 |
| weekly | seasonal_naive | 15.00 | 43.41 | 6.55 | 0.28 | 1.47 | 8.31 | 11.25 |
| weekly | lag_ridge | 36.50 | 66.85 | 33.38 | 0.74 | 1.89 | 9.06 | 19.44 |
| weekly | auto | 36.00 | 66.30 | 18.27 | 0.69 | 1.68 | 9.44 | 17.00 |
| hourly | naive | 17.11 | 57.29 | 68.52 | 0.55 | 2.27 | 9.36 | 15.46 |
| hourly | drift | 16.45 | 55.39 | 33.65 | 0.75 | 1.89 | 6.52 | 11.51 |
| hourly | seasonal_naive | 14.75 | 44.12 | 33.18 | 0.49 | 1.11 | 7.86 | 11.08 |
| hourly | lag_ridge | 38.80 | 51.57 | 83.93 | 0.47 | 1.96 | 6.81 | 11.11 |
| hourly | auto | 41.47 | 52.04 | 76.36 | 0.44 | 1.80 | 12.45 | 19.80 |
| walk | naive | 16.65 | 50.37 | 6.97 | 0.42 | 1.85 | 7.90 | 13.41 |
| walk | drift | 15.43 | 47.71 | 7.27 | 0.69 | 1.29 | 7.43 | 11.86 |
| walk | seasonal_naive | 15.02 | 44.06 | 6.80 | 0.34 | 1.09 | 6.47 | 10.50 |
| walk | lag_ridge | 25.65 | 49.18 | 16.24 | 0.33 | 1.16 | 6.13 | 11.46 |
| walk | auto | 23.57 | 51.10 | 8.07 | 0.31 | 1.09 | 6.72 | 11.47 |

Read-only automatic backtests took 45.72 ms for weekly, 28.56 ms for hourly and 26.95 ms for walk. Auto snapshots occupied 1,823, 4,229 and 1,812 bytes respectively. The forecast benchmark process peaked at 218.4 MiB, including both implementations. The direct path was faster for all three automatic training comparisons.

## Method and reproduction

Install all extras using the [guide](../README.md) and run from the source root in a shell with FORGE_TOKEN unset.

```powershell
$env:LOKY_MAX_CPU_COUNT = "1"
& $py benchmarks/series_data.py
& $py benchmarks/forecast.py
& $py benchmarks/compare.py
& $py benchmarks/search.py
& $py benchmarks/ensemble_bench.py
& $py benchmarks/unsupervised_bench.py
```

The first command after the environment setting regenerates the three example CSVs. The other commands use temporary storage and print JSON. The [forecast reference](forecast.py) builds each lag matrix independently, calls a fitted scikit-learn pipeline one step at a time and checks full-horizon output. Weekly and walk use 14 lags and a season of 7. Hourly uses 24 for both. The final holdout follows three disjoint validation horizons. All models use the same chronological cutoffs.

The benchmark uses five alternating paired training samples per method, five backtests per automatic search, five batches of 100 forecast calls, five loads, 20 POSTs using TestClient and three exports of each kind after warm-up. HTTP times include JSON and a result check and exclude network transit. The test suite separately covers real loopback requests. These measurements cover small single-series tasks on Windows with Python 3.11.9, scikit-learn 1.9.0, one numerical fitting thread and CPU execution. No concurrency or large-scale latency claims follow from them.

## Compatibility reruns

The [default and SQLite measurements](v0.6.0-compare.json), [two-family searches](v0.6.0-search.json), [ensembles and five-family searches](v0.6.0-ensemble_bench.json) and [unsupervised comparisons](v0.6.0-unsupervised.json) use the [v0.5.0 methodology](v0.5.0.md). The four default, five search, 20 ensemble and six unsupervised revision hashes matched exactly. All 2,268 ensemble predictions and 1,800 unsupervised reference comparisons passed again.
