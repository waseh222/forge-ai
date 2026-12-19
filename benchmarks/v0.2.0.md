# Benchmarks • Forge AI 0.2.0

Run `python benchmarks/compare.py` with the installed ml, api and dev extras. Use a benchmark process with FORGE_TOKEN unset. The driver creates temporary model and database files. [Final measurements](v0.2.0-windows-py311.json) contain the samples, model revisions, input digests, versions and machine characteristics. [Before optimization](v0.2.0-before-windows-py311.json) and the [0.1.0 report](v0.1.0.md) retain the earlier measurements.

## Results on Windows, CPython 3.11.9

All figures below are warm medians on one machine. Each pair gives **native / Forge**. Inference is in microseconds. Training and HTTP are in milliseconds.

| Synthetic workload | Train, ms | In-memory predict, µs | POST /predict, ms |
|---|---:|---:|---:|
| Original classification | 18.61 / 27.62 | 2.31 / 2.43 | 1.277 / 1.287 |
| Mixed classification | 21.63 / 31.71 | 3.42 / 3.52 | 1.299 / 1.190 |
| Numeric regression | 17.09 / 26.02 | 1.77 / 1.88 | 1.280 / 1.279 |
| Mixed regression | 20.49 / 29.22 | 3.70 / 3.33 | 1.308 / 1.338 |

The native training recipe completed faster in every case. Forge also resolves dependencies, validates its graph and saves a verified local revision. The medians include that additional work. The application and direct FastAPI paths both use the same server module. Small timing differences do not demonstrate an inference or server speed advantage.

| Workload | Train / holdout | Held-out result | Trainer export, ms | Server export, ms |
|---|---:|---|---:|---:|
| Original classification | 72 / 24 | Accuracy 0.9167, macro F1 0.9167 | 6.15 | 9.20 |
| Mixed classification | 120 / 40 | Accuracy 0.8750, macro F1 0.8743 | 6.25 | 9.92 |
| Numeric regression | 120 / 40 | MAE 11,773.97, RMSE 14,230.84, R² 0.9616 | 6.23 | 9.41 |
| Mixed regression | 120 / 40 | MAE 3,267.38, RMSE 5,613.35, R² 0.9940 | 6.05 | 9.86 |

These artificial data illustrate the workflows. The regression fixtures share a generated price formula. The mixed variant adds relevant attributes while omitting some numeric and categorical values. The two scores cannot isolate the effect of imputation. The classifications come from different data generators. Neither benchmark measures real-world predictive performance.

A create, read, replace and delete cycle against local SQLite took 36.07 ms native and 36.29 ms through Forge. The combined process peak working set was 182.8 MiB across all tests in this benchmark. That peak includes dependencies and both implementations.

## Measurement procedure

- One initial fit and prediction per path, then alternating native and Forge first. Each training figure uses 12 pairs. Each prediction figure uses 12 pairs of 1,000 calls. HTTP figures use 60 paired requests via TestClient, including JSON handling. The driver checks native pipeline predictions and score agreement before timing.
- The native training path calls the same scikit-learn recipe as the generated trainer. The native prediction path calls the standalone Python scoring function. The SDK path uses ML and API. Each export measurement uses six fresh directories after one warm-up. The CRUD measurement uses 24 pairs of four requests on independent databases after warm-up.
- The timer is perf_counter. Seed 42, holdout fraction 0.25, one numerical fitting thread, no paid service or GPU. The system reported an Intel family 6 model 154 processor with 12 logical CPUs and 16,802,701,312 bytes of RAM. See JSON for additional details.
- HTTP timing excludes socket transport. A separate loopback test covers a real server and restart. Cold installation, concurrency, general production latency and workloads near the memory limits remain unmeasured.

## Optimization experiment

An initial run used the input byte limit as the file read size and transformed the training matrix twice. For the mixed regression fixture, the median CSV stage took 9.44 ms. A focused read test indicated that requesting a 32 MiB buffer was costly even for a tiny CSV. The revised reader checks file size, bounds allocation and rejects size changes. The model reader uses the same approach. The preprocessor now returns its fitted matrix directly.

In the repeated benchmark, mixed regression CSV loading took 0.80 ms and the complete Forge training path fell from 42.05 to 29.22 ms. All four model digests stayed identical across runs. These are paired implementation changes in separate runs, so the total time difference cannot be attributed to any single change.
