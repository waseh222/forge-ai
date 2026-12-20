# Release verification • 0.6.0

The installed Python wheel passed **201 tests in 116.57 seconds** on Windows with Python 3.11.9. The [test log](test-results.txt) includes all 167 existing tests and 34 new forecasting checks. The offline wheel build and test used the workspace environment with the tested constraints. The CLI reported 0.6.0 and all dependency checks passed. HTTP tests used Windows loopback sockets.

## Acceptance checks

| Requirement | Verification |
|---|---|
| Preserve temporal order | [Forecast tests](../tests/test_forecast.py) reject gaps, duplicate timestamps, missing targets, unsorted data, mixed time formats, invalid horizons and mismatched options. A leap-year fixture checks date rollover. |
| Prevent future leakage | Replacing the last seven values leaves all selection scores unchanged, changes the final holdout error and changes the full-history forecast. The read-only backtest writes no snapshot. |
| Keep results reproducible | Tests verify deterministic tie order, prior revision access, malformed snapshots, failed retraining and full rollout parity with an independent lagged ridge implementation. |
| Serve and export | [Integration checks](../tests/test_forecast_services.py) cover all four fixed families, selection, the CLI, real loopback HTTP, token checks, malformed requests, SQLite, independent retraining and prediction with Forge, NumPy and sklearn imports blocked. |
| Keep existing models usable | The four older benchmark suites reproduce 35 earlier snapshot digests, including supervised and unsupervised workflows. The [previous release](v0.5.0-release.md) describes the original checks. |
| Compare with other implementations | The [benchmark report](../benchmarks/README.md) includes 15 runs over three series, all fixed rules and automated comparison. An independent implementation agrees on all 190 forecast timestamps and values and 72 fold scores. |

## Reproduction and limits

The three companion demos use the same weekly, hourly and random-walk CSVs as the benchmark. Each standalone trainer checks the input digest, selected estimator and evaluation. Each server includes the fitted revision and supports project CRUD, schema inspection and the forecast endpoint. The release checksum file covers the wheel, source distribution and both ZIP archives.

Use a trusted machine. Saved states contain recent target observations. Read the [security notes](../SECURITY.md) before using private data. The release supports one fixed-interval series at a time. Evaluate business data independently, particularly when events are rare, calendars are irregular or the series has recently changed. The benchmark does not measure large workloads, simultaneous users or accuracy across different forecasting domains.

## Next checks

Test multiple series and calendar-aware sampling, assess interval coverage on independent evaluation windows, and verify packaging and numerical tolerances across other supported Python versions and operating systems.
