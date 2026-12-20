# Release verification • 0.5.0

The installed wheel passed **167 tests in 138.64 seconds** on Windows with Python 3.11.9. All 136 earlier tests and 31 new tests passed. See the [test log](test-results.txt). The build and installation used a local workspace environment with previously installed dependencies, package constraints and no package index. The console reported 0.5.0 and all adapter dependency checks passed. Tests used local sockets for the HTTP server and client.

## Acceptance checks

| Capability | Evidence |
|---|---|
| Three unsupervised tasks | [Model tests](../tests/test_unsupervised.py) compare cluster assignments, coordinates, anomaly scores and decisions on numeric and mixed data, including missing or unseen inputs and custom settings. |
| Holdout isolation | Repeated rows stay together. Varying held-out magnitudes leaves fitted state and imputation unchanged. A category found only in held-out rows stays outside the learned vocabulary. |
| Failure handling | Tests cover mismatched options, missing or forbidden targets, excessive dimensions, invalid contamination, corrupt snapshots, undefined silhouette scores and keeping the current revision after failure. |
| SDK, CLI and HTTP | [Integration tests](../tests/test_unsupervised_services.py) exercise training, inspection, SQLite and prediction, HTTP validation and an actual loopback anomaly request. Portable exports predict with Forge, NumPy and scikit-learn imports blocked. |
| Interoperability | The [benchmark](../benchmarks/README.md) checks 1,800 new results against separate parsing, preprocessing and fitting code. The original benchmarks reproduce all 29 retained supervised revisions from version 0.4.0. |

## Release contents

Three standalone demos use the same [mixed sensor CSV](../examples/sensors-mixed.csv). Each trainer checks the original dataset digest and metrics. Each service includes a pinned snapshot and tests for HTTP prediction and persistent project operations with temporary test storage. Use the release checksums to verify the downloaded archives and Python distributions.

## Scope and next checks

- These synthetic groups are deliberately easy to separate. Each holdout includes just two injected anomalies. Collect independent field labels, evaluate drift and review threshold sensitivity before operational use.
- Standardized numbers and one-hot indicators affect geometric distances. Evaluate feature weighting, stability over repeated splits and time-aware validation where applicable.
- The three unsupervised tasks fit one specified configuration. Supervised model search and importance remain separate. See the [engineering notes](engineering.md) for resource and design limits.
- Clean installation from a public package index, large workloads and other operating systems remain unverified. The service is intended for trusted local use within the [documented boundaries](../SECURITY.md).
