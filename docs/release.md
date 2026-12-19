# Release verification • 0.4.0

The installed wheel passed **136 tests in 109.88 seconds** on Windows with Python 3.11.9. This includes all 114 earlier tests and 22 new cases. The [test log](test-results.txt) lists each result. The wheel was built and installed offline in a workspace virtual environment with access to existing system packages. The console reported 0.4.0 and the dependency check found no issues. Local API tests used Windows sockets outside the restricted sandbox.

## Acceptance checks

| Capability | Evidence |
|---|---|
| Random Forest, Gradient Boosting and voting | [Differential tests](../tests/test_ensembles.py) compare fresh estimators, probability averaging and numeric predictions across binary, multiclass and regression examples. They include all-missing and unseen-category inputs and repeated training. |
| Feature importance | Tests independently aggregate encoded feature slices, compare holdout permutation with scikit-learn, verify repeatability and reject altered input data. Saved reports are checked when read and on native retraining. |
| Selection and tuning | Cross-validation checks include custom grids, model budgets, both tasks and matching search results between read-only evaluation and training. The [examples](../examples/) were exercised with a ten-trial comparison and a two-setting voting regressor. |
| Local prediction and export | [Service tests](../tests/test_ensemble_services.py) cover CLI output, token checks, API responses and independent server and trainer exports. Exported prediction runs with Forge, NumPy and scikit-learn imports blocked. |
| Existing workflows | Earlier tests still cover v1 and v2 loading, the original training, API and project builders, persistent SQLite CRUD, mixed data, missing inputs, cross-validation and tuning. Saved v3 classifier and regressor fixtures now exercise loading and export. |
| Performance and reproducibility | [Measured results](../benchmarks/README.md) include the reference comparisons and retained workflows. Four default and five original auto-search revisions exactly matched the previous release. |

## Standalone demos

The release includes Random Forest on churn, Gradient Boosting on housing and equal-weight voting on devices. Each trainer reproduced its dataset digest, winning configuration, importance and holdout scores. Each corresponding server passed 11 checks for health, OpenAPI, project operations, feature importance, prediction and invalid input. The three exported snapshot digests, selection reports, rankings and scores match the benchmark records. Source and wheel module contents were compared before packaging.

## Scope and remaining work

- The five datasets are synthetic. See [data construction](v0.3.0-release.md) and earlier release records. Repeated use of these datasets for development limits their value as independent evidence of generalization.
- Voting uses equal weights and uncalibrated probabilities. Native importance depends on model family. Permutation analysis can be noisy on small holdouts. See the [engineering notes](engineering.md) for design choices.
- Search is bounded, sequential and CPU-only. The largest permitted configuration may still exceed the snapshot size cap or local resources. Test with realistic data and memory limits before increasing budgets.
- Clean online installation, other operating systems, large workloads and concurrency remain unverified. Future work includes time-aware splits, user-defined entity groups, calibration checks and uncertainty estimates for permutation scores.
- Use the local service only on a trusted machine within the [documented access boundaries](../SECURITY.md). This release has no external deployment or package publication.
