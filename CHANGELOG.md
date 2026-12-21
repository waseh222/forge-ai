# Release history

## 0.7.0 · Recommendation and ranking

- Added weighted item cosine scoring, a popularity baseline, candidate filtering, seen-item controls and fallback for unknown users.
- Added seeded per-user and global chronological evaluation with precision, recall, hit rate, NDCG, catalog coverage and cold-start counts.
- Added v7 interaction revisions, portable inference, CLI commands, HTTP endpoints, playground inputs and standalone trainer and server exports. Older snapshot formats remain unchanged.

## 0.6.1 · Local model playground

- Added `model.create_site()` for live fits and `forge site` for saved revisions across all six tasks.
- Added a loopback-only playground with generated inputs, forecast charts and tables, evaluation metrics, run history, Python request examples and JSON or forecast CSV downloads.
- Bundled the browser interface with the Python package. The existing `api` extra supplies the server. Ordinary API and export commands keep their browser-origin restrictions.

## 0.6.0 · Preview

- Added regularly spaced, single-series forecasting via the SDK, CLI and HTTP API with last-value, drift, seasonal and lagged ridge models.
- Added expanding-window comparison, a dedicated final horizon for evaluation, full-history refitting, future timestamps and versioned portable v6 snapshots.
- Added three [worked datasets](examples/), [independent benchmarks](benchmarks/README.md) and [release checks](docs/release.md). Earlier workflows keep their original training and snapshot formats.

## 0.5.0 · Preview

- Added target-free K-Means, PCA and Isolation Forest to the SDK, CLI, typed workflow runtime, FastAPI and standalone Python exports.
- Added held-out diagnostics, portable v5 snapshots, task parameter validation and numeric and mixed synthetic sensor datasets.
- Reproduced all 29 prior benchmark revisions. See the [benchmark report](benchmarks/README.md), [release checks](docs/release.md) and [previous release](docs/v0.4.0-release.md).

## 0.4.0 · Local preview

- Added Random Forest, Gradient Boosting and an equal-weight voting model for both tasks. Select one or compare all five families with `auto_ensemble`. Existing training and `auto` defaults are unchanged.
- Added native feature contributions grouped by original CSV field, optional post-fit permutation analysis and a saved importance report for v4 models.
- Extended JSON prediction, CLI inspection, the HTTP API and independent exports with v4 support. Retained v1–v3 serving and export.
- Added [benchmarks](benchmarks/README.md), [release verification](docs/release.md) and a [v0.3.0 archive](docs/v0.3.0-release.md).

## 0.3.0 · Local preview

- Added read-only cross-validation, optional automatic selection and deterministic bounded tuning for classification and regression. The original train call still performs one fit.
- Added depth-limited decision trees and v3 data-only snapshots carrying the full selection report. Retained read, serve and export support for prior model formats.
- Added CLI cross-validate, training controls, inspectable fold results, selected estimator metadata and independent trainer and service exports.
- Extended performance comparisons with a scikit-learn grid-search reference and a synthetic multiclass task.

## 0.2.0 · 2026-12-19 · Local preview

- Added explicit ridge regression with MAE, RMSE and R² through training, CLI, HTTP and standalone exports.
- Added train-only median and mode imputation, one-hot encoding, explicit categorical codes and unseen-category handling.
- Added v2 JSON models with preprocessing parameters and retained v1 read, prediction and service export support. The new format requires 0.2.0 or later.
- Added numeric and mixed regression examples, mixed classification, release evidence and paired measurements. Reduced small-file allocation and repeated preprocessing.
- CSV missing markers are reserved, including in targets. Check existing data for literal labels such as NA before retraining.

## 0.1.0 · 2026-12-19 · Local preview

- Introduced the ML, API and Forge.project builders, an inspectable workflow DAG, explicit adapters and execution traces.
- Added fitted scikit-learn pipelines, held-out metrics, versioned JSON snapshots and standalone exports.
- Added local FastAPI prediction and persistent SQLite resources with an isolated smoke test.
- Added doctor, train, inspect, test, serve and export commands.

Distribution name: `forgeai-local`. Python import: `forgeai`. The separate ForgeAI Doctor prototype uses the same import name. Keep installations in different environments. No registry publication or external deployment has occurred.
