# Release history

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
