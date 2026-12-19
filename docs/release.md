# Release gate • 0.2.0

The acceptance criteria extend the [previous release](v0.1.0-release.md). The three original Python workflows, API routes, CLI and v1 snapshot reader must keep working. A regression fit must produce numerical predictions and independently verifiable held-out errors. A category absent during fitting and a missing input must work through both standalone exports and the live service.

| Gate | Verification |
|---|---|
| Existing workflows | The original 43 tests ran unchanged. New training on the original data matched all 96 legacy predictions and both holdout metrics. The pinned v1 snapshot also re-exported with identical bytes. |
| Leakage and preprocessing | [Tabular tests](../tests/test_tabular.py) perturb holdout values and categories, verify unchanged training statistics and coefficients, check unknown categories, repeated inputs, bound checks, missing markers and all-missing columns. |
| Regression | Compare all 320 numeric and mixed regression predictions with the fitted scikit-learn pipelines. Recompute MAE, RMSE and R² from independent formulas. A separate constant-holdout test checks JSON null. |
| Service and exports | [Integration tests](../tests/test_v2_services.py) cover nullable POST bodies, incorrect field types, unknown categories, forced string codes, command-line inspection, HTTP regression on loopback, CLI exports and scripts run with Forge imports blocked. |
| Performance and reproducibility | The [measurement record](../benchmarks/README.md) compares all four feature and task combinations and a SQLite cycle. Model digests match before and after the performance changes. |

## Verification environment

Windows, CPython 3.11.9, single-machine CPU execution. The wheel was installed with version constraints in a workspace virtual environment inheriting system dependencies, with a local FastAPI upgrade. There was no fresh download of the entire dependency set. The [test log](test-results.txt) records the installed release suite. The test client and loopback probes ran with local socket access enabled. The earlier release artifacts were retained separately.

## Fixture and experiment register

- **Legacy classification.** The [0.1.0 notes](v0.1.0-release.md) describe the 96-row retention fixture. The earlier test log remains [available](v0.1.0-tests.txt).
- **Mixed classification.** The 160-row churn fixture combines months, plan, tickets and region. Its formula gives more weight to tickets and plan. Every thirteenth plan and eleventh ticket count is missing, counting from row zero.
- **Regression.** The 160-row numeric housing fixture contains area, age and a synthetic price. The mixed fixture adds zone and style and blanks some ages and zones. Price starts at 24,000, adds 1,420 per area unit, subtracts 910 per age unit, then adds zone and style adjustments and bounded deterministic variation. It has no currency or real market interpretation.
- **Model comparison.** All release measurements use seed 42 and a quarter holdout. Refit, export, snapshot integrity and differential checks were performed without any external model API. The hyperparameters were fixed in advance.
- **Performance check.** The first benchmark identified file-read allocation overhead. A bounded reader and single preprocessing pass improved warm training speed while preserving artifact bytes on this machine. The original and final raw samples are retained.

## Remaining backlog

1. Validate clean installs across operating systems, Python versions and constrained-memory machines. Measure performance on larger datasets.
2. Provide group-aware and chronological splits, broader preprocessing policies and cross-validation with per-fold fitting.
3. Test concurrency, recovery and near-boundary predictions. Evaluate search and model-selection strategies against the fixed baselines.
4. Address multi-user authentication and storage isolation before exposing services beyond loopback. Require separate isolation before untrusted plugins.
5. Continue the broader roadmap through measured releases. No external deployment, hosted registry or distribution license is included.
