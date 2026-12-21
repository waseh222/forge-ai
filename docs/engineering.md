# Engineering notes

## Version 0.7.0 · Recommendation and ranking

**ADR 021 · One scorer, two candidate sets.** Following the [collaborative filtering overview](https://developers.google.com/machine-learning/recommendation/collaborative/basics), represent positive feedback as sparse user–item rows. Normalize each item vector by its Euclidean norm. For known users combine normalized vectors using their interaction weights divided by their total strength. The dot products against this profile give weighted mean [cosine similarities](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.pairwise.cosine_similarity.html). This avoids storing a quadratic similarity matrix. A restricted candidate list changes eligibility alone. Popularity offers an interpretable baseline for cold starts. The API holds a reusable index. SDK queries rebuild from the private snapshot so mutating the native index cannot affect saved predictions.

**ADR 022 · Split before building the index.** A timestamped log reserves the last ceil(n × test_size) rows and all ties at the first held-out timestamp. A log without time uses deterministic per-user sampling after sorting user and item IDs. Samples from each multi-item history number min(n−1, ceil(n × test_size)). Keep singleton users in training. A new user receives popularity scores. An item absent at fit time cannot be retrieved. Record both counts. Compare against the same held-out positives using binary [discounted gain](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.ndcg_score.html) divided by the ideal gain for all relevant items up to k. Resolve equal scores in serving order. A model comparison on this holdout needs independent confirmation if it informs a deployment decision.

**ADR 023 · Portable serving.** The existing ML adapter runs the read, fit and encode operations. Both recommendation and ranking use the same v7 data-only contract. Training uses existing ML prerequisites through the adapter. The scoring module and standalone ranking trainer use Python's standard library. Serving uses the existing API dependencies. No runtime dependency was added. A dense NumPy and scikit-learn calculation in the [experiment registry](../benchmarks/README.md) checks rankings independently.

## Version 0.6.0 · Forecasting

**ADR 018 · Preserve chronology.** The [series reader](../src/forgeai/forecasting.py) keeps every observation in file order. An explicit time column and one measured value define the input. Reject calendar gaps, duplicates and missing targets so each step has the same duration. Skip the tabular group splitter. The [backtest and forecast workflows](../examples/workflows.json) share the read and evaluation stages. Only training continues to final evaluation, full refit and publication.

**ADR 019 · Match the evaluation window to deployment.** Following [rolling-origin evaluation](https://otexts.com/fpp3/tscv.html), reserve one final horizon and use disjoint forecast blocks on the earlier rows. Every candidate trains on the same increasing prefixes. The independent reference uses [TimeSeriesSplit](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) with test_size equal to horizon. Score all leads together per fold. Select on mean fold error, evaluate the chosen rule once on the untouched final block and refit on the complete observed series. The final snapshot therefore has a later origin than the evaluation forecast.

**ADR 020 · Keep baselines visible.** Include [last-value, seasonal and drift rules](https://otexts.com/fpp3/simple-methods.html) alongside a lagged ridge model. Fit one StandardScaler and Ridge(alpha=1, solver="svd") per training window. Each design row has the preceding lag values in chronological order. Later predictions recurse on earlier output without seeing the true future. The compact serving state contains a baseline or the final lag window, feature scaling and linear coefficients. The SDK exposes the fitted sklearn pipeline for lagged ridge and a small baseline predictor for other rules. Forecast inference uses the standard library. The v6 loader checks report structure and winner arithmetic, timestamps, dimensions, finite state and horizon bounds.

**Limits.** Repeated choices based on holdout results contaminate the estimate. Fold scores are dependent because the training windows overlap. Recursive errors can accumulate, regime changes can invalidate all candidates and a periodic baseline needs a meaningful user-specified period. No probabilistic intervals, exogenous inputs, holiday calendars, grouped series or incremental updates are supplied.

## Version 0.5.0 · Learning from feature-only tables

**ADR 014 · Share the feature pipeline.** An explicit task selects the target-free branch of the CSV reader. The parser groups identical vectors before splitting. Repeated observations count in the fit and diagnostics. The [typed discovery workflow](../examples/workflows.json) reads a table, fits a fresh transformer and estimator, calculates diagnostics, builds a snapshot and commits a revision. The unsupervised estimator receives no target array. Training and the exported recipe use the same [implementation](../src/forgeai/unsupervised.py).

**ADR 015 · Choose models with an out-of-sample rule.** [K-Means](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html) uses ten starts and Lloyd iterations. Portable inference returns the closest centroid in the transformed Euclidean space. Exact distance ties favor the first centroid, and roundoff can affect points near boundaries. The [silhouette](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html) calculation samples up to 1,000 holdout rows to bound quadratic work. [PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) uses full SVD with a fixed component count. Projection subtracts the encoded training mean and applies the learned axes. Component signs and bases for tied singular values may vary across platforms. Wide inputs can make full SVD expensive.

**ADR 016 · Report an anomaly score with direction.** [Isolation Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.IsolationForest.html) uses 48 trees and at most 128 training observations per tree. No feature subsampling is applied across trees. Serialize split coordinates and corrected leaf path lengths. The positive score is two raised to the negative ratio of mean corrected path length to the expected path length for the training subsample. Use float32 inputs for tree routing. Flag scores above the negated fitted offset. The portable evaluator treats relative differences within 1e-15 of the threshold as ties. The holdout uses the estimator's own scores and strict threshold. Tiny numerical differences are possible at the cutoff.

**ADR 017 · Keep the model format data-only.** The v5 reader checks task and estimator consistency, dimensions, finite statistics, bounded options, PCA row norms, isolation tree topology, anomaly counts and score ranges. It cannot verify that a snapshot came from a trustworthy training run. Services and exports need no pickle or ML runtime for prediction. Keep previous supervised revision formats unchanged.

## Version 0.4.0 · Ensembles and feature importance

**ADR 011 · Opt into the larger comparison.** The existing two-family selection and its trial order remain reproducible. A separate five-family mode adds [Random Forest](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [Gradient Boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.GradientBoostingClassifier.html) and [voting](https://scikit-learn.org/stable/modules/ensemble.html). Average class probabilities or numeric predictions with equal weight. This keeps the decision rule inspectable and needs no extra fitted combiner. Probability calibration is unmeasured. Search varies forest size or boosting stage count while holding depth and learning rate fixed. Count the combined trees before fitting and reject a configuration above 512 trees. The earlier split, preprocessing and trial rules still apply.

**ADR 012 · Serve with standard-library prediction.** A v4 forest records the fitted leaf distributions or values. A booster records its initial raw score, learning rate and ordered groups of regression trees. The evaluator adds stage outputs before applying sigmoid or softmax for classification. It averages member probabilities before taking the first maximum in class order. Validation checks depth, topology, output width, stage count, forest size, the search report and importance metadata. Native retraining uses the original recipe. See the [differential tests](../tests/test_ensembles.py) and [standalone service tests](../tests/test_ensemble_services.py).

**ADR 013 · Report scores by input column.** Aggregate encoded levels to their source field. Persist normalized impurity shares or absolute coefficient magnitudes in new snapshots so a service can answer without a dataset. Combining members gives a descriptive average of their importances. It cannot quantify interactions or identify causal effects. The [forest example](https://scikit-learn.org/stable/auto_examples/ensemble/plot_forest_importances.html) illustrates cardinality bias. Offer [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html) separately on the unchanged holdout. Shuffling the input before transformation preserves valid one-hot patterns. Selection never calls this analysis. The returned means are in metric units and do not include uncertainty intervals.

## Version 0.3.0 · Cross-validation and bounded search

**ADR 008 · Protect the final evaluation.** Retain the outer split from version 0.2.0. Use shuffled KFold on distinct development vectors for regression and StratifiedKFold on distinct vectors per class for classification. Expand groups to restore repeated observations. Every development row receives exactly one validation assignment. Fold means have equal weight even when repeated observations create unequal sizes. This follows the separation of model selection and final evaluation in [scikit-learn's cross-validation guide](https://scikit-learn.org/stable/modules/cross_validation.html). We use one fixed outer holdout. For an assessment of the selection procedure across multiple outer samples, [nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) is a future option.

**ADR 009 · Keep trial costs inspectable.** Every candidate sees the same validation inputs. Each fold fits a fresh transformer and reuses its output across candidate models. A future search over preprocessing parameters would require separate fits for each preprocessing configuration. Search stops on any failed fold before publishing a revision. See the read-only and refitting graphs in [workflows.json](../examples/workflows.json).

The [grid-search guide](https://scikit-learn.org/stable/modules/grid_search.html) informed the parameter grids. We use GridSearchCV as a benchmark reference. Runtime selection uses an explicit loop to share a fold transform without persistent caching. The standard deviation describes the dispersion of fold scores. It is not a confidence interval.

**ADR 010 · Keep tree inference portable.** A [classification tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html) or [regression tree](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeRegressor.html) provides a nonlinear comparison with bounded depth. Version 3 stores fitted thresholds, feature indices, child indices and leaf outputs. Inference casts the transformed row to float32 before branching. The loader validates depth, reachability, indices, leaf types and report arithmetic. The training data and independent reruns are still needed to substantiate reported scores.

Ordinary training uses the unchanged v2 model format. CV-enabled training uses v3 even for a linear winner so the report is bound to the saved model. A read-only run returns a report without publishing. Service exports copy validated model bytes. Trainer exports include the normalized search options and repeat the comparison. No new runtime dependency was added.

## Version 0.2.0 · Tabular extension

**ADR 005 · Explicit task and train-only feature handling.** Classification remains the default to preserve string class predictions, including integer-coded labels. Regression requires an explicit task. A heuristic based on the number of unique targets would be ambiguous for small datasets. The graph still has five training steps. The table carries the task and requested categorical columns. The version 2 adapters accept the new linear snapshot.

The [scikit-learn mixed-type example](https://scikit-learn.org/stable/auto_examples/compose/plot_column_transformer_mixed_types.html) motivates separate numeric and categorical branches in a ColumnTransformer. A thin transformer retains list inputs, records column order and learns the schema after splitting. Numeric columns use [median imputation](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html) and scaling. Categories use the most frequent observed training value and [one-hot encoding](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.OneHotEncoder.html) with unknown levels ignored. Dense arrays keep the data-only export straightforward. Limits on width and cells bound expansion. High-cardinality text requires a different strategy.

**ADR 006 · Regression and inference.** A [ridge estimator](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) with alpha 1 and the LSQR solver supports a linear predictor even with correlated or redundant one-hot columns. This is a fixed baseline. No hyperparameter search is performed. The service returns the linear score as a number. A constant holdout makes [R²](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.r2_score.html) undefined, so the report uses JSON null. The original classifier continues to return a string.

**ADR 007 · Data-only snapshot compatibility.** The v2 JSON document records task, explicit categorical overrides, learned fills, levels, means, scales, coefficients, intercepts and evaluation. It orders transformed columns as numeric values followed by categorical blocks in original feature order, regardless of serialized key order. The loader checks these dimensions against model weights. Version 1 classifiers retain the original numeric-only inference contract. The legacy fixture is the byte-identical synthetic snapshot from the prior local demo. The service export can copy it without conversion.

NumPy 2.4.6 is now an explicit ML dependency. Its installed metadata declares BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0. It was already present through scikit-learn. The serving path still requires no numerical training stack. See [benchmarks](../benchmarks/README.md) and [acceptance tests](release.md).

## Scope and research ledger • 2026-12-19

The question for this milestone was whether a single small Python interface could take a local numeric CSV through holdout evaluation, make the same model available to a separate service process, and leave developers with runnable native source.

| Existing work | What we reused or learned | Gap tested here |
|---|---|---|
| [Pedregosa et al., JMLR 2011](https://www.jmlr.org/papers/v12/pedregosa11a.html) and [scikit-learn pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) | Use the estimator API and fit a pipeline after splitting | Carry field order, scaling parameters and split provenance from training into a separately started service |
| [FastAPI SQL tutorial](https://fastapi.tiangolo.com/tutorial/sql-databases/) and [SQLite interface](https://docs.python.org/3/library/sqlite3.html) | Use typed HTTP bodies, transactions and bound values | Declare repeated resource routes without hand-maintaining SQL per resource |
| [BentoML service guide](https://docs.bentoml.com/en/latest/get-started/hello-world.html) | Typed inference services already exist | Test whether a local classifier and ordinary CRUD can share a small service, then leave the framework together |
| [MLflow Models](https://mlflow.org/docs/latest/ml/model/) | Model formats, signatures and environments are established ideas | Evaluate a deliberately narrow snapshot readable by Python without an experiment server |
| [Model persistence trade-offs](https://scikit-learn.org/stable/model_persistence.html) | Loading executable Python objects crosses a trust boundary | Preserve a supported classifier's inference behavior without loading a serialized estimator |

These gaps concern integration work for this specific application. The review did not establish that other frameworks lack these capabilities. No novelty, competitive speed advantage or cross-framework compatibility is claimed.

## Decisions

**ADR 001 · Modular Python package.** A separate trainer service, database server and registry would each add a local installation and failure point. One process trains, a second can read a revision, and ordinary files coordinate the two. SQLite serializes writes. Revisit service boundaries if concurrency or separate trust domains become requirements.

**ADR 002 · Small typed operation graph.** A fixed sequence would be shorter. A general compiler would require additional contracts before the first app could run. The selected graph represents producer IDs, ordered named input types, output types, permissions and adapter versions. A topological pass rejects cycles, missing inputs and incompatible edges before execution. Adapter loading occurs only after permission checks. Traces contain step IDs, success and elapsed time. The graph checks declared types. Python values still need validation at their boundaries.

```text
CSV → table → standardized logistic pipeline → held-out metrics
       └──────────────┴────────────────────────────┴→ JSON → revision
                                                               ↓
SQLite → projects router ───────────────────────────────→ FastAPI ← snapshot
```

See [the machine-readable plans](../examples/workflows.json). Use `model.workflow.describe(model.runtime.registry)` and `model.runtime.trace` to inspect a run. Plans describe topology. They do not contain file paths, credentials, Python code or all runtime settings.

**ADR 003 · Data-only model.** A generic persistence system could handle more models. Exporting only the scaler and linear classifier parameters keeps serving independent of NumPy and scikit-learn. For a binary model a positive decision selects the second label. Multiclass selection takes the first highest score. Floating-point accumulation can change decisions arbitrarily close to a boundary. Differential tests cover the included binary and multiclass samples. A digest protects comparison to known bytes. It does not authenticate the author.

**ADR 004 · Export the tested source.** Standalone projects copy the same native recipe modules as the installed package, with small launch scripts and JSON configuration. They contain no dynamic evaluation of model contents. Native edits after export belong to the developer. Export always requires a new directory.

## Adapter extension

Only developers running trusted Python can register adapters. Each operation receives a context followed by the outputs of its named predecessors. The namespace selects the exact backend. There is no implicit fallback or auto-discovery.

```python
from forgeai.engine import Adapter, Operation, Registry, Runtime, Step, Workflow

registry = Registry()
registry.register(Adapter(
    name="demo", version="1",
    operations=(Operation("size", (), "integer"),),
    dependencies=(), resources="CPU, constant space",
    limits="Context must support len()",
    loader=lambda: {"size": lambda context: len(context)},
), trusted=True)
plan = Workflow((Step("rows", "demo.size"),))
print(Runtime(registry).run(plan, [10, 20, 30]))
```

Adapters can declare version bounds through Python requirement strings and request specific permissions on operations. Grant only reviewed capabilities when constructing Runtime. Registration and loading run in-process. New backends can use the graph API directly. The convenience builders select the built-in adapters.

## Dependency inventory

Versions and license expressions were checked against installed distribution metadata. The direct versions below ran in the verification environment. The package defines supported bounds in [pyproject.toml](../pyproject.toml). The tested [Windows constraints](../requirements-windows-py311.txt) include transitive dependencies.

| Role | Version tested | License declared |
|---|---|---|
| Core | packaging 26.2 | Apache-2.0 OR BSD-2-Clause |
| Training | scikit-learn 1.9.0, threadpoolctl 3.6.0 | BSD-3-Clause |
| Web validation | FastAPI 0.168.3, Pydantic 2.13.4 | MIT |
| ASGI and tests | Starlette 1.6.0, Uvicorn 0.52.4, httpx2 2.16.0 | BSD-3-Clause |
| Development | pytest 9.1.1, psutil 7.2.2 | MIT, BSD-3-Clause |
| Storage | Python sqlite3 with SQLite 3.45.1 | Standard library binding and SQLite runtime |

The preinstalled FastAPI 0.162.0 was excluded after reviewing the [upstream advisory](https://github.com/fastapi/fastapi/security/advisories/GHSA-f56c-v883-vx8r). The patched version was installed only into the verification environment. Active upstream documentation, release metadata and local import checks support this selection. No exhaustive audit of transitive dependencies, future releases or redistribution obligations was performed.
