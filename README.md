# Forge AI ∞ • 0.7.0

Forecast a time series, train a tabular model from a local CSV, build a SQLite API, or mount the saved model and persistent resources in one FastAPI service. The training and service recipes both export to editable Python that runs independently of Forge.

Version 0.7.0 adds personalized item recommendations and candidate ranking to the SDK, CLI, HTTP API and local playground. Forge targets Python 3.11+ and was tested on Windows with Python 3.11.9. Use synthetic or non-sensitive data on a trusted single-user machine. [Review local access and storage](SECURITY.md) before starting the server.

## Install from PyPI

Use a fresh Python 3.11+ virtual environment.

```sh
python -m pip install "forgeai-local[ml,api]==0.7.0"
forge doctor
```

## Recommend and rank items

Try `python examples/recommend.py` from this repository. It reads [interactions.csv](examples/interactions.csv), prints ranked lists and opens the playground. Enter `u1` and try `orbit`, `lunar` and `fern` on separate lines.

```python
from forgeai import ML

catalog = ML("examples/interactions.csv", task="recommendation", name="catalog")
catalog.train(k=3)
print(catalog.recommend("u1"))
print(catalog.rank("u1", ["fern", "orbit", "lunar"], k=2))
print(catalog.recommend("new-user"))
print(catalog.evaluate())
catalog.create_site()
```

Both `task="recommendation"` and `task="ranking"` fit the same item scorer. Use `recommend` for the full catalog and `rank` to restrict eligible items. Supply distinct known item IDs. Both methods return up to k dictionaries containing `item_id` and `score`. Set `include_seen=True` to retain items already in the user's history. A fully filtered list returns `[]`. The default k is 10 and the maximum is 100.

**Input.** Supply one positive interaction per unique user–item pair. The UTF-8 CSV must contain exactly the configured columns. IDs are printable strings of 1–128 characters without surrounding whitespace. Preserve leading zeroes. Use pseudonyms and keep saved histories private. An optional target is a positive strength from 0.000001 to 1000000. Omit it for unit weights. Larger weights indicate stronger positive feedback. For custom columns use

```python
catalog = ML("events.csv", task="ranking", user_column="customer", item_column="product",
             target="strength", time_column="when").train(model="item_cosine", k=5)
```

**Scores.** The default score is the weighted mean cosine similarity between a candidate and the user's past items. A new user gets the fraction of training users who interacted with each item. Use `model="popularity"` for that baseline for everyone. Scores are rounded to 12 decimals, then ties favor more users and finally ascending item ID. Scores can be zero and do not estimate purchase probability.

**Evaluation.** Supply ISO dates or whole-second timestamps in one consistent format with an optional trailing Z. A global chronological cutoff keeps ties together in the holdout. Without timestamps the seeded split holds out a fraction per user and retains at least one interaction per user. Singletons stay in training. Only earlier training items are candidates during temporal evaluation. Unseen items count as misses. After evaluation, serving uses all interactions. Precision divides by k even for short lists. Recall, hit rate and normalized discounted cumulative gain (NDCG) use binary relevance and macro-average over evaluated users. Catalog coverage measures the fraction of training items recommended. See [evaluation and timings](benchmarks/README.md).

```sh
forge train examples/interactions.csv --task recommendation --name catalog --k 3
forge recommend --model catalog --user u1 --k 2
forge rank --model catalog --user u1 --candidate orbit --candidate fern
forge site --model catalog
```

The HTTP API accepts `POST /recommend` with `{"user_id":"u1","k":3}`. Add `"candidates":["orbit","fern"]` for `POST /rank`. Both accept `include_seen` and return `items` and `cold_start`. Use `/schema` for column names, counts and defaults. Use the usual revision, CRUD, trainer and service export options. Each v7 snapshot holds at most 12,000 pairs, 2,000 users, 1,000 items and 100 items per user within the existing 4 MiB artifact cap. Use fixed models for this task. General learning-to-rank, negative feedback, repeated events, CV and tuning for interaction data are outside this release.

## Try the local model playground

After installation, run the bundled demo from the repository root.

```sh
python examples/site.py
```

The demo trains on the bundled hourly series and opens the site at `http://127.0.0.1:8000`. To test your own Forge model, add one call after training.

```python
from forgeai import ML

model = ML("examples/churn.csv", "label", name="customer_churn").train(model="ensemble")
model.create_site()
```

Keep the process running as you test. Ctrl+C stops it. Pass `open_browser=False` to print the URL without opening a tab. Use `port=0` for an automatically assigned port. In a notebook, keep the handle and close it when finished.

```python
site = model.create_site(port=0, block=False)
print(site.url)
# In a later cell
site.close()
```

To open a saved model from the same working directory, run `forge site --model customer_churn`. Add `--revision DIGEST` to select an older fit. The site stays on that revision until you restart it. The CLI uses the saved snapshot alone, so feature importance appears only when the snapshot includes it.

The page runs one example on load. Edit the generated fields and press Ctrl+Enter to predict, assign a cluster, inspect PCA coordinates or check an anomaly score. For forecasts, choose a horizon and inspect the chart with the arrow keys or switch to the table. Model details shows the recorded evaluation and any model comparison. Feature importance describes the fitted model across inputs.

Run history keeps up to 50 results in tab memory. Restore a run to reuse its inputs. Reloading the tab clears previous runs. **View code** reproduces the displayed result against the running server. **Export** saves a run as JSON or a forecast as CSV. The site includes all browser assets and requires no external service. Review [local access and model metadata](SECURITY.md) before using sensitive data.

## Run from source

Open PowerShell in this directory. Create a fresh environment so another project providing the `forgeai` import cannot shadow this package. The first installation requires a package index or a suitable local wheel cache. Running the examples afterward needs no provider key or network service.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -c requirements-windows-py311.txt ".[ml,api,dev]"
& $py -m forgeai doctor
& $py -m pytest -q
& $py -m forgeai train examples/dataset.csv --target label
& $py -m forgeai test --crud projects --model trained_model
& $py -m forgeai serve --name ProjectManager --crud projects --model trained_model
```

The constraints capture the tested Windows Python 3.11 environment. Omit `-c requirements-windows-py311.txt` to resolve compatible versions on another platform. To install the companion wheel instead, replace `".[ml,api,dev]"` with `"..\forgeai_local-0.7.0-py3-none-any.whl[ml,api,dev]"` if the wheel is next to this directory. The `ml` and `api` extras can be installed independently. The `dev` extra supplies pytest and psutil.

With the service running, open another PowerShell window.

```powershell
$base = "http://127.0.0.1:8000"
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/projects" -Method Post -ContentType application/json -Body '{"name":"Launch","description":"Prepare first release"}'
Invoke-RestMethod "$base/projects"
Invoke-RestMethod "$base/schema"
Invoke-RestMethod "$base/predict" -Method Post -ContentType application/json -Body '{"features":{"sessions":2,"days_idle":25,"tickets":3}}'
```

Stop with Ctrl+C. Restart the same service from the same directory to retrieve saved projects. Use `/openapi.json` for the complete route contract. No browser assets are fetched.

## Forecast the next observations

Use a two-column CSV with a timestamp and a numeric target, like [hourly.csv](examples/hourly.csv). The example below compares four models on three 24-hour windows, reserves the last day to check accuracy and forecasts the next six hours.

```python
from forgeai import ML

series = ML("examples/hourly.csv", target="value", task="forecasting",
            time_column="time", name="demand")
series.train(horizon=24, season_length=24, lags=24)
print(series.selection["best_model"])
print(series.evaluate())
print(series.forecast(6))
```

Each point has a `timestamp` and a numeric `prediction`. Call `forecast()` for the full horizon or pass any whole number of steps from one through that horizon. Repeated calls use the same last observation. Retrain on an updated CSV to advance the forecast origin.

| Model | Rule |
|---|---|
| `naive` | Repeat the most recent value. |
| `drift` | Extend the average change per observation since the first row. |
| `seasonal_naive` | Repeat the most recent cycle. Supply `season_length` in observations. |
| `lag_ridge` | Predict from the previous `lags` observations with standardized ridge regression. Each later step uses earlier predictions. |
| `auto` (default) | Compare the above in order, including seasonal only if a cycle length is set. The earliest candidate wins exact ties. |

**Prepare the CSV.** Use UTF-8 with two distinct headers and up to 100,000 rows within the configured byte limit. Supply strictly increasing, equally spaced dates (`YYYY-MM-DD`) or timestamps (`YYYY-MM-DDTHH:MM:SS`, optionally ending in `Z` for UTC). Use one format throughout. Fix duplicates, gaps and missing values before training. The reader rejects extra columns, irregular calendars and non-finite values. It never sorts or interpolates. Targets must be within ±1e50.

**Choose a horizon.** Use 1–365 steps (default 1), 2–10 folds (default 3), 1–128 lags (default 7), and an optional cycle of 2–10,000 steps. The initial training window has total rows minus `(cv + 1) * horizon`. It must contain at least two observations, at least `lags + 2` for ridge and a complete cycle for the seasonal model. Ridge is limited to four million lag cells. Forecasting uses chronological windows in place of the tabular random split. It supports MAE or RMSE scoring and fixed candidates. It does not use tabular grids or feature importance.

**Interpret the metrics.** Use `series.cross_validate(horizon=24, season_length=24, lags=24)` for a read-only backtest. Each fold adds another horizon of history and predicts the entire next window from that origin. Selection minimizes the mean fold RMSE or MAE. The final horizon stays out of selection. `evaluate()` reports errors on that horizon and the same-origin last-value baseline. Lower is better. `train_rows` counts pre-holdout rows and `refit_rows` includes the full history used for future predictions. Forecasts are point estimates. A single holdout cannot establish future accuracy.

### CLI and local service

```powershell
& $py -m forgeai cross-validate examples/hourly.csv --task forecasting --target value --time-column time --horizon 24 --season-length 24 --lags 24
& $py -m forgeai train examples/hourly.csv --task forecasting --target value --time-column time --name demand --horizon 24 --season-length 24 --lags 24 --export native-forecast-training
& $py -m forgeai inspect --model demand
& $py -m forgeai forecast --model demand --steps 6
& $py -m forgeai test --model demand --crud projects
& $py -m forgeai export native-forecast-service --model demand --crud projects
& $py -m forgeai serve --model demand --port 8002
```

From another terminal, call the model's forecast route. An empty JSON object requests the full horizon.

```powershell
Invoke-RestMethod "http://127.0.0.1:8002/schema"
Invoke-RestMethod "http://127.0.0.1:8002/forecast" -Method Post -ContentType application/json -Body '{"steps":6}' | ConvertTo-Json
```

Forecast snapshots include recent observed values. Protect the model and exports. See the [runnable example](examples/forecast.py), [benchmarks](benchmarks/README.md) and [release checks](docs/release.md).

## Learn from an unlabeled CSV

Use a CSV containing **only input features**. Remove outcomes, identifiers and any benchmark labels first. Every column participates in the fit. Set `task` explicitly and omit `target`. The following example starts at the repository root.

```python
from forgeai import ML

csv = "examples/sensors-mixed.csv"
row = {"level": 15, "load": None, "heat": 72, "vibration": 7, "mode": "idle"}

groups = ML(csv, task="clustering", name="groups").train(n_clusters=3)
axes = ML(csv, task="dimensionality_reduction", name="axes").train(n_components=2)
alerts = ML(csv, task="anomaly_detection", name="alerts").train(contamination=0.05)

print(groups.predict(row))
print(axes.transform(row))
print(alerts.predict(row))
print(alerts.evaluate())
```

| Task | Model | Parameter and default | Result of predict |
|---|---|---|---|
| `clustering` | `kmeans` | `n_clusters=3`, integer 2–64 | Zero-based cluster ID. IDs can change after retraining. |
| `dimensionality_reduction` | `pca` | `n_components=2`, integer 1–64 | Ordered list of coordinates, also available via `transform` |
| `anomaly_detection` | `isolation_forest` | `contamination=0.05`, greater than zero and at most 0.5 | Object with `score` and `is_anomaly`. Higher scores indicate more unusual rows. |

The same options work in the CLI. A task selects its estimator automatically. An explicit `--model` must match the task.

```powershell
& $py -m forgeai train examples/sensors-mixed.csv --task clustering --n-clusters 3 --name groups
& $py -m forgeai train examples/sensors-mixed.csv --task dimensionality_reduction --n-components 2 --name axes
& $py -m forgeai train examples/sensors-mixed.csv --task anomaly_detection --contamination 0.05 --name alerts --export native-alerts-trainer
& $py -m forgeai inspect --model alerts
& $py -m forgeai test --model alerts --crud projects
& $py -m forgeai export native-alerts-server --model alerts --crud projects
& $py -m forgeai serve --model alerts --port 8001
```

In another PowerShell window, inspect the decision threshold and score a new observation.

```powershell
Invoke-RestMethod "http://127.0.0.1:8001/schema"
Invoke-RestMethod "http://127.0.0.1:8001/predict" -Method Post -ContentType application/json -Body '{"features":{"level":15,"load":null,"heat":72,"vibration":7,"mode":"idle"}}'
```

### Interpret evaluate()

- **K-Means** reports training inertia and held-out mean squared distance to the nearest centroid. The silhouette score measures separation on up to 1,000 seeded holdout rows. It is null when the sample has fewer than two labels or one label per row. Use at most as many clusters as distinct encoded training rows.
- **PCA** reports the fraction of training variance retained and mean squared reconstruction error per encoded holdout cell. Inspect individual variance ratios with `forge inspect`. Components cannot exceed encoded width or the training row count minus one. Constant or redundant features can yield near-zero variance along later axes.
- **Isolation Forest** reports the holdout count, fraction flagged and mean anomaly score. The score equals the negative of scikit-learn's score_samples. Use `alerts.anomaly_score(row)` for the number alone. The threshold comes from the training distribution. Ties stay unflagged. Scores are not probabilities and the flag rate cannot establish accuracy. Investigate unusual rows before acting.

Each task requires at least four distinct rows. Identical inputs stay together during the seeded split. Scaling, imputation and one-hot encoding use training rows only. Encoded features determine distances, so review the effects of highly correlated features, identifiers and rare categories. The holdout assumes independent observations. Use supervised tasks for cross-validation, automatic model selection and feature importance. [Run the example](examples/unsupervised.py) or [review the benchmarks](benchmarks/README.md).

## Train an ensemble and inspect feature importance

```python
from forgeai import ML

device = ML("examples/devices.csv", "state", name="voter").train(model="ensemble", cv=3)
print(device.evaluate())
print(device.feature_importance())
print(device.feature_importance("permutation", repeats=5))
print(device.predict({"speed": 41, "pressure": 25, "mode": "quiet"}))
```

| Model | What it fits |
|---|---|
| `random_forest` | A forest of bootstrap trees with maximum depth 5 |
| `gradient_boosting` | Sequential depth-3 trees with learning rate 0.1 |
| `ensemble` | Both estimators with equal weights. Classification averages class probabilities before choosing the label. Regression averages predictions. |
| `auto_ensemble` | Compares linear, tree, forest, boosting and voting in that order by cross-validation |

All four choices work with `train` and `cross_validate`. Each forest uses 24 trees and each booster uses 24 stages by default. Tuning tries 24, 12 and 48 in order for each new family. Override counts with a grid such as `grid={"random_forest": [8, 16]}` when using `model="random_forest"`. Use integers from 1 to 64. Voting applies the same count to both members. Multiclass boosting uses one tree per class per stage. Each ensemble fit is capped at 512 trees and a saved snapshot must fit in 4 MiB.

```powershell
& $py -m forgeai train examples/churn.csv --target label --name forest --model random_forest --cv 3
& $py -m forgeai inspect --model forest
& $py -m forgeai train examples/housing.csv --target price --task regression --name boosted --model gradient_boosting
& $py -m forgeai cross-validate examples/devices.csv --target state --model auto_ensemble --tune --max-trials 10
```

**Read the rankings.** The default method sums one-hot contributions back into each CSV column and normalizes the result to sum to one when there is signal. Trees use impurity decrease, voting averages the two members' scores and linear models use mean absolute coefficients. Inspect `device.importance_report` for the method and values. Training prints this report in CLI JSON. For v4 snapshots the report is also available via `inspect` and `GET /schema/importance` on both local and exported servers.

**Check the ranking on unseen rows.** Permutation importance shuffles each original column on the reserved holdout and returns the mean loss of macro F1 or increase in RMSE, even if search used another metric. This optional SDK call needs the unchanged input CSV and a live fit. Use 1–20 repeats. Negative scores are possible. Impurity rankings can favor high-cardinality inputs, and correlated features can mask each other in permutation results. Neither measure establishes causality. Using these results to change the model calls for a new independent test set.

[Five-family search example](examples/ensembles.py) · [Regression importance example](examples/importance.py) · [Measured comparisons](benchmarks/README.md)

## Compare and tune models

Ordinary `train()` still fits once. To choose between model families, pass `model="auto"`. The following example scores six candidates in three folds, refits the winner on the entire development set and evaluates once on the reserved holdout.

```python
from forgeai import ML

model = ML("examples/devices.csv", target="state", name="device")
model.train(cv=3, model="auto", tune=True, max_trials=6)
print(model.selection["best_model"], model.selection["best_params"])
print(model.evaluate())
```

To see fold scores without publishing a model or scoring the holdout, run `model.cross_validate(cv=5)`. This call compares the default estimator unless given search options. It returns a report and leaves any existing trained model unchanged. To compare only the two default family settings, use `model.cross_validate(cv=3, model="auto")`.

The CLI offers the same controls. These commands train under a separate name so your original trained_model remains current.

```powershell
& $py -m forgeai cross-validate examples/devices.csv --target state --cv 5
& $py -m forgeai train examples/devices.csv --target state --name device --model auto --tune --cv 3 --max-trials 6
& $py -m forgeai inspect --model device
& $py -m forgeai test --model device --crud projects
& $py -m forgeai export native-device --model device --crud projects
```

### Customize the search

```python
from forgeai import ML

housing = ML("examples/housing.csv", target="price", task="regression", name="selected")
housing.train(cv=4, model="auto", scoring="mae",
              grid={"ridge": [0.1, 1, 10], "tree": [3, 6, 9]})
print(housing.selection["trials"])
print(housing.evaluate())
```

| Task | Linear family and tuning order | Tree tuning order | Scoring |
|---|---|---|---|
| Classification | logistic, C = 1, 0.1, 10 | max_depth = 4, 2, 8 | Maximize macro_f1 by default or accuracy |
| Regression | ridge, alpha = 1, 0.1, 10 | max_depth = 4, 2, 8 | Minimize rmse by default or mae |

- Select a single family with `model="logistic"`, `"ridge"` or `"tree"`. The default family is the task's linear model. Tuning is optional. A custom grid enables tuning and sets parameter lists for named families. An omitted family in an automatic search uses the built-in tuning list. The CLI accepts the same object as JSON in `--grid`.
- CV defaults to 3 folds during search and accepts 2–10. Classification requires at least that many distinct feature vectors per class **after** holding out the test set. Regression needs at least two distinct vectors left for training in each fold. If a fold lacks usable observations for a feature, fix the input data or change the split.
- The default trial cap is 6, maximum 12. Use at least 2 trials for `auto` or 5 for `auto_ensemble`. Search cycles through the selected families until it reaches the cap or exhausts the grid. With five families, use 10 trials to compare two settings per family. Each list accepts 1–12 distinct values. Use 1e-6 through 1e6 for C or alpha and integer depths 1 through 10. Maximum cost is 120 CV estimator fits plus one final refit for training. A trial cap does not limit elapsed time.
- The report records every candidate, fold scores, unweighted mean, population standard deviation, validation row counts and winner. Exact ties favor the first candidate. `best_score` is the winning mean CV score. Use `evaluate()` for separate final holdout metrics. A winning CV score can be optimistic, especially after multiple comparisons. Avoid repeatedly selecting models based on the holdout.
- Each fold fits imputation, scaling and one-hot levels only on its training rows. Duplicate vectors stay together. The splitter assumes independent groups and is unsuitable for time-ordered data or related entities with differing features.
- In training commands `--model` names an estimator family and `--name` names the stored model. In inspect, serve, test and export, `--model` selects that stored name. Use a fresh export directory each time.

[Selection example](examples/selection.py) · [Custom regression grid](examples/tuning.py) · [Results and costs](benchmarks/README.md)

## Regression and mixed inputs

Classification remains the default. Set `task="regression"` for a continuous target. Choose a model name to keep a separate current revision for each application.

```python
from forgeai import ML

housing = ML("examples/housing.csv", target="price",
             task="regression", name="housing").train()
print(housing.evaluate())
print(housing.predict({"area": 115, "zone": "North", "age": None, "style": "loft"}))
```

The same model works through the CLI and local HTTP API.

```powershell
& $py -m forgeai train examples/housing.csv --target price --task regression --name housing
& $py -m forgeai inspect --model housing
& $py -m forgeai test --model housing --crud projects
& $py -m forgeai serve --model housing --port 8001
```

In another terminal run

```powershell
Invoke-RestMethod "http://127.0.0.1:8001/schema"
Invoke-RestMethod "http://127.0.0.1:8001/predict" -Method Post -ContentType application/json -Body '{"features":{"area":115,"zone":"North","age":null,"style":"loft"}}'
```

The regression response contains a numeric `prediction`. Evaluation returns MAE and RMSE in target units plus R². A constant test target makes R² undefined, reported as `None` or JSON `null`. A constant training target stops the fit. The synthetic prices are arbitrary units.

### Feature rules

- Training infers numeric and text columns from training rows. Force numeric codes such as `"001"` to remain text with `categorical=["postal_code"]` or repeat `--categorical COLUMN` on the CLI. Explicitly declare columns mixing numeric and text codes. Whitespace around CSV values is trimmed.
- Empty CSV fields and the case-insensitive markers `?`, `NA`, `N/A`, `NaN`, `null` indicate missing values. These tokens are reserved. Missing targets and features entirely absent from training fail with an error.
- A training median fills each missing number before scaling. A training mode fills each missing category before one-hot encoding. Unknown categories set all indicators for that field to zero.
- Always supply every feature name. Use Python `None` or JSON `null` for missing feature values. Use strings for categories and finite numbers for numeric values. GET /schema reports the task, feature names, category columns, null support and class labels. The native pipeline takes rows in CSV feature order with missing entries represented by `None`.
- Ordinary training still writes `forge-linear-v2` snapshots. Original CV and `auto` choices retain `forge-tabular-v3`. The four ensemble model choices write `forge-tabular-v4`, including when `auto_ensemble` selects linear or tree. Unsupervised fits write `forge-tabular-v5`. Forecasts use `forge-forecast-v6`. Recommendation and ranking write `forge-recommend-v7`. Version 0.7.0 reads v1 through v7. Older versions cannot read v6. Version 0.1.0 snapshots still load, serve and export with their original numeric-only inputs. They lack imputation statistics. Retraining makes a new revision. The original remains available by digest. Version 0.1.0 cannot load v2 snapshots.

See [mixed classification](examples/mixed.py) and [regression with a project API](examples/regression.py).

## Original three Python workflows

Run these snippets from the repository root in the same environment. The individual scripts in [examples](examples/) instead use that directory as their working directory. Run one server at a time on port 8000.

### A · Train and export

```python
from forgeai import ML

model = ML("examples/dataset.csv", target="label")
model.train()
print(model.evaluate())
model.export_code("sklearn")
```

The 96 synthetic observations have three numeric features and string labels. The supplied run used 72 training rows and 24 holdout rows. Accuracy and macro F1 both measured 0.9167. These scores characterize the fixture only. Inspect the scikit-learn pipeline via `model.native`. Inspect the most recent execution via `model.runtime.trace`.

### B · Store projects

```python
from forgeai import API

api = API("ProjectManager")
api.crud("projects")
api.run()
```

The collection accepts `name` (1–160 characters) and optional `description` (up to 4,000). POST creates, GET lists with limit and offset, GET /projects/{id} reads, PUT replaces and DELETE removes. Each collection uses the same schema. Database files live at `.forge/databases/<app>.sqlite3`.

### C · Serve the trained model

```python
from forgeai import Forge

app = Forge.project("PredictionAPI")
app.model("trained_model")
app.api()
print(app.test())
app.run()
```

To include CRUD on the same server, add `app.crud("projects")` before `app.api()`. Use `app.native` for the FastAPI instance and `app.export_code()` for the standalone server. Tests rebuild declared routes against disposable storage. Custom edits to the native object are outside testing and export.

## CLI and export

The installed `forge` command and `python -m forgeai` are equivalent. Non-server successes emit JSON. Exit 1 from doctor indicates missing or incompatible optional dependencies. Input errors return 2. Set a common state directory with `forge --root path COMMAND`.

```powershell
& $py -m forgeai inspect
& $py -m forgeai train examples/dataset.csv --target label --export native-ml
& $py native-ml/test_train.py examples/dataset.csv
& $py -m forgeai export native-api --model trained_model --crud projects
& $py native-api/test_api.py
& $py native-api/main.py
```

Exports require a new directory. Training exports contain a recipe and expected metrics, leaving the input CSV in place. Server exports include a snapshot of the chosen model when applicable. They start with independent storage. Each export has dependency pins, JSON configuration, a test script and a README. Preserve CSV bytes to reproduce the dataset digest.

## Configuration and model revisions

```python
from forgeai import Forge, Settings, ML

policy = Forge.config(mode="local", max_ram="6GB", max_workers=2, api_budget=0,
                      prefer_local=True, reproducible=True, auto_download=False,
                      require_approval=True)
custom = Settings(root="project-state", seed=7, test_size=0.2)
experiment = ML("examples/dataset.csv", "label", settings=custom, name="churn").train()
print(experiment.revision)
```

Builders snapshot context-local defaults. Paths resolve when settings are created. `max_workers` caps native numerical thread pools during fitting. `max_ram` sets a conservative CSV byte admission threshold, with no OS memory guarantee. Only the stated local policy values are accepted. File operations requested through the SDK execute immediately.

Training measures holdout scores, saves a revision under `.forge/models/<name>/<sha256>.json`, then atomically updates `current`. The default name is `trained_model`. Keep the revision string to reproduce an earlier deployment with `app.model("trained_model", revision=digest)` or `forge serve --model trained_model --revision DIGEST`. Rebuild the application to adopt new weights. Calling `evaluate()` returns a copy of the scores from the most recent successful fit.

## Limits and evidence

- Use UTF-8 CSV with distinct printable headers and 1–256 features. The reader accepts up to 100,000 rows, 2 million input cells and at most 32 MiB. Each categorical column supports up to 256 training values. Dense output is bounded to 2,048 columns and 4 million cells per batch.
- Default classification uses logistic regression with 2–64 string classes and at least two distinct feature vectors per class. Each side of the split has at least one group per class. Default regression uses ridge with at least four distinct vectors and at least two groups on each side. Identical vectors stay together, including repeated regression observations. Conflicting class labels and direct target copies fail validation.
- The tabular random split does not protect against repeated entities or temporal leakage. Assess whether it suits your data. The current release does not include cloud deployment, distributed jobs, distributed hyperparameter search or Studio.
- [Architecture, adapter extension and research](docs/engineering.md) · [Example IR](examples/workflows.json) · [Measured results](benchmarks/README.md) · [Release checks and backlog](docs/release.md) · [Security](SECURITY.md) · [Release history](CHANGELOG.md)
