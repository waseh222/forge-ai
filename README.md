# Forge AI ∞ • 0.1.0

Train a local CSV classifier, build a SQLite API, or mount the saved classifier and persistent resources in one FastAPI service. The training and service recipes both export to editable Python that runs independently of Forge.

This first local release implements the three workflows in section 98. It targets Python 3.11+ and was tested on Windows with Python 3.11.9. Use synthetic or non-sensitive data on a trusted single-user machine. [Review local access and storage](SECURITY.md) before starting the server.

## First run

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

The constraints capture the tested Windows Python 3.11 environment. Omit `-c requirements-windows-py311.txt` to resolve compatible versions on another platform. To install the companion wheel instead, replace `".[ml,api,dev]"` with `"..\forgeai_local-0.1.0-py3-none-any.whl[ml,api,dev]"` if the wheel is next to this directory. The `ml` and `api` extras can be installed independently. The `dev` extra supplies pytest and psutil.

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

## Three Python workflows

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

- CSV inputs must be UTF-8 with distinct, printable headers. Use 1–256 finite numeric features and 2–64 classes with at least two distinct feature vectors per class. Labels are strings. Fill missing values before use. Limits include 100,000 rows, 2 million numeric cells and at most 32 MiB of input.
- Per-class holdout counts are rounded and bounded so each side has at least one distinct vector. Identical feature rows remain together. Conflicting labels for identical vectors and direct numeric target copies fail validation. Review group, temporal and semantic leakage yourself.
- Only standardized logistic classification is implemented. No regression, automatic categorical encoding, cloud deployment, arbitrary code generation, general-purpose AI, Studio or distributed jobs ship here.
- [Architecture, adapter extension and research](docs/engineering.md) · [Example IR](examples/workflows.json) · [Measured results](benchmarks/README.md) · [Release checks and backlog](docs/release.md) · [Security](SECURITY.md) · [Release history](CHANGELOG.md)
