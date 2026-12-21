"""Standalone exports. Only known recipe sources and JSON data enter an export."""
import json
from importlib.metadata import version
from pathlib import Path

from .adapters import builtins


def _emit(directory, adapter, sources, config, files):
    manifest = builtins().adapters[adapter]
    requirements = [s.split(">")[0] for s in manifest.dependencies]
    files["requirements.txt"] = "".join(f"{key}=={version(key)}\n" for key in requirements)
    files["config.json"] = json.dumps(config, allow_nan=False, indent=2, sort_keys=True)
    for filename in sources:
        files[filename] = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    out = Path(directory)
    if out.exists():
        raise FileExistsError(f"Choose a new export directory. {out} already exists.")
    out.mkdir(parents=True)
    for filename, text in files.items():
        with (out / filename).open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
    return out


def export_training(directory, target, settings, model):
    if model.get("format") == "forge-recommend-v7":
        options = {k: v for k, v in model.items() if k not in ("state", "metrics", "dataset_sha256", "format")}
        config = dict(options=options, byte_limit=settings.csv_limit,
                      dataset_sha256=model["dataset_sha256"], expected_metrics=model["metrics"])
        return _emit(directory, "sklearn", ["recommendation.py"], config, {
            "train.py": INTERACTION_SCRIPT, "test_train.py": INTERACTION_TEST,
            "README.md": """# Standalone item ranking

Run `python test_train.py path/to/original.csv` to verify the digest and scores.
Use `python train.py path/to/interactions.csv` to rebuild a JSON model.
Keep the output private. It contains user IDs, item IDs and weights.
"""})
    if model.get("task") == "forecasting":
        config = dict(target=target, time_column=model["time_column"], byte_limit=settings.csv_limit,
                      max_workers=settings.max_workers, parameters=model["parameters"],
                      dataset_sha256=model["dataset_sha256"], expected_metrics=model["metrics"],
                      estimator=model["estimator"])
        return _emit(directory, "sklearn", ["forecasting.py"], config, {
            "train.py": SERIES_SCRIPT, "test_train.py": SERIES_TEST,
            "README.md": """# Standalone time series recipe

Install requirements.txt in a Python 3.11+ environment. Run
`python test_train.py path/to/original.csv` to verify the input, winner and chronological evaluation.
Run `python train.py path/to/data.csv` to print a new full-history revision. Provide two columns
in chronological order with the names and format used during training. The snapshot includes
recent observations and must be kept private. No Forge installation is required.
"""})
    config = dict(target=target, task=model["task"], categorical=model["declared_categories"],
                  seed=model["seed"], test_size=model["test_size"],
                  byte_limit=settings.csv_limit, max_workers=settings.max_workers,
                  expected_metrics=model["metrics"], dataset_sha256=model["dataset_sha256"])
    if "parameters" in model:
        config["parameters"] = model["parameters"]
    if "selection" in model:
        config["search"] = model["selection"]["options"]
        config["expected_winner"] = [model["selection"]["best_model"], model["selection"]["best_params"]]
    if "importance" in model:
        config["expected_importance"] = model["importance"]
    return _emit(directory, "sklearn", ["training.py", "search_space.py", "unsupervised.py"], config, {
        "train.py": TRAIN_SCRIPT, "test_train.py": TRAIN_TEST,
        "README.md": """# Native tabular training recipe

Use Python 3.11+ in a fresh virtual environment in this directory. Run
`python -m pip install -r requirements.txt`, then
`python test_train.py path/to/original.csv` to verify the input digest and held-out scores.
Run `python train.py path/to/data.csv` to print a new model as JSON.
The source CSV stays with you. The configuration contains its hash and the target name.
Use the original task and column types. Missing inputs use training medians or modes.
When config.json contains search, training repeats the bounded fold comparison on development
rows before refitting and evaluating once on the holdout. The test checks the winning specification.
Ensemble runs also verify feature importance grouped by the original input columns.
For target-free tasks use only feature columns. The target setting is null.
The fit function in training.py or unsupervised.py returns the fitted
scikit-learn pipeline as its first result. No Forge installation is required.
""" })


def export_service(directory, title, resources, loaded):
    sources = ["service.py"]
    files = {"main.py": SERVER_SCRIPT, "test_api.py": SERVER_TEST,
             "README.md": """# Native local service

In this directory, use Python 3.11+ and a virtual environment. Run
`python -m pip install -r requirements.txt`, then `python test_api.py` and `python main.py`.
Use http://127.0.0.1:8000/openapi.json for the available routes.
POST a JSON object with name and optional description to a configured collection.
For time series models, GET /schema and POST {"steps": 1} to /forecast.
For interaction models, POST {"user_id": "u1", "k": 5} to /recommend or add a
candidates array of item IDs and POST to /rank. Snapshots contain user histories.
For other models, GET /schema and POST a features object with all listed fields to /predict.
Use strings for categorical columns, numbers otherwise, and null for missing values when nullable.
Unseen categories give all-zero indicators. Regression returns a number.
Version 5 returns a cluster number, PCA coordinates, or an object with score and is_anomaly.
For version 4 snapshots, GET /schema/importance reports model-derived scores by input column.
The scores describe this fitted model and do not establish causes.
The service starts with an independent SQLite file when collections are enabled.
Keep it on loopback. Any local process can access it unless you set FORGE_TOKEN
to a long random printable ASCII value without spaces and send Authorization: Bearer <token>.
The model, if included, contains learned parameters. Treat the entire directory as private.
"""}
    if loaded:
        sources.extend(["portable.py", "search_space.py"])
        if loaded[0].get("format") == "forge-recommend-v7":
            sources.append("recommendation.py")
        if loaded[0].get("task") == "forecasting":
            sources.append("forecasting.py")
        files["model.json"] = json.dumps(loaded[0], sort_keys=True, allow_nan=False, indent=2)
    config = dict(title=title, resources=resources, revision=loaded[1] if loaded else None)
    return _emit(directory, "fastapi", sources, config, files)


TRAIN_SCRIPT = '''"""Retrain with the saved split and preprocessing recipe."""
import json
import sys
from pathlib import Path

from training import cross_validate, evaluate, fit, make_artifact, read_csv

settings = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))


def train(csv_path):
    data = read_csv(csv_path, settings["target"], settings["byte_limit"],
                    settings["task"], settings["categorical"])
    seed, fraction = settings["seed"], settings["test_size"]
    if "parameters" in settings:
        import unsupervised
        options = settings["parameters"]
        fitted = unsupervised.fit(data, seed, fraction, settings["max_workers"], options)
        return unsupervised.make_artifact(data, fitted, unsupervised.evaluate(fitted), seed, fraction, options)
    selection = None
    if "search" in settings:
        selection = cross_validate(data, seed, fraction, settings["max_workers"], **settings["search"])
    fitted = fit(data, seed, fraction, settings["max_workers"], selection)
    return make_artifact(data, fitted, evaluate(fitted), seed, fraction, selection)


if __name__ == "__main__":
    print(json.dumps(train(sys.argv[1]), allow_nan=False, indent=2, sort_keys=True))
'''

TRAIN_TEST = '''import math
import sys
from train import settings, train

if __name__ == "__main__":
    result = train(sys.argv[1])
    if result["dataset_sha256"] != settings["dataset_sha256"]:
        raise SystemExit("Input CSV changed. Use the original bytes.")
    if "expected_winner" in settings:
        winner = result["selection"]
        if [winner["best_model"], winner["best_params"]] != settings["expected_winner"]:
            raise SystemExit("Selected model changed. Check versions and search settings.")
    if "expected_importance" in settings:
        expected = settings["expected_importance"]
        actual = result["importance"]
        if (expected["method"] != actual["method"] or expected["values"].keys() != actual["values"].keys()
                or any(not math.isclose(actual["values"][k], v, rel_tol=1e-9, abs_tol=1e-10)
                       for k, v in expected["values"].items())):
            raise SystemExit("Feature importance differs. Check the training configuration.")

    def agrees(key, value):
        actual = result["metrics"][key]
        if actual is None or value is None:
            return actual is value
        return math.isclose(actual, value, rel_tol=1e-9, abs_tol=1e-10)

    if not all(agrees(k, v) for k, v in settings["expected_metrics"].items()):
        raise SystemExit("Evaluation differs. Check package versions and model settings.")
    print(result["metrics"])
'''

SERVER_SCRIPT = '''"""Start the self-contained local API."""
import json
from pathlib import Path

from service import build_service, serve

root = Path(__file__).resolve().parent
config = json.loads((root / "config.json").read_text(encoding="utf-8"))
model = predict = None
if config["revision"]:
    from portable import predict, read_model
    model = read_model(root / "model.json", config["revision"])


def create_app(database):
    return build_service(config["title"], config["resources"], database, model, predict)


if __name__ == "__main__":
    serve(create_app(root / "records.sqlite3"))
'''

SERVER_TEST = '''from pathlib import Path
from tempfile import TemporaryDirectory

from main import config, create_app, model
from service import smoke

if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        app = create_app(Path(folder) / "test.sqlite3")
        print(smoke(app, config["resources"], model))
'''


INTERACTION_SCRIPT = '''"""Rebuild an interaction model from the saved training configuration."""
import json
import sys
from pathlib import Path
from recommendation import fit, read

config = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))


def train(path):
    opts = config["options"]
    data = read(path, config["byte_limit"], opts["user_column"], opts["item_column"],
                opts["target"], opts["time_column"])
    return fit(data, opts)[1]


if __name__ == "__main__":
    print(json.dumps(train(sys.argv[1]), sort_keys=True, allow_nan=False))
'''

INTERACTION_TEST = '''import sys
from train import train, config

if __name__ == "__main__":
    doc = train(sys.argv[1])
    if doc["dataset_sha256"] != config["dataset_sha256"] or doc["metrics"] != config["expected_metrics"]:
        raise SystemExit("Input or ranking evaluation changed.")
    print(doc["metrics"])
'''


SERIES_SCRIPT = '''"""Rebuild the trained forecaster from an ordered CSV."""
import json
import sys
from pathlib import Path
import sklearn  # Load numerical libraries before applying thread limits.
from forecasting import artifact, backtest, fit, read_series

settings = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))


def train(csv_path):
    data = read_series(csv_path, settings["time_column"], settings["target"], settings["byte_limit"])
    workers = settings["max_workers"]
    report = backtest(data, settings["parameters"], workers)
    return artifact(data, report, fit(data, report, workers))


if __name__ == "__main__":
    print(json.dumps(train(sys.argv[1]), indent=2, sort_keys=True, allow_nan=False))
'''


SERIES_TEST = '''import math
import sys
from train import train, settings
from forecasting import forecast

if __name__ == "__main__":
    result = train(sys.argv[1])
    if result["dataset_sha256"] != settings["dataset_sha256"] or result["estimator"] != settings["estimator"]:
        raise SystemExit("Input or selected forecast model changed.")
    for key, expected in settings["expected_metrics"].items():
        if not math.isclose(result["metrics"][key], expected, rel_tol=1e-9, abs_tol=1e-9):
            raise SystemExit("Forecast metrics changed.")
    print(result["metrics"], forecast(result, 1))
'''
