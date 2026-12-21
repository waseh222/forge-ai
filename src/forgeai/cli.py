import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path

from . import API, ML, Settings, __version__
from .adapters import builtins
from .store import load
from . import recommendation
from .forecasting import FAMILIES, forecast
from .search_space import EXTENDED, UNSUPERVISED


def grid_json(value):
    grid = json.loads(value)
    if not isinstance(grid, dict):
        raise argparse.ArgumentTypeError("Use a JSON object mapping model names to parameter lists.")
    return grid


def parse(argv):
    cli = argparse.ArgumentParser(prog="forge", description="Local training, SQLite and prediction services")
    cli.add_argument("--version", action="version", version=__version__)
    cli.add_argument("--root", type=Path, default=Path(".forge"), help="Local state directory")
    sub = cli.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Check installed adapter dependencies")
    train = argparse.ArgumentParser(add_help=False)
    train.add_argument("csv", type=Path)
    train.add_argument("--target", help="Required for classification, regression and forecasting. Omit for target-free tasks.")
    train.add_argument("--task", choices=["classification", "regression", "forecasting", *recommendation.TASKS, *UNSUPERVISED], default="classification")
    train.add_argument("--user-column")
    train.add_argument("--item-column")
    train.add_argument("--time-column", help="ISO date or timestamp for forecasting or interaction holdout")
    train.add_argument("--horizon", type=int, help="Forecast and validation window in observations")
    train.add_argument("--lags", type=int, help="Number of previous observations for lag_ridge")
    train.add_argument("--season-length", type=int, help="Observations per recurring cycle")
    train.add_argument("--categorical", action="append", default=[], metavar="COLUMN",
                       help="Force a feature to be read as text. Repeat for multiple columns.")
    train.add_argument("--name", default="trained_model")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--cv", type=int, help="2–10 development folds, 3 by default during search")
    train.add_argument("--model", choices=["default", "auto", "logistic", "ridge", "tree", *EXTENDED, *UNSUPERVISED.values(), *FAMILIES, *recommendation.MODELS],
                       default="default", help="auto compares linear and tree, auto_ensemble compares all five families")
    train.add_argument("--tune", action="store_true", help="Try multiple parameter values")
    train.add_argument("--max-trials", type=int, default=6, help="Candidate cap, 1–12")
    train.add_argument("--scoring", choices=["macro_f1", "accuracy", "rmse", "mae"])
    train.add_argument("--grid", type=grid_json, help='Override values, e.g. {"ridge":[0.1,1,5]}')
    sub.add_parser("cross-validate", parents=[train], help="Score folds without publishing a model")
    train = sub.add_parser("train", parents=[train], help="Train, score and save a local model")
    train.add_argument("--k", type=int, help="Recommendation evaluation and default result count")
    for command in ("recommend", "rank"):
        rec = sub.add_parser(command, help="Rank items for one user")
        rec.add_argument("--model", default="trained_model")
        rec.add_argument("--revision")
        rec.add_argument("--user", required=True)
        rec.add_argument("--k", type=int)
        rec.add_argument("--include-seen", action="store_true")
        if command == "rank":
            rec.add_argument("--candidate", required=True, action="append")
    train.add_argument("--n-clusters", type=int, help="K-Means cluster count, 2–64")
    train.add_argument("--n-components", type=int, help="PCA dimensions, 1–64")
    train.add_argument("--contamination", type=float, help="Isolation Forest training fraction, (0, 0.5]")
    train.add_argument("--export", type=Path, help="Write standalone scikit-learn source")
    future = sub.add_parser("forecast", help="Forecast from a saved time series revision")
    future.add_argument("--model", default="trained_model")
    future.add_argument("--revision")
    future.add_argument("--steps", type=int)
    site = sub.add_parser("site", help="Open the local testing site for a saved model")
    site.add_argument("--model", default="trained_model")
    site.add_argument("--revision")
    site.add_argument("--port", type=int, default=8000, help="Loopback port, or 0 to choose a free port")
    site.add_argument("--no-browser", action="store_true")
    for name in ("inspect", "test", "serve", "export"):
        p = sub.add_parser(name, help={"inspect": "Inspect a model snapshot", "test": "Smoke-test declared routes",
                                      "serve": "Serve on loopback", "export": "Write standalone FastAPI source"}[name])
        p.add_argument("--model", default="trained_model" if name == "inspect" else None)
        p.add_argument("--revision")
        if name != "inspect":
            p.add_argument("--name", default="LocalAPI")
            p.add_argument("--crud", action="append", default=[], metavar="RESOURCE")
        if name == "serve":
            p.add_argument("--port", type=int, default=8000)
        if name == "export":
            p.add_argument("directory", type=Path)
    return cli.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    try:
        settings = Settings(root=a.root, seed=getattr(a, "seed", 42))
        if a.command == "doctor":
            result = {k: v.problems() for k, v in builtins().adapters.items()}
            print(json.dumps(result, indent=2))
            return int(any(result.values()))
        if a.command in ("train", "cross-validate"):
            model = ML(a.csv, a.target, settings=settings, name=a.name, task=a.task,
                       categorical=a.categorical, time_column=a.time_column,
                       user_column=a.user_column, item_column=a.item_column)
            options = dict(model=a.model, tune=a.tune, scoring=a.scoring, max_trials=a.max_trials, grid=a.grid,
                           horizon=a.horizon, lags=a.lags, season_length=a.season_length)
            if a.cv is not None:
                options["cv"] = a.cv
            if a.command == "cross-validate":
                print(json.dumps(model.cross_validate(**options), indent=2, allow_nan=False))
                return 0
            model.train(**options, n_clusters=a.n_clusters, n_components=a.n_components,
                        contamination=a.contamination, k=a.k)
            result = dict(task=model.task, metrics=model.evaluate(), revision=model.revision, trace=model.runtime.trace)
            if model.selection is not None:
                result["selection"] = model.selection
            if a.task == "forecasting":
                result.update(estimator=model.selection["best_model"], parameters=model.parameters,
                              forecast=model.forecast())
            elif a.task in recommendation.TASKS:
                result.update(estimator=model.native.estimator, parameters=model.parameters)
            elif a.task in UNSUPERVISED:
                result.update(estimator=UNSUPERVISED[a.task], parameters=model.parameters)
            else:
                result["importance"] = model.importance_report
            if a.export:
                result["export"] = str(model.export_code(directory=a.export))
        elif a.command in ("recommend", "rank"):
            doc, revision = load(settings.root, a.model, a.revision)
            items = recommendation.query(doc, a.user, a.k, candidates=getattr(a, "candidate", None),
                                         include_seen=a.include_seen)
            result = dict(revision=revision, items=items)
        elif a.command == "site":
            from .site import launch
            doc, revision = load(settings.root, a.model, a.revision)
            launch(a.model, doc, revision, port=a.port, open_browser=not a.no_browser)
            return 0
        elif a.command == "forecast":
            doc, revision = load(settings.root, a.model, a.revision)
            result = dict(revision=revision, forecast=forecast(doc, a.steps))
        elif a.command == "inspect":
            doc, revision = load(settings.root, a.model, a.revision)
            if doc.get("task") in ("forecasting", *recommendation.TASKS):
                result = {k: v for k, v in doc.items() if k != "state"}
                print(json.dumps(dict(result, revision=revision), indent=2, allow_nan=False))
                return 0
            result = {k: doc[k] for k in ("features", "classes", "metrics", "dataset_sha256", "sklearn")}
            if "parameters" in doc:
                result.update(estimator=doc["estimator"], parameters=doc["parameters"])
                for key in ("threshold", "variance_ratios"):
                    if key in doc["state"]:
                        result[key] = doc["state"][key]
            if "selection" in doc:
                result["selection"] = doc["selection"]
            if "importance" in doc:
                result["importance"] = doc["importance"]
            result.update(revision=revision, task=doc.get("task", "classification"),
                          categorical=list(doc.get("categories", {})), nullable="fill" in doc)
        else:
            app = API(a.name, settings=settings)
            for resource in a.crud:
                app.crud(resource)
            if a.model:
                app.model(a.model, revision=a.revision)
            elif a.revision:
                raise ValueError("--revision requires --model.")
            if a.command == "serve":
                app.run(a.port)
                return 0
            if a.command == "test":
                result = {"checks": app.test()}
            else:
                result = {"directory": str(app.export_code(a.directory))}
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, TypeError, RuntimeError, OSError, csv.Error, sqlite3.Error, ImportError) as exc:
        print(json.dumps({"error": str(exc), "command": a.command}), file=sys.stderr)
        return 2
