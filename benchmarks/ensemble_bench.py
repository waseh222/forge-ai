"""Warm CPU comparisons on the five retained synthetic tasks, with independent estimator construction."""
import json
import math
import os
import statistics
import sys
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from fastapi.testclient import TestClient
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              VotingClassifier, VotingRegressor)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from compare import BASE, CASES, DATA, measure, paired, post
from forgeai import API, ML, Settings, __version__
from forgeai.training import TabularPreprocessor, evaluate, fold_indices, read_csv, split

FAMILIES = ("random_forest", "gradient_boosting", "ensemble")


def reference(path, task, target, family, cfg):
    data = read_csv(path, target, cfg.csv_limit, task)
    x, y, test_x, test_y = split(data, cfg.seed, cfg.test_size)
    clf = task == "classification"
    rf = RandomForestClassifier if clf else RandomForestRegressor
    gb = GradientBoostingClassifier if clf else GradientBoostingRegressor
    parts = [("rf", rf(n_estimators=24, max_depth=5, n_jobs=1, random_state=cfg.seed)),
             ("gb", gb(n_estimators=24, max_depth=3, learning_rate=0.1, random_state=cfg.seed))]
    if family == "ensemble":
        native = VotingClassifier(parts, voting="soft", n_jobs=1) if clf else VotingRegressor(parts, n_jobs=1)
    else:
        native = parts[FAMILIES.index(family)][1]
    pipeline = make_pipeline(TabularPreprocessor(data.names), native)
    scoring = "f1_macro" if clf else "neg_root_mean_squared_error"
    with threadpool_limits(limits=1):
        scores = cross_val_score(pipeline, x, y, cv=fold_indices(x, y, task, 3, cfg.seed),
                                 scoring=scoring, error_score="raise", n_jobs=1)
        pipeline.fit(x, y)
        metrics = evaluate((pipeline, test_x, test_y, len(y)))
    return pipeline, metrics, abs(scores), list(data.groups), data.names


def run_family(name, target, task, sample, family, cfg):
    path = DATA / (name + ".csv")

    def train():
        return ML(path, target, name=name, task=task, settings=cfg).train(model=family, cv=3)

    def native():
        return reference(path, task, target, family, cfg)

    model = train()
    pipeline, metrics, scores, inputs, features = native()
    np.testing.assert_allclose(model.selection["trials"][0]["scores"], scores, rtol=1e-10)
    if model.evaluate() != metrics:
        raise ValueError(f"{name}, {family}: metrics differ")
    expected = pipeline.predict(inputs)
    actual = [model.predict(dict(zip(features, row))) for row in inputs]
    if task == "classification":
        np.testing.assert_array_equal(actual, expected)
    else:
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-8)
    timings = paired(native, train, 3)
    raw = dict(native_train=timings["native"], forge_train=timings["forge"])
    app = API("Bench", settings=cfg).model(name)
    importance = model.feature_importance()
    permute = lambda: model.feature_importance("permutation", repeats=3)
    permutation = permute()
    raw["permutation"] = [measure(permute) for _ in range(3)]
    raw["importance"] = [measure(model.feature_importance, 100) for _ in range(6)]
    raw["predict"] = [measure(lambda: model.predict(sample), 100) for _ in range(6)]
    with TestClient(app.native, base_url=BASE) as client:
        if post(client, sample) != model.predict(sample):
            raise ValueError("HTTP mismatch")
        raw["http"] = [measure(lambda: post(client, sample)) for _ in range(20)]
    for kind, emit in [("trainer", lambda p: model.export_code(directory=p)), ("server", app.export_code)]:
        emit(cfg.root / f"{name}-{family}-{kind}-warm")
        raw[kind] = [measure(lambda: emit(cfg.root / f"{name}-{family}-{kind}-{i}")) for i in range(3)]
    snapshot = cfg.root / "models" / name / (model.revision + ".json")
    return dict(revision=model.revision, bytes=snapshot.stat().st_size, metrics=metrics,
                compared_rows=len(inputs), selection=model.selection, importance=importance,
                permutation=permutation, timings_ms=raw,
                median_ms={k: statistics.median(t) for k, t in raw.items()})


def run(cfg):
    cases = CASES + [("devices", "state", "classification", {"speed": 41, "pressure": 25, "mode": "quiet"})]
    results = {}
    for name, target, task, sample in cases:
        models = {f: run_family(name, target, task, sample, f, cfg) for f in FAMILIES}

        def search():
            return ML(DATA / (name + ".csv"), target, name=name, task=task, settings=cfg).train(
                model="auto_ensemble", cv=3, tune=True, max_trials=10)

        winner = search()
        timings = [measure(search) for _ in range(3)]
        if not math.isfinite(winner.selection["best_score"]):
            raise ValueError("Non-finite CV result.")
        results[name] = dict(task=task, sample=sample, models=models,
                             search=dict(selection=winner.selection, metrics=winner.evaluate(),
                                         revision=winner.revision, samples_ms=timings,
                                         median_ms=statistics.median(timings)))
    return dict(version=__version__, seed=cfg.seed, test_size=cfg.test_size, cases=results,
                peak_working_set_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None))


if __name__ == "__main__":
    if "FORGE_TOKEN" in os.environ:
        sys.exit("Use a clean benchmark process with FORGE_TOKEN unset.")
    with TemporaryDirectory() as folder:
        print(json.dumps(run(Settings(root=folder)), indent=2, allow_nan=False))
