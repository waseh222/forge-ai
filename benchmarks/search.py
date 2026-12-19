"""Repeatable CPU benchmark for CV, selection and tuning, plus an independent GridSearchCV."""
import json
import math
import os
import statistics
import sys
from tempfile import TemporaryDirectory

import psutil
from fastapi.testclient import TestClient
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from compare import BASE, CASES, DATA, measure, paired, post
from forgeai import API, ML, Settings, __version__
from forgeai.search_space import plan
from forgeai.training import TabularPreprocessor, estimator_for, evaluate, fold_indices, read_csv, split

MODES = {
    "cv_only": {},
    "select": {"model": "auto"},
    "tune_linear": {"tune": True},
    "auto_tuned": {"model": "auto", "tune": True},
}


def reference(path, task, target, cfg):
    data = read_csv(path, target, cfg.csv_limit, task)
    x, y, test_x, test_y = split(data, cfg.seed, cfg.test_size)
    _, candidates = plan(task, cv=3, **MODES["auto_tuned"])
    folds = list(fold_indices(x, y, task, 3, cfg.seed))
    grid = [{"model": [estimator_for(task, cfg.seed, item["model"], item["params"])]}
            for item in candidates]
    pipeline = Pipeline([("prep", TabularPreprocessor(data.names)), ("model", grid[0]["model"][0])])
    metric = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    with threadpool_limits(limits=cfg.max_workers):
        search = GridSearchCV(pipeline, grid, cv=folds, scoring=metric, error_score="raise", n_jobs=1)
        search.fit(x, y)
    metrics = evaluate((search.best_estimator_, test_x, test_y, len(y)))
    return search, candidates[search.best_index_], metrics


def benchmark(cfg, name, target, task, sample):
    path = DATA / (name + ".csv")

    def builder():
        return ML(path, target, task=task, name=name, settings=cfg)

    baseline = builder().train()
    reports, timings = {}, {}
    for key, options in MODES.items():
        def score():
            return builder().cross_validate(cv=3, **options)
        reports[key] = score()
        timings[key] = [measure(score) for _ in range(5)]

    def search():
        return builder().train(cv=3, **MODES["auto_tuned"])

    selected = search()
    native, winner, metrics = reference(path, task, target, cfg)
    report = selected.selection
    if report != reports["auto_tuned"] or winner != dict(model=report["best_model"], params=report["best_params"]):
        raise ValueError(f"{name}: selected parameters differ")
    for trial, avg in zip(report["trials"], native.cv_results_["mean_test_score"], strict=True):
        if not math.isclose(trial["mean"], abs(avg), rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{name}: mean CV scores differ")
    if metrics != selected.evaluate():
        raise ValueError(f"{name}: final metrics differ")
    training = paired(lambda: reference(path, task, target, cfg), search, 5)
    app = API("Bench", settings=cfg).model(name)
    with TestClient(app.native, base_url=BASE) as client:
        if post(client, sample) != selected.predict(sample):
            raise ValueError("API mismatch")
        timings["post"] = [measure(lambda: post(client, sample)) for _ in range(40)]
    timings["predict"] = [measure(lambda: selected.predict(sample), 1000) for _ in range(8)]
    for key, emit in [("trainer", lambda p: selected.export_code(directory=p)), ("server", app.export_code)]:
        emit(cfg.root / f"{name}-{key}-warm")
        timings[key] = [measure(lambda: emit(cfg.root / f"{name}-{key}-{i}")) for i in range(5)]
    timings["grid_search"] = training["native"]
    timings["forge_search"] = training["forge"]
    return dict(task=task, sample=sample, baseline=baseline.evaluate(), holdout=metrics,
                revision=selected.revision, baseline_revision=baseline.revision,
                reports=reports, timings_ms=timings,
                median_ms={k: statistics.median(t) for k, t in timings.items()})


if __name__ == "__main__":
    if "FORGE_TOKEN" in os.environ:
        sys.exit("Use a benchmark process without FORGE_TOKEN.")
    with TemporaryDirectory() as folder:
        cfg = Settings(root=folder)
        cases = CASES + [("devices", "state", "classification", {"speed": 41, "pressure": 25, "mode": "quiet"})]
        results = {case[0]: benchmark(cfg, *case) for case in cases}
        memory = psutil.Process().memory_info()
        print(json.dumps(dict(version=__version__, seed=cfg.seed, test_size=cfg.test_size,
                              peak_working_set_bytes=getattr(memory, "peak_wset", None),
                              cases=results), indent=2, allow_nan=False))
