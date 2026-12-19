"""Paired warm native and SDK measurements. Run with ml, api and dev extras."""
import json
import math
import os
import platform
import sqlite3
import statistics
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil
from fastapi.testclient import TestClient

from forgeai import API, ML, Settings, __version__
from forgeai.portable import predict
from forgeai.service import build_service
from forgeai.training import evaluate, fit, make_artifact, read_csv

DATA = Path(__file__).resolve().parents[1] / "examples"
BASE = "http://127.0.0.1"
CASES = [
    ("dataset", "label", "classification", {"sessions": 2, "days_idle": 25, "tickets": 3}),
    ("churn", "label", "classification", {"months": 22, "plan": "trial", "tickets": None, "region": "East"}),
    ("housing-numeric", "price", "regression", {"area": 115, "age": 12}),
    ("housing", "price", "regression", {"area": 115, "zone": "North", "age": None, "style": "loft"}),
]


def measure(function, repeat=1):
    start = perf_counter()
    for _ in range(repeat):
        function()
    return (perf_counter() - start) * 1000 / repeat


def paired(left, right, count, repeat=1):
    pairs = {"native": [], "forge": []}
    for i in range(count):
        items = [("native", left), ("forge", right)]
        if i % 2:
            items.reverse()
        for name, fn in items:
            pairs[name].append(measure(fn, repeat))
    return pairs


def post(client, sample):
    response = client.post("/predict", json={"features": sample})
    response.raise_for_status()
    return response.json()["prediction"]


def crud(client):
    item = client.post("/projects", json={"name": "initial"})
    item.raise_for_status()
    url = "/projects/" + str(item.json()["id"])
    client.get(url).raise_for_status()
    client.put(url, json={"name": "updated"}).raise_for_status()
    client.delete(url).raise_for_status()


def run_case(settings, name, target, task, sample):
    path = DATA / (name + ".csv")
    stages = {}

    def native_train():
        data = read_csv(path, target, settings.csv_limit, task)
        fitted = fit(data, settings.seed, settings.test_size, settings.max_workers)
        return make_artifact(data, fitted, evaluate(fitted), settings.seed, settings.test_size)

    def forge_train():
        model = ML(path, target, task=task, name=name, settings=settings).train()
        for step in model.runtime.trace:
            stages.setdefault(step["step"], []).append(step["ms"])
        return model

    doc = native_train()
    model = forge_train()
    stages.clear()
    if doc["metrics"] != model.evaluate():
        raise ValueError("Mismatched scores.")
    native = build_service("Native", [], None, doc, predict)
    service = API("Bench", settings=settings).model(name)
    expected = model.native.predict([[sample[k] for k in doc["features"]]])[0]
    with TestClient(native, base_url=BASE) as n, TestClient(service.native, base_url=BASE) as f:
        for value in (post(n, sample), post(f, sample), model.predict(sample), predict(doc, sample)):
            ok = math.isclose(value, expected, rel_tol=1e-10) if task == "regression" else value == expected
            if not ok:
                raise ValueError("Mismatched predictions.")
        raw = {
            "train_ms": paired(native_train, forge_train, 12),
            "predict_ms": paired(lambda: predict(doc, sample), lambda: model.predict(sample), 12, 1000),
            "http_ms": paired(lambda: post(n, sample), lambda: post(f, sample), 60),
        }
    exports = {}
    for kind, emit in [("trainer", lambda p: model.export_code(directory=p)), ("server", service.export_code)]:
        emit(settings.root / f"{name}-{kind}-warmup")
        exports[kind] = [measure(lambda: emit(settings.root / f"{name}-{kind}-{i}")) for i in range(6)]
    return dict(dataset_sha256=doc["dataset_sha256"], revision=model.revision, metrics=model.evaluate(),
                input=sample, task=task, encoded_width=len(doc["weights"][0]),
                median_ms={k: {side: statistics.median(times) for side, times in pair.items()}
                           for k, pair in raw.items()},
                samples_ms=raw, forge_stages_ms=stages, exports_ms=exports)


def run(settings):
    cases = {args[0]: run_case(settings, *args) for args in CASES}
    native = build_service("Native", ["projects"], settings.root / "native.sqlite3")
    app = API("Bench", settings=settings).crud("projects")
    with TestClient(native, base_url=BASE) as n, TestClient(app.native, base_url=BASE) as f:
        crud(n)
        crud(f)
        cycles = paired(lambda: crud(n), lambda: crud(f), 24)
    memory = psutil.Process().memory_info()
    environment = dict(forge=__version__, python=platform.python_version(), platform=platform.platform(),
                       cpu=platform.processor(), logical_cpus=psutil.cpu_count(),
                       physical_cpus=psutil.cpu_count(logical=False), ram_bytes=psutil.virtual_memory().total,
                       peak_working_set_bytes=getattr(memory, "peak_wset", None), sqlite=sqlite3.sqlite_version,
                       packages={p: version(p) for p in ("scikit-learn", "threadpoolctl", "numpy", "scipy",
                           "fastapi", "pydantic", "starlette", "uvicorn", "httpx2", "packaging", "pytest", "psutil")})
    return dict(environment=environment, cases=cases, crud_cycles_ms=cycles)


if __name__ == "__main__":
    if "FORGE_TOKEN" in os.environ:
        sys.exit("Use a clean benchmark process with FORGE_TOKEN unset.")
    with TemporaryDirectory() as folder:
        print(json.dumps(run(Settings(root=folder)), indent=2, allow_nan=False))
