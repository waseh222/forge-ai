"""Run from an installed checkout with the ml, api and dev extras."""
import json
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

from forgeai import API, ML, Settings
from forgeai.portable import predict
from forgeai.service import build_service
from forgeai.training import evaluate, fit, make_artifact, read_csv

DATA = Path(__file__).resolve().parents[1] / "examples" / "dataset.csv"
SAMPLE = {"sessions": 2, "days_idle": 25, "tickets": 3}


def native_train():
    data = read_csv(DATA, "label", settings.csv_limit)
    fitted = fit(data, 42, .25, 1)
    scores = evaluate(fitted)
    return make_artifact(data, fitted, scores, 42, .25)


def forge_train():
    return ML(DATA, "label", settings=settings).train()


def measure(function, repeat=1):
    start = perf_counter()
    for _ in range(repeat):
        result = function()
    return (perf_counter() - start) * 1000 / repeat, result


def paired(left, right, count, repeat=1):
    pairs = {"native": [], "forge": []}
    for i in range(count):
        items = [("native", left), ("forge", right)]
        if i % 2:
            items.reverse()
        for name, fn in items:
            pairs[name].append(measure(fn, repeat)[0])
    return pairs


def post(client):
    response = client.post("/predict", json={"features": SAMPLE})
    response.raise_for_status()
    return response.json()["prediction"]


def run():
    doc = native_train()
    model = forge_train()
    if doc["metrics"] != model.evaluate():
        raise ValueError("Mismatched scores.")
    native = build_service("Native", [], None, doc, predict)
    wrapped = API("Bench", settings=settings).model(model.name).native
    expected = model.native.predict([list(SAMPLE.values())])[0]
    with TestClient(native, base_url="http://127.0.0.1") as n, TestClient(wrapped, base_url="http://127.0.0.1") as f:
        if post(n) != expected or post(f) != expected:
            raise ValueError("Mismatched predictions.")
        raw = {
            "train_ms": paired(native_train, forge_train, 12),
            "predict_ms": paired(lambda: predict(doc, SAMPLE), lambda: model.predict(SAMPLE), 12, 1000),
            "http_ms": paired(lambda: post(n), lambda: post(f), 60),
        }
    summary = {}
    for metric, values in raw.items():
        summary[metric] = {k: statistics.median(v) for k, v in values.items()}
    memory = psutil.Process().memory_info()
    return dict(environment=dict(python=platform.python_version(), platform=platform.platform(),
                                 cpu=platform.processor(), logical_cpus=psutil.cpu_count(),
                                 physical_cpus=psutil.cpu_count(logical=False),
                                 ram_bytes=psutil.virtual_memory().total,
                                 peak_working_set_bytes=getattr(memory, "peak_wset", None),
                                 sqlite=sqlite3.sqlite_version,
                                 packages={p: version(p) for p in ("scikit-learn", "threadpoolctl",
                                     "numpy", "scipy", "fastapi", "pydantic", "starlette", "uvicorn",
                                     "httpx2", "packaging", "pytest", "psutil")}),
                dataset_sha256=doc["dataset_sha256"], revision=model.revision, metrics=model.evaluate(),
                median=summary, samples=raw)


if __name__ == "__main__":
    if "FORGE_TOKEN" in os.environ:
        sys.exit("Use a clean benchmark process with FORGE_TOKEN unset.")
    with TemporaryDirectory() as folder:
        settings = Settings(root=folder)
        print(json.dumps(run(), indent=2))
