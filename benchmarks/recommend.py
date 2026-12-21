"""Compare portable scores and chronological holdout quality with a dense reference."""
import csv
import json
import math
import random
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from fastapi.testclient import TestClient
from sklearn.metrics.pairwise import cosine_similarity
from threadpoolctl import threadpool_limits

from forgeai import API, ML, Settings, __version__

USERS, ITEMS, K = 120, 80, 5


def fixture(kind, path):
    rng = random.Random(707)
    matrix = np.zeros((USERS, ITEMS))
    test = []
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["user_id", "item_id", "strength", "time"])
        for u in range(USERS):
            if kind == "clusters":
                choices = rng.sample(range(10*(u % 8), 10*(u % 8)+10), 8)
            elif kind == "popular":
                choices = sorted(range(ITEMS), key=lambda i: rng.expovariate(1/(1+i)))[:8]
            else:
                choices = rng.sample(range(ITEMS), 8)
            test.append(choices[6:])
            for n, i in enumerate(choices):
                weight = rng.randint(1, 4)
                matrix[u, i] = weight
                writer.writerow([f"u{u:03}", f"i{i:03}", weight, f"2025-01-{n+1:02}"])
    return matrix, test


def reference(matrix, estimator):
    # Independent dense computation. Restrict candidates to the training catalog.
    counts = np.count_nonzero(matrix, axis=0)
    if estimator == "item_cosine":
        scores = matrix @ cosine_similarity(matrix.T) / matrix.sum(axis=1, keepdims=True)
    else:
        scores = np.broadcast_to(counts / USERS, matrix.shape)
    return [sorted(((i, round(float(scores[u, i]), 12)) for i in range(ITEMS)
                    if row[i] == 0 and counts[i]), key=lambda r: (-r[1], -counts[r[0]], r[0]))
            for u, row in enumerate(matrix)]


def verify(model, matrix, test, estimator):
    dev = matrix.copy()
    for u, truth in enumerate(test):
        dev[u, truth] = 0
    ranked = reference(dev, estimator)
    hits, gain, coverage = [], [], set()
    for u, truth in enumerate(test):
        top = [i for i, _ in ranked[u][:K]]
        coverage.update(top)
        hits.append(len(set(top) & set(truth)))
        gain.append(sum(1/math.log2(2+j) for j, i in enumerate(top) if i in truth)/(1+1/math.log2(3)))
    metrics = model.evaluate()
    expected = dict(ndcg=np.mean(gain), hit_rate=np.mean(np.array(hits)>0),
                    recall=np.mean(hits)/2, precision=np.mean(hits)/K,
                    catalog_coverage=len(coverage)/np.any(dev, axis=0).sum())
    for key, score in expected.items():
        assert math.isclose(score, metrics[key], abs_tol=1e-12), (key, score, metrics[key])
    complete = reference(matrix, estimator)
    for u, row in enumerate(complete):
        items = model.recommend(f"u{u:03}", ITEMS)
        assert [x["item_id"] for x in items] == [f"i{i:03}" for i, _ in row]
        np.testing.assert_allclose([x["score"] for x in items], [s for _, s in row], rtol=0, atol=1e-12)
    return sum(map(len, complete))


def samples(fn, n):
    fn()
    result = []
    for _ in range(n):
        start = perf_counter()
        fn()
        result.append(1000*(perf_counter()-start))
    return result


def case(kind, folder):
    path = folder / (kind+".csv")
    matrix, test = fixture(kind, path)
    cases = {}
    for family in ("item_cosine", "popularity"):
        settings = Settings(root=folder)
        model = ML(path, "strength", task="recommendation", name=kind, time_column="time", settings=settings)
        timings = dict(train=samples(lambda: model.train(model=family, k=K), 5))
        checked = verify(model, matrix, test, family)
        timings["recommend"] = samples(lambda: model.recommend("u001"), 50)
        candidates = [f"i{i:03}" for i in range(15)]
        timings["rank"] = samples(lambda: model.rank("u001", candidates), 50)
        api = API("Catalog", settings=settings).model(kind)
        expected = model.recommend("u001")
        with TestClient(api.native, base_url="http://127.0.0.1") as client:
            def request():
                response = client.post("/recommend", json={"user_id": "u001"})
                assert response.json()["items"] == expected
            timings["post"] = samples(request, 20)
        cases[family] = dict(metrics=model.evaluate(), revision=model.revision, checked_scores=checked,
                             samples_ms=timings, median_ms={k: median(v) for k, v in timings.items()})
    assert cases["item_cosine"]["metrics"]["baseline_ndcg"] == cases["popularity"]["metrics"]["ndcg"]
    return cases


if __name__ == "__main__":
    with TemporaryDirectory() as tmp, threadpool_limits(limits=1):
        result = {kind: case(kind, Path(tmp)) for kind in ("clusters", "popular", "random")}
        print(json.dumps(dict(version=__version__, seed=707, k=K, cases=result), indent=2, allow_nan=False))
