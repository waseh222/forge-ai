"""Compare target-free workflows with separately prepared scikit-learn pipelines."""
import json
import os
import statistics
import sys
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from fastapi.testclient import TestClient
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

from compare import DATA, BASE, measure, paired, post
from fixtures import rows
from forgeai import ML, API, Settings, __version__
from forgeai.store import load

TASKS = ("clustering", "dimensionality_reduction", "anomaly_detection")


def reference(path, task, mixed):
    # Independent parsing and preprocessing of these fixed, unquoted synthetic records.
    lines = path.read_text(encoding="utf-8").splitlines()
    data = [line.split(",") for line in lines[1:]]
    x = np.array([[float(v) if v else np.nan for v in row[:4]] +
                  ([row[4] or None] if mixed else []) for row in data], dtype=object)
    train, test = train_test_split(np.arange(len(x)), test_size=75, random_state=42)
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    branches = [("numbers", numeric, [0, 1, 2, 3])]
    if mixed:
        cat = make_pipeline(SimpleImputer(missing_values=None, strategy="most_frequent"),
                            OneHotEncoder(sparse_output=False, handle_unknown="ignore"))
        branches.append(("mode", cat, [4]))
    prep = ColumnTransformer(branches)
    with threadpool_limits(limits=1):
        matrix = prep.fit_transform(x[train])
        valid = prep.transform(x[test])
        if task == "clustering":
            est = KMeans(n_clusters=3, n_init=10, random_state=42).fit(matrix)
            labels = est.predict(valid)
            metrics = dict(inertia=est.inertia_, silhouette=silhouette_score(valid, labels),
                           mean_squared_distance=-est.score(valid) / len(test))
        elif task == "dimensionality_reduction":
            est = PCA(n_components=2, svd_solver="full").fit(matrix)
            error = valid - est.inverse_transform(est.transform(valid))
            metrics = dict(explained_variance_ratio=sum(est.explained_variance_ratio_),
                           reconstruction_mse=np.mean(error ** 2))
        else:
            est = IsolationForest(random_state=42, n_estimators=48, max_samples=128,
                                  contamination=0.05, n_jobs=1).fit(matrix)
            score = -est.score_samples(valid)
            out = score > -est.offset_
            metrics = dict(mean_anomaly_score=np.mean(score), anomaly_rate=np.mean(out),
                           anomaly_count=np.count_nonzero(out))
    return est, prep, x, test, metrics


def case(cfg, name, task):
    mixed = name.endswith("mixed")
    path = DATA / (name + ".csv")
    key = task + ("_mixed" if mixed else "_numeric")
    native = lambda: reference(path, task, mixed)
    train = lambda: ML(path, task=task, name=key, settings=cfg).train()
    est, prep, x, test, metrics = native()
    model = train()
    for field, value in metrics.items():
        np.testing.assert_allclose(model.evaluate()[field], value, rtol=1e-10, atol=1e-12)
    records, groups, injected = zip(*rows(mixed))
    actual = [model.predict(r) for r in records]
    quality = {}
    with threadpool_limits(limits=1):
        encoded = prep.transform(x)
        if task == "clustering":
            np.testing.assert_array_equal(actual, est.predict(encoded))
            quality["adjusted_rand"] = float(adjusted_rand_score(np.array(groups)[test], np.array(actual)[test]))
        elif task == "dimensionality_reduction":
            np.testing.assert_allclose(actual, est.transform(encoded), rtol=1e-10, atol=1e-12)
        else:
            scores = np.array([a["score"] for a in actual])
            flags = np.array([a["is_anomaly"] for a in actual])
            np.testing.assert_allclose(scores, -est.score_samples(encoded), atol=1e-12, rtol=1e-10)
            np.testing.assert_array_equal(flags, est.predict(encoded) == -1)
            truth = np.array(injected)[test]
            quality.update(roc_auc=float(roc_auc_score(truth, scores[test])), injected=int(sum(truth)),
                           detected=int(sum(truth & flags[test])), false_alarms=int(sum(~truth & flags[test])))
    times = paired(native, train, 5)
    samples = dict(native_fit=times["native"], forge_fit=times["forge"])
    sample = records[0]
    samples["prediction"] = [measure(lambda: model.predict(sample), 200) for _ in range(6)]
    samples["reload"] = [measure(lambda: load(cfg.root, key)) for _ in range(5)]
    app = API("Benchmark", settings=cfg).model(key)
    with TestClient(app.native, base_url=BASE) as client:
        if post(client, sample) != actual[0]:
            raise ValueError("HTTP response mismatch.")
        samples["post"] = [measure(lambda: post(client, sample)) for _ in range(20)]
    for kind, emit in (("trainer", lambda p: model.export_code(directory=p)), ("server", app.export_code)):
        emit(cfg.root / f"{key}_{kind}_warm")
        samples[kind] = [measure(lambda: emit(cfg.root / f"{key}_{kind}_{i}")) for i in range(3)]
    snapshot = cfg.root / "models" / key / (model.revision + ".json")
    return dict(revision=model.revision, bytes=snapshot.stat().st_size, parameters=model.parameters,
                metrics=model.evaluate(), compared_rows=len(records), external_quality=quality,
                median_ms={k: statistics.median(v) for k, v in samples.items()}, samples_ms=samples)


if __name__ == "__main__":
    if "FORGE_TOKEN" in os.environ:
        sys.exit("Use a clean benchmark process with FORGE_TOKEN unset.")
    with TemporaryDirectory() as folder:
        cfg = Settings(root=folder)
        cases = {name: {task: case(cfg, name, task) for task in TASKS}
                 for name in ("sensors", "sensors-mixed")}
        print(json.dumps(dict(version=__version__, seed=cfg.seed, test_size=cfg.test_size, cases=cases,
                              peak_working_set_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None)),
                         indent=2, allow_nan=False))
