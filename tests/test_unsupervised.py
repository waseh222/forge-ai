"""Exercise unlabeled models, portable revisions, data isolation and failure cases."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from forgeai import ML
from forgeai.portable import predict, validate
from forgeai.sdk import DISCOVER
from forgeai.store import load
from forgeai.training import read_csv, split

DATA = Path(__file__).resolve().parents[1] / "examples"
CASES = [
    ("clustering", "kmeans", {"n_clusters": 4}),
    ("dimensionality_reduction", "pca", {"n_components": 3}),
    ("anomaly_detection", "isolation_forest", {"contamination": 0.1}),
]


@pytest.mark.parametrize("task,family,options", CASES)
@pytest.mark.parametrize("dataset", ["sensors", "sensors-mixed"])
def test_portable_scoring(settings, dataset, task, family, options):
    m = ML(DATA / (dataset + ".csv"), task=task, settings=settings).train(model=family, **options)
    assert m.workflow == DISCOVER and m.selection is None and m.parameters == options
    doc, digest = load(settings.root, m.name)
    assert digest == m.revision and doc["estimator"] == family
    data = read_csv(m.path, None, settings.csv_limit, task)
    rows = list(data.groups) + [(None,) * len(data.names)]
    if dataset.endswith("mixed"):
        rows.append((77, None, 50, 0.4, "new"))
    actual = [predict(doc, dict(zip(data.names, r))) for r in rows]
    sample = dict(zip(data.names, rows[-1]))
    assert m.predict(sample) == actual[-1]
    with threadpool_limits(limits=1):
        if task == "clustering":
            np.testing.assert_array_equal(actual, m.native.predict(rows))
        elif task == "dimensionality_reduction":
            np.testing.assert_allclose(actual, m.native.transform(rows), rtol=1e-10, atol=1e-12)
            assert m.transform(sample) == actual[-1]
        else:
            np.testing.assert_allclose([x["score"] for x in actual], -m.native.score_samples(rows),
                                       rtol=1e-10, atol=1e-12)
            np.testing.assert_array_equal([x["is_anomaly"] for x in actual], m.native.predict(rows) == -1)
            assert m.anomaly_score(sample) == actual[-1]["score"]
    assert m.evaluate()["train_rows"] == 225 and m.evaluate()["test_rows"] == 75
    with pytest.raises(ValueError):
        m.predict({})
    with pytest.raises(ValueError):
        m.feature_importance()
    assert m.train(**options).revision == digest


@pytest.mark.parametrize("task,family,options", CASES)
def test_holdout_does_not_affect_fit(tmp_path, settings, task, family, options):
    path = tmp_path / "observations.csv"
    _, test = train_test_split(range(40), test_size=10, random_state=42)

    def fit(extreme):
        rows = ["level,heat,code"]
        for i in range(40):
            row = f"{i},{extreme},09" if i in test else f"{i},{i % 9},0{i % 3}"
            rows.extend([row, row])
        path.write_text("\n".join(rows))
        data = read_csv(path, None, settings.csv_limit, task, ["code"])
        a, _, b, _ = split(data, 42, 0.25)
        assert not set(a) & set(b) and len(b) == 20
        m = ML(path, task=task, categorical=["code"], settings=settings).train(**options)
        return load(settings.root, m.name)[0]

    first, second = fit(20), fit(9000)
    assert first["state"] == second["state"]
    assert first["fill"] == second["fill"]
    assert first["categories"] == {"code": ["00", "01", "02"]}
    assert first["dataset_sha256"] != second["dataset_sha256"]


@pytest.mark.parametrize("task,options", [
    ("clustering", {"n_clusters": True}), ("clustering", {"n_clusters": 1}),
    ("clustering", {"n_clusters": 65}), ("clustering", {"n_components": 2}),
    ("clustering", {"model": "pca"}), ("clustering", {"cv": 3}),
    ("dimensionality_reduction", {"n_components": 0}),
    ("dimensionality_reduction", {"n_components": 5}),
    ("dimensionality_reduction", {"tune": True}),
    ("anomaly_detection", {"contamination": 0.0}),
    ("anomaly_detection", {"contamination": 0.51}),
    ("anomaly_detection", {"contamination": float("nan")}),
    ("anomaly_detection", {"contamination": True}),
])
def test_invalid_training(task, options, settings):
    with pytest.raises(ValueError):
        ML(DATA / "sensors.csv", task=task, settings=settings).train(**options)
    assert not settings.root.exists()


@pytest.mark.parametrize("task,family,options", CASES)
def test_invalid_snapshot_and_atomic_failure(task, family, options, settings):
    model = ML(DATA / "sensors.csv", task=task, settings=settings).train()
    doc, revision = load(settings.root, model.name)
    with pytest.raises(ValueError):
        model.train(model="auto")
    assert load(settings.root, model.name)[1] == revision == model.revision
    with pytest.raises(ValueError):
        model.cross_validate()
    for key, value in (("classes", ["a"]), ("parameters", {}), ("estimator", "unknown"),
                       ("importance", {}), ("state", {}), ("task", "regression")):
        with pytest.raises(ValueError):
            validate({**doc, key: value})
    bad = deepcopy(doc)
    if task == "clustering":
        bad["state"]["centers"][0].pop()
    elif task == "dimensionality_reduction":
        bad["state"]["components"][0][0] = float("inf")
    else:
        bad["state"]["trees"][0][0]["left"] = 0
    with pytest.raises(ValueError):
        validate(bad)


def test_single_feature_and_undefined_silhouette(tmp_path, settings):
    path = tmp_path / "x.csv"
    path.write_text("x\n1\n2\n3\n4\n")
    model = ML(path, task="clustering", settings=settings).train(n_clusters=2)
    assert model.evaluate()["silhouette"] is None
    with pytest.raises(ValueError):
        model.train(n_clusters=3)
    with pytest.raises(ValueError):
        model.transform({"x": 3})
    with pytest.raises(ValueError):
        model.anomaly_score({"x": 3})
    with pytest.raises(ValueError):
        ML(path, settings=settings)
    with pytest.raises(ValueError):
        ML(path, "x", task="clustering", settings=settings)
    with pytest.raises(ValueError):
        ML(DATA / "dataset.csv", "label", settings=settings).train(n_clusters=3)
    path.write_text("x\n1\n1\n1\n1\n")
    with pytest.raises(ValueError, match="four distinct"):
        model.train()
