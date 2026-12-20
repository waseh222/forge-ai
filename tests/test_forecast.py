"""Chronology, baseline arithmetic, state integrity and independent model checks."""
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from forgeai import ML
from forgeai.forecasting import forecast, read_series
from forgeai.portable import validate
from forgeai.sdk import BACKTEST, FORECAST
from forgeai.store import load

DATA = Path(__file__).resolve().parents[1] / "examples"


def series(settings, path=DATA / "weekly.csv"):
    return ML(path, "value", settings=settings, time_column="time", task="forecasting")


def write(path, values):
    start = date(2024, 2, 1)
    lines = [f"{v},{start + timedelta(days=i)}" for i, v in enumerate(values)]
    path.write_text("value,time\n" + "\n".join(lines), encoding="utf-8")
    return path


@pytest.mark.parametrize("model,expected", [
    ("naive", [29]*4), ("drift", [30, 31, 32, 33]), ("seasonal_naive", [28, 29, 28, 29])
])
def test_baselines(model, expected, settings, tmp_path):
    m = series(settings, write(tmp_path/"obs.csv", range(30)))
    m.train(model=model, horizon=4, season_length=2)
    results = m.forecast()
    assert [p["prediction"] for p in results] == expected == m.native.predict(4)
    assert results[0]["timestamp"] == "2024-03-02"
    assert m.forecast(2) == results[:2]
    assert m.evaluate()["naive_mae"] == 2.5
    assert m.evaluate()["train_rows"] == 26 and m.evaluate()["refit_rows"] == 30
    if model == "drift":
        assert m.evaluate()["rmse"] == 0


def test_read_only_and_holdout_isolation(settings, tmp_path):
    p = write(tmp_path/"obs.csv", list(range(70)))
    opts = dict(model="auto", horizon=7, lags=5, season_length=7, scoring="mae")
    m = series(settings, p)
    report = m.cross_validate(**opts)
    assert m.workflow == BACKTEST and report["train_sizes"] == [42, 49, 56]
    assert report["best_model"] == "drift" and not settings.root.exists()
    m.train(**opts)
    assert m.selection == report and m.workflow == FORECAST
    assert m.evaluate()["mae"] == 0 and m.forecast(1)[0]["prediction"] == 70
    first = m.revision
    write(p, list(range(63)) + [10000]*7)
    assert m.cross_validate(**opts) == report and m.revision == first
    m.train(**opts)
    assert m.selection == report and m.evaluate()["mae"] > 9000
    assert m.forecast(1)[0]["prediction"] > 10000
    assert forecast(load(settings.root, m.name, first)[0], 1)[0]["prediction"] == 70
    assert load(settings.root, m.name)[1] == m.revision


def test_recursive_lag_ridge(settings):
    path = DATA / "hourly.csv"
    m = series(settings, path).train(model="lag_ridge", horizon=24, lags=24)
    y = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1)

    def direct(history):
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0, solver="svd"))
        model.fit([history[i-24:i] for i in range(24, len(history))], history[24:])
        values = list(history[-24:])
        for _ in range(24):
            values.append(model.predict([values[-24:]])[0])
        return np.array(values[24:])

    folds = TimeSeriesSplit(n_splits=3, test_size=24).split(y[:-24])
    expected = [np.mean((direct(y[a]) - y[b])**2)**0.5 for a, b in folds]
    assert m.selection["trials"][0]["scores"] == pytest.approx(expected)
    assert m.evaluate()["mae"] == pytest.approx(np.abs(y[-24:] - direct(y[:-24])).mean())
    assert [p["prediction"] for p in m.forecast()] == pytest.approx(direct(y))
    assert m.forecast()[0]["timestamp"] == "2024-01-12T16:00:00Z"
    assert m.native[0].n_samples_seen_ == 256


def test_season_and_tie(settings, tmp_path):
    opts = dict(horizon=7, season_length=7)
    m = series(settings).train(**opts)
    assert m.selection["best_model"] == "seasonal_naive"
    assert m.evaluate()["rmse"] == 0
    first = m.revision
    assert m.train(**opts).revision == first
    constant = series(settings, write(tmp_path/"flat.csv", [3]*60)).train(**opts)
    assert constant.selection["best_model"] == "naive"
    assert constant.evaluate()["rmse"] == 0


@pytest.mark.parametrize("rows", [
    "time,value\n2024-02-30,1", "time,value\n2024-01-02,1\n2024-01-01,2",
    "time,value\n2024-01-01,1\n2024-01-01,2",
    "time,value\n2024-01-01,1\n2024-01-02,2\n2024-01-04,3",
    "time,value\n2024-01-01,1\n2024-01-02T00:00:00Z,2",
    "time,value\n2024-01-01,\n2024-01-02,1", "time,value\n2024-01-01,nan\n2024-01-02,1",
    "time,value,extra\n2024-01-01,1,x", "time,value\n2024-01-01,1,2"
])
def test_bad_data(rows, tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(rows)
    with pytest.raises(ValueError):
        read_series(path, "time", "value", 4096)


@pytest.mark.parametrize("options", [
    dict(horizon=0), dict(horizon=True), dict(horizon=90), dict(lags=0), dict(cv=1),
    dict(model="seasonal_naive"), dict(season_length=1), dict(scoring="accuracy"),
    dict(model="ridge"), dict(model="auto", tune=True), dict(n_clusters=2)
])
def test_invalid_options(settings, options):
    with pytest.raises(ValueError):
        series(settings).train(**options)
    assert not settings.root.exists()


def test_invalid_usage(settings):
    with pytest.raises(ValueError):
        ML(DATA/"weekly.csv", "value", task="forecasting", settings=settings)
    with pytest.raises(ValueError):
        ML(DATA/"dataset.csv", "label", settings=settings).train(horizon=1)
    with pytest.raises(ValueError):
        series(settings).forecast()
    m = series(settings).train(horizon=7)
    for n in [True, -1, 0, 8, 0.5, "1"]:
        with pytest.raises(ValueError):
            m.forecast(n)
    with pytest.raises(ValueError):
        m.feature_importance()
    with pytest.raises(ValueError):
        m.predict({})
    with pytest.raises(ValueError):
        m.train(horizon=100)
    assert load(settings.root, m.name)[1] == m.revision


def test_corrupt_forecaster(settings):
    m = series(settings).train(horizon=7, model="lag_ridge")
    doc, _ = load(settings.root, m.name)
    for corrupt in [
        lambda d: d.update(interval_seconds=-1),
        lambda d: d.update(last_timestamp="9999-12-31"),
        lambda d: d.update(estimator="invalid"),
        lambda d: d["selection"].update(best_score=1e25),
        lambda d: d["state"]["scale"].__setitem__(0, 0),
        lambda d: d["state"]["weights"].pop(),
        lambda d: d["metrics"].update(test_rows=0),
        lambda d: d["state"].update(intercept=float("inf")),
        lambda d: d["selection"]["train_sizes"].pop()
    ]:
        bad = deepcopy(doc)
        corrupt(bad)
        with pytest.raises(ValueError):
            validate(bad)
