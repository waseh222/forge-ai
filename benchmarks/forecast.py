"""Compare fixed and selected forecasts with separate expanding-window scikit-learn code."""
import csv
import json
import os
import statistics
from datetime import datetime
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from fastapi.testclient import TestClient
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from compare import BASE, DATA, measure, paired
from forgeai import API, ML, Settings, __version__
from forgeai.store import load

CASES = {"weekly": (7, 14), "hourly": (24, 24), "walk": (7, 14)}
ALL = ("naive", "drift", "seasonal_naive", "lag_ridge")


def direct(y, family, horizon, lag):
    if family == "naive":
        return np.repeat(y[-1], horizon)
    if family == "drift":
        return y[-1] + np.arange(1, horizon + 1) * (y[-1] - y[0]) / (len(y) - 1)
    if family == "seasonal_naive":
        return y[-horizon:]
    x = np.stack([y[i-lag:i] for i in range(lag, len(y))])
    pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0, solver="svd")).fit(x, y[lag:])
    history = list(y[-lag:])
    for _ in range(horizon):
        history.append(pipe.predict([history[-lag:]])[0])
    return np.array(history[-horizon:])


def reference(path, model, horizon, lag):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    y = np.array([float(row["value"]) for row in rows])
    dates = [datetime.fromisoformat(row["time"]) for row in rows]
    assert len(set(np.diff(dates))) == 1
    development = y[:-horizon]
    folds = list(TimeSeriesSplit(n_splits=3, test_size=horizon).split(development))
    scores = {}
    with threadpool_limits(limits=1):
        for family in ALL if model == "auto" else [model]:
            scores[family] = [float(root_mean_squared_error(y[b], direct(y[a], family, horizon, lag)))
                              for a, b in folds]
        winner = min(scores, key=lambda key: statistics.mean(scores[key]))
        test = direct(development, winner, horizon, lag)
        future = direct(y, winner, horizon, lag)
        return dict(winner=winner, scores=scores, future=future, times=[
            dates[-1] + (dates[-1]-dates[-2])*i for i in range(1, horizon+1)],
            mae=float(mean_absolute_error(y[-horizon:], test)),
            rmse=float(root_mean_squared_error(y[-horizon:], test)))


def case(name, model, cfg):
    h, lag = CASES[name]
    path = DATA / (name + ".csv")
    opts = dict(model=model, horizon=h, season_length=h, lags=lag, cv=3)
    key = name + "_" + model
    build = lambda: ML(path, "value", task="forecasting", time_column="time", settings=cfg, name=key)
    train = lambda: build().train(**opts)
    ref = lambda: reference(path, model, h, lag)
    m, expected = train(), ref()
    assert m.selection["best_model"] == expected["winner"]
    for trial in m.selection["trials"]:
        np.testing.assert_allclose(trial["scores"], expected["scores"][trial["model"]], atol=1e-9, rtol=1e-9)
    for metric in ("mae", "rmse"):
        np.testing.assert_allclose(m.evaluate()[metric], expected[metric], atol=1e-9, rtol=1e-9)
    points = m.forecast()
    assert [datetime.fromisoformat(p["timestamp"]) for p in points] == expected["times"]
    np.testing.assert_allclose([p["prediction"] for p in points], expected["future"], atol=1e-9, rtol=1e-9)
    timings = paired(ref, train, 5)
    samples = dict(native_train=timings["native"], forge_train=timings["forge"])
    samples["forecast"] = [measure(m.forecast, 100) for _ in range(5)]
    samples["reload"] = [measure(lambda: load(cfg.root, key)) for _ in range(5)]
    if model == "auto":
        backtest = lambda: build().cross_validate(**opts)
        assert backtest() == m.selection
        samples["backtest"] = [measure(backtest) for _ in range(5)]
    app = API("Bench", settings=cfg).model(key)
    with TestClient(app.native, base_url=BASE) as client:
        def request():
            response = client.post("/forecast", json={"steps": h})
            response.raise_for_status()
            assert response.json()["forecast"] == points
        request()
        samples["post"] = [measure(request) for _ in range(20)]
    for kind, emit in (("trainer", lambda p: m.export_code(directory=p)), ("server", app.export_code)):
        emit(cfg.root / f"{key}_{kind}_warm")
        samples[kind] = [measure(lambda: emit(cfg.root / f"{key}_{kind}_{i}")) for i in range(3)]
    saved = cfg.root / "models" / key / (m.revision + ".json")
    return dict(revision=m.revision, bytes=saved.stat().st_size, metrics=m.evaluate(), selection=m.selection,
                forecast=points, samples_ms=samples, median_ms={k: statistics.median(v) for k, v in samples.items()})


if __name__ == "__main__":
    if "FORGE_TOKEN" in os.environ:
        raise SystemExit("Use a clean process with FORGE_TOKEN unset.")
    with TemporaryDirectory() as folder:
        cfg = Settings(root=folder)
        results = {name: {model: case(name, model, cfg) for model in (*ALL, "auto")} for name in CASES}
        print(json.dumps(dict(version=__version__, cases=results,
                              peak_working_set_bytes=getattr(psutil.Process().memory_info(), "peak_wset", None)),
                         indent=2, allow_nan=False))
