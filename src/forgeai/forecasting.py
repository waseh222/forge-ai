"""Chronological univariate forecasting. Only training needs NumPy and scikit-learn."""
import csv
import hashlib
import io
import math
import re
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

FAMILIES = ("naive", "drift", "seasonal_naive", "lag_ridge")
FORMAT = "forge-forecast-v6"


@dataclass(frozen=True)
class Series:
    timestamps: list[str]
    values: list[float]
    interval: int
    digest: str
    time_column: str
    target: str


def options(model="default", horizon=1, lags=7, season_length=None, cv=3, scoring="rmse"):
    if model == "default":
        model = "auto"
    if model not in ("auto", *FAMILIES) or scoring not in ("rmse", "mae"):
        raise ValueError("Use auto, naive, drift, seasonal_naive or lag_ridge and scoring rmse or mae.")
    for name, value, low, high in (("horizon", horizon, 1, 365), ("lags", lags, 1, 128), ("cv", cv, 2, 10)):
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}.")
    if season_length is not None and (type(season_length) is not int or not 2 <= season_length <= 10000):
        raise ValueError("season_length must be an integer from 2 to 10000.")
    if model == "seasonal_naive" and season_length is None:
        raise ValueError("Supply season_length for seasonal_naive.")
    return dict(model=model, horizon=horizon, lags=lags, season_length=season_length, cv=cv, scoring=scoring)


def candidates(opts):
    if opts["model"] != "auto":
        return [opts["model"]]
    return [m for m in FAMILIES if m != "seasonal_naive" or opts["season_length"] is not None]


def origins(count, opts):
    h, folds = opts["horizon"], opts["cv"]
    models = candidates(opts)
    required = max(2, opts["lags"] + 2 if "lag_ridge" in models else 0,
                   opts["season_length"] if "seasonal_naive" in models else 0)
    first = count - (folds + 1) * h
    if first < required:
        raise ValueError(f"Need at least {required + (folds + 1) * h} observations for this forecast. "
                         "Reduce horizon, lags, season length or folds.")
    if "lag_ridge" in models and count * opts["lags"] > 4000000:
        raise ValueError("Lag matrix too large. Reduce lags or observations.")
    return list(range(first, count - h, h))


def parse_stamp(value):
    if not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}(?:T[0-9]{2}:[0-9]{2}:[0-9]{2}Z?)?", value):
        raise ValueError("Use YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS with optional trailing Z.")
    return datetime.fromisoformat(value)


def read_series(path, time_column, target, byte_limit):
    if (not all(isinstance(k, str) and 1 <= len(k) <= 128 and k.isprintable() and k == k.strip()
                for k in (time_column, target)) or time_column == target):
        raise ValueError("Supply distinct time_column and target names.")
    path = Path(path)
    if not path.is_file():
        raise ValueError("Choose a local time series CSV.")
    with path.open("rb") as file:
        raw = file.read(byte_limit + 1)
    if len(raw) > byte_limit:
        raise ValueError("Time series CSV exceeds the configured size limit.")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    names = [s.strip() for s in next(reader, [])]
    if len(names) != 2 or set(names) != {time_column, target}:
        raise ValueError("Provide exactly the time and target columns.")
    j = names.index(time_column)
    times, values = [], []
    interval = previous = None
    for row in reader:
        if not row:
            continue
        if len(row) != 2 or len(values) >= 100000:
            raise ValueError("Use two fields per row and at most 100000 observations.")
        stamp = row[j].strip()
        try:
            timestamp = parse_stamp(stamp)
            value = float(row[1-j])
        except ValueError as exc:
            raise ValueError(f"CSV line {reader.line_num}: invalid timestamp or missing numeric target. {exc}") from exc
        if not math.isfinite(value) or abs(value) > 1e50:
            raise ValueError("Use finite target values within ±1e50.")
        if previous is not None:
            if len(stamp) != len(times[0]):
                raise ValueError("Use a consistent timestamp format and time zone.")
            delta = int((timestamp - previous).total_seconds())
            if delta <= 0 or (interval is not None and delta != interval):
                raise ValueError(f"CSV line {reader.line_num}: timestamps must increase at a fixed interval.")
            interval = delta
        previous = timestamp
        times.append(stamp)
        values.append(value)
    if len(values) < 2:
        raise ValueError("Supply at least two observations.")
    return Series(times, values, interval, hashlib.sha256(raw).hexdigest(), time_column, target)


@dataclass(frozen=True)
class Baseline:
    family: str
    state: dict

    def predict(self, steps):
        if type(steps) is not int or not 1 <= steps <= 365:
            raise ValueError("Use 1 to 365 steps.")
        return project(self.family, self.state, steps)


def fit_state(y, family, opts):
    if family == "naive":
        return dict(last=y[-1]), None
    if family == "drift":
        return dict(last=y[-1], slope=(y[-1] - y[0]) / (len(y) - 1)), None
    if family == "seasonal_naive":
        return dict(history=y[-opts["season_length"]:]), None

    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    lag = opts["lags"]
    windows = np.lib.stride_tricks.sliding_window_view(np.asarray(y, dtype=float), lag + 1)
    native = make_pipeline(StandardScaler(), Ridge(alpha=1.0, solver="svd"))
    native.fit(windows[:, :-1], windows[:, -1])
    scale, ridge = native
    return dict(history=y[-lag:], mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                weights=ridge.coef_.tolist(), intercept=float(ridge.intercept_)), native


def project(family, state, steps):
    if family in ("naive", "drift"):
        result = [state["last"] + i * state.get("slope", 0.0) for i in range(1, steps + 1)]
    elif family == "seasonal_naive":
        history = state["history"]
        result = [history[i % len(history)] for i in range(steps)]
    else:
        history = list(state["history"])
        lag = len(history)
        for _ in range(steps):
            value = state["intercept"] + sum((v - m) / s * w for v, m, s, w in zip(
                history[-lag:], state["mean"], state["scale"], state["weights"], strict=True))
            history.append(value)
        result = history[lag:]
    if any(not math.isfinite(v) or abs(v) > 1e100 for v in result):
        raise ValueError("Unstable forecast. Reduce the horizon or use a baseline model.")
    return result


def errors(actual, predicted):
    delta = [x - y for x, y in zip(actual, predicted, strict=True)]
    return dict(mae=statistics.fmean(map(abs, delta)), rmse=math.sqrt(statistics.fmean(e*e for e in delta)))


def summarize(opts, cuts, scores):
    trials = [dict(model=m, scores=s, mean=statistics.fmean(s))
              for m, s in zip(candidates(opts), scores, strict=True)]
    best = min(trials, key=lambda trial: trial["mean"])
    return dict(options=opts, train_sizes=cuts, trials=trials, best_model=best["model"], best_score=best["mean"])


def backtest(data, opts, workers):
    from threadpoolctl import threadpool_limits

    cuts = origins(len(data.values), opts)
    scores = []
    with threadpool_limits(limits=workers):
        for family in candidates(opts):
            fold_scores = []
            for cut in cuts:
                state, _ = fit_state(data.values[:cut], family, opts)
                h = opts["horizon"]
                prediction = project(family, state, h)
                fold_scores.append(errors(data.values[cut:cut+h], prediction)[opts["scoring"]])
            scores.append(fold_scores)
    return summarize(opts, cuts, scores)


def fit(data, report, workers):
    """Score once at the final origin, then refit on every known observation."""
    from threadpoolctl import threadpool_limits

    opts, family = report["options"], report["best_model"]
    h = opts["horizon"]
    y = data.values
    with threadpool_limits(limits=workers):
        initial, _ = fit_state(y[:-h], family, opts)
        predicted = project(family, initial, h)
        baseline = errors(y[-h:], [y[-h-1]] * h)
        metrics = dict(train_rows=len(y)-h, test_rows=h, refit_rows=len(y),
                       **errors(y[-h:], predicted), naive_mae=baseline["mae"], naive_rmse=baseline["rmse"])
        state, native = fit_state(y, family, opts)
    if native is None:
        native = Baseline(family, {k: v.copy() if isinstance(v, list) else v for k, v in state.items()})
    return native, state, metrics


def artifact(data, report, fitted):
    import sklearn

    _, state, metrics = fitted
    doc = dict(format=FORMAT, task="forecasting", time_column=data.time_column, target=data.target,
               dataset_sha256=data.digest, sklearn=sklearn.__version__, estimator=report["best_model"],
               last_timestamp=data.timestamps[-1], interval_seconds=data.interval, parameters=report["options"],
               metrics=metrics, selection=report, state=state)
    validate(doc)
    return doc


def forecast(doc, steps=None):
    if doc.get("format") != FORMAT:
        raise ValueError("Use forecast with a forecasting model.")
    horizon = doc["parameters"]["horizon"]
    if steps is None:
        steps = horizon
    if type(steps) is not int or not 1 <= steps <= horizon:
        raise ValueError(f"steps must be an integer from 1 to the trained horizon ({horizon}).")
    last = doc["last_timestamp"]
    start = parse_stamp(last)
    values = project(doc["estimator"], doc["state"], steps)
    result = []
    for i, value in enumerate(values, 1):
        try:
            future = start + timedelta(seconds=i * doc["interval_seconds"])
        except OverflowError as exc:
            raise ValueError("Forecast exceeds the supported timestamp range.") from exc
        stamp = future.date().isoformat() if len(last) == 10 else future.isoformat().replace("+00:00", "Z")
        result.append(dict(timestamp=stamp, prediction=value))
    return result


def validate(doc):
    def number(x):
        return type(x) in (int, float) and abs(x) <= 1e101 and math.isfinite(x)

    def require(ok):
        if not ok:
            raise ValueError("Invalid forecast snapshot.")

    require(set(doc) == {"format", "task", "time_column", "target", "dataset_sha256", "sklearn",
                         "estimator", "last_timestamp", "interval_seconds", "parameters", "metrics",
                         "selection", "state"})
    require(doc["format"] == FORMAT and doc["task"] == "forecasting")
    require(re.fullmatch("[a-f0-9]{64}", doc["dataset_sha256"]))
    require(all(isinstance(doc[k], str) and 1 <= len(doc[k]) <= 128 and doc[k].isprintable()
                for k in ("time_column", "target", "sklearn")) and doc["time_column"] != doc["target"])
    interval = doc["interval_seconds"]
    require(type(interval) is int and 0 < interval <= 315537897599)
    require(isinstance(doc["last_timestamp"], str))
    require(len(doc["last_timestamp"]) != 10 or interval % 86400 == 0)
    opts = options(**doc["parameters"])
    require(opts == doc["parameters"])
    metrics, report = doc["metrics"], doc["selection"]
    require(set(metrics) == {"refit_rows", "train_rows", "test_rows", "mae", "rmse", "naive_mae", "naive_rmse"})
    count = metrics["refit_rows"]
    require(type(count) is int and 2 <= count <= 100000)
    require(type(metrics["test_rows"]) is int and type(metrics["train_rows"]) is int)
    require(metrics["test_rows"] == opts["horizon"] and metrics["train_rows"] == count - opts["horizon"])
    require(all(number(metrics[k]) and metrics[k] >= 0 for k in ("mae", "rmse", "naive_mae", "naive_rmse")))
    require(isinstance(report["trials"], list) and len(report["trials"]) == len(candidates(opts)))
    require(number(report["best_score"]) and all(number(t["mean"]) for t in report["trials"]))
    cuts = origins(count, opts)
    scores = [trial["scores"] for trial in report["trials"]]
    require(all(isinstance(row, list) and len(row) == len(cuts) and
                all(number(v) and v >= 0 for v in row) for row in scores))
    require(summarize(opts, cuts, scores) == report and doc["estimator"] == report["best_model"])
    family, state = doc["estimator"], doc["state"]
    require(isinstance(state, dict))
    if family in ("naive", "drift"):
        require(set(state) == ({"last"} if family == "naive" else {"last", "slope"}))
        require(all(number(v) for v in state.values()))
    else:
        ridge = family == "lag_ridge"
        keys = ["history", "mean", "scale", "weights"] if ridge else ["history"]
        size = opts["lags"] if ridge else opts["season_length"]
        require(set(state) == set(keys + (["intercept"] if ridge else [])))
        require(all(isinstance(state[k], list) and len(state[k]) == size and all(map(number, state[k]))
                    for k in keys))
        if ridge:
            require(number(state["intercept"]) and min(state["scale"]) > 0)
    forecast(doc)
    return doc
