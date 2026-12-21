# Forge AI ∞

Train local models from CSV files and serve saved predictions alongside SQLite resources in FastAPI. Export the training recipe or service as editable Python. Forge runs on CPU without provider keys.

## Install from PyPI

```sh
python -m pip install "forgeai-local[ml,api]==0.7.0"
forge doctor
```

Use Python 3.11 or later in a fresh environment. The distribution name is `forgeai-local` and the Python import is `forgeai`. The optional extras `ml` and `api` can be installed separately.

## Recommend and rank items

Download [interactions.csv](https://github.com/waseh222/forge-ai/raw/refs/tags/v0.7.0/examples/interactions.csv) into your working directory. Each row records one positive user–item interaction.

```python
from forgeai import ML

model = ML("interactions.csv", task="recommendation", name="catalog").train(k=3)
print(model.recommend("u1"))
print(model.rank("u1", ["orbit", "fern", "lunar"]))
print(model.evaluate())
model.create_site()
```

Known users receive item cosine scores. New users receive popularity scores. Previously seen items are filtered by default. Enter a user ID and optionally one candidate ID per line in the local playground. Saved models and exported servers contain interaction histories. Keep them private.

## Test a model in the browser

Call `model.create_site()` on a trained Forge model. It opens a local playground in the default browser. Use Ctrl+C to stop it, or pass `block=False` to get a handle with `url` and `close()`. To open a saved revision, use `forge site --model trained_model`.

## Forecast a time series

```python
from forgeai import ML

series = ML("hourly.csv", "value", task="forecasting", time_column="time")
series.train(horizon=24, lags=24, season_length=24)
print(series.selection["best_model"])
print(series.evaluate())
print(series.forecast(6))
series.create_site()
```

Download the [hourly CSV](https://github.com/waseh222/forge-ai/raw/refs/tags/v0.7.0/examples/hourly.csv) or use a two-column series with increasing ISO timestamps, constant spacing and finite numeric observations. Forge selects a forecaster on expanding training windows, evaluates the final horizon and refits on all observations. Output timestamps follow the last observed row.

## Train on feature-only data

```python
from forgeai import ML

model = ML("sensors-mixed.csv", task="clustering", name="groups").train(n_clusters=3)
print(model.evaluate())
print(model.predict({"level": 15, "load": None, "heat": 72, "vibration": 7, "mode": "idle"}))
```

Use the [example CSV](https://github.com/waseh222/forge-ai/blob/v0.7.0/examples/sensors-mixed.csv) or supply your own features. Forge also supports K-Means, PCA and Isolation Forest alongside classification, regression, cross-validation, tuning, ensembles and feature importance. Anomaly scores describe unusual observations and require independent validation before use.

This is a local development preview. Use a trusted machine, private folders and non-sensitive data. Review [access controls](https://github.com/waseh222/forge-ai/blob/v0.7.0/SECURITY.md) before starting a server.

[Guide](https://github.com/waseh222/forge-ai/tree/v0.7.0) · [Worked examples](https://github.com/waseh222/forge-ai/tree/v0.7.0/examples) · [Validation and benchmarks](https://github.com/waseh222/forge-ai/blob/v0.7.0/benchmarks/README.md)
