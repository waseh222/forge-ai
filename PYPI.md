# Forge AI ∞

Train local models from CSV files and serve saved predictions alongside SQLite resources in FastAPI. Export the training recipe or service as editable Python. Forge runs on CPU without provider keys.

## Install

```sh
python -m pip install "forgeai-local[ml,api]==0.5.0"
forge doctor
```

Use Python 3.11 or later in a fresh environment. The distribution name is `forgeai-local` and the Python import is `forgeai`. The optional extras `ml` and `api` can be installed separately.

## Train on feature-only data

```python
from forgeai import ML

model = ML("sensors-mixed.csv", task="clustering", name="groups").train(n_clusters=3)
print(model.evaluate())
print(model.predict({"level": 15, "load": None, "heat": 72, "vibration": 7, "mode": "idle"}))
```

Use the [example CSV](https://github.com/waseh222/forge-ai/blob/v0.5.0/examples/sensors-mixed.csv) or supply your own features. Version 0.5.0 adds K-Means, PCA and Isolation Forest alongside classification, regression, cross-validation, tuning, ensembles and feature importance. Anomaly scores describe unusual observations and require independent validation before use.

This is a local development preview. Use a trusted machine, private folders and non-sensitive data. Review [access controls](https://github.com/waseh222/forge-ai/blob/v0.5.0/SECURITY.md) before starting a server.

[Guide](https://github.com/waseh222/forge-ai/tree/v0.5.0) · [Worked examples](https://github.com/waseh222/forge-ai/tree/v0.5.0/examples) · [Validation and benchmarks](https://github.com/waseh222/forge-ai/blob/v0.5.0/benchmarks/README.md)
