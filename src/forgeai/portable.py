"""Data-only linear classifier. No third-party imports or object deserialization."""
import hashlib
import json
import math
import re
from pathlib import Path


def number(value):
    return type(value) in (int, float) and abs(value) <= 1e200 and math.isfinite(value)


def vector(values, size):
    return isinstance(values, list) and len(values) == size and all(map(number, values))


def names(values, low, high):
    return (isinstance(values, list) and low <= len(values) <= high
            and all(isinstance(k, str) and k.strip() for k in values)
            and len(values) == len(set(values)))


def validate(doc: dict) -> dict:
    try:
        if doc["format"] != "forge-linear-v1" or not names(doc["features"], 1, 256):
            raise ValueError
        if not names(doc["classes"], 2, 64):
            raise ValueError
        width, classes = len(doc["features"]), len(doc["classes"])
        height = 1 if classes == 2 else classes
        if (not vector(doc["scale"], width) or min(doc["scale"]) <= 0
                or not vector(doc["mean"], width) or not vector(doc["intercept"], height)
                or not isinstance(doc["weights"], list) or len(doc["weights"]) != height
                or not all(vector(row, width) for row in doc["weights"])):
            raise ValueError
        if not re.fullmatch("[0-9a-f]{64}", doc["dataset_sha256"]):
            raise ValueError
        for key in ("accuracy", "macro_f1"):
            score = doc["metrics"][key]
            if not number(score) or not 0 <= score <= 1:
                raise ValueError
        for key in ("train_rows", "test_rows"):
            size = doc["metrics"][key]
            if type(size) is not int or size < classes:
                raise ValueError
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Invalid linear model schema. Restore a verified revision or retrain.") from exc
    return doc


def read_model(path, digest):
    with Path(path).open("rb") as stream:
        raw = stream.read(4 * 1024**2 + 1)
    if len(raw) > 4 * 1024**2 or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Model size or checksum mismatch. Restore the original artifact.")
    return validate(json.loads(raw))


def predict(doc, features: dict) -> str:
    keys = doc["features"]
    if not isinstance(features, dict) or features.keys() != set(keys):
        raise ValueError("Supply exactly the feature names listed in /schema.")
    if any(not number(v) or abs(v) > 1e100 for v in features.values()):
        raise ValueError("Features must be finite JSON numbers within ±1e100.")
    x = [(features[k] - m) / s for k, m, s in zip(keys, doc["mean"], doc["scale"])]
    scores = [b + sum(v * w for v, w in zip(x, row))
              for b, row in zip(doc["intercept"], doc["weights"])]
    if not all(map(math.isfinite, scores)):
        raise ValueError("Prediction overflow. Check the scale of each feature.")
    index = int(scores[0] > 0) if len(scores) == 1 else scores.index(max(scores))
    return doc["classes"][index]
