"""Data-only tabular inference. No third-party imports or object deserialization."""
import hashlib
import json
import math
import re
import struct
from pathlib import Path


if __package__:
    from .search_space import verify_report
else:  # Standalone export
    from search_space import verify_report


def number(value):
    return type(value) in (int, float) and abs(value) <= 1e200 and math.isfinite(value)


def vector(values, size):
    return isinstance(values, list) and len(values) == size and all(map(number, values))


def names(values, low, high):
    return (isinstance(values, list) and low <= len(values) <= high
            and all(isinstance(k, str) and k.strip() for k in values)
            and len(values) == len(set(values)))


def dimensions(doc):
    keys = doc["features"]
    if doc["format"] == "forge-linear-v1":
        if any(k in doc for k in ("task", "categories", "fill", "declared_categories")):
            raise ValueError
        return len(keys), len(keys)
    if doc["format"] not in ("forge-linear-v2", "forge-tabular-v3") or doc["task"] not in ("classification", "regression"):
        raise ValueError
    categories, fills = doc["categories"], doc["fill"]
    if not isinstance(categories, dict) or not isinstance(fills, dict) or fills.keys() != set(keys):
        raise ValueError
    declared = doc["declared_categories"]
    if (not names(declared, 0, len(keys)) or not set(declared) <= categories.keys()
            or not categories.keys() <= set(keys)):
        raise ValueError
    numeric = len(keys) - len(categories)
    width = numeric
    for k in keys:
        if k in categories:
            levels = categories[k]
            if not names(levels, 1, 256) or fills[k] not in levels:
                raise ValueError
            width += len(levels)
        elif not number(fills[k]) or abs(fills[k]) > 1e100:
            raise ValueError
    if width > 2048:
        raise ValueError
    return numeric, width


def validate_tree(doc, width):
    nodes = doc["tree"]
    max_depth = doc["selection"]["best_params"]["max_depth"]
    if not isinstance(nodes, list) or not 1 <= len(nodes) <= 2 ** (max_depth + 1) - 1:
        raise ValueError
    seen = set()
    pending = [(0, 0)]
    while pending:
        index, depth = pending.pop()
        if (type(index) is not int or not 0 <= index < len(nodes)
                or index in seen or depth > max_depth):
            raise ValueError
        seen.add(index)
        node = nodes[index]
        if not isinstance(node, dict):
            raise ValueError
        if set(node) == {"value"}:
            value = node["value"]
            if doc["task"] == "classification":
                if value not in doc["classes"]:
                    raise ValueError
            elif not number(value):
                raise ValueError
        else:
            if (set(node) != {"feature", "threshold", "left", "right"}
                    or type(node["feature"]) is not int or not 0 <= node["feature"] < width
                    or not number(node["threshold"])):
                raise ValueError
            pending.extend([(node["left"], depth + 1), (node["right"], depth + 1)])
    if len(seen) != len(nodes) or "weights" in doc or "intercept" in doc:
        raise ValueError


def validate(doc: dict) -> dict:
    try:
        if not names(doc["features"], 1, 256):
            raise ValueError
        numeric, width = dimensions(doc)
        metrics = doc["metrics"]
        if doc.get("task") == "regression":
            if doc["classes"] != []:
                raise ValueError
            height, minimum = 1, 2
            for key in ("mae", "rmse"):
                if not number(metrics[key]) or metrics[key] < 0:
                    raise ValueError
            if metrics["r2"] is not None and (not number(metrics["r2"]) or metrics["r2"] > 1):
                raise ValueError
        else:
            if not names(doc["classes"], 2, 64):
                raise ValueError
            minimum = len(doc["classes"])
            height = 1 if minimum == 2 else minimum
            for key in ("accuracy", "macro_f1"):
                if not number(metrics[key]) or not 0 <= metrics[key] <= 1:
                    raise ValueError
        if (not vector(doc["scale"], numeric) or any(v <= 0 for v in doc["scale"])
                or not vector(doc["mean"], numeric)):
            raise ValueError
        tree = False
        if doc["format"] == "forge-tabular-v3":
            verify_report(doc["task"], doc["selection"], metrics["train_rows"])
            tree = doc["selection"]["best_model"] == "tree"
        elif "selection" in doc:
            raise ValueError
        if tree:
            validate_tree(doc, width)
        elif ("tree" in doc or not vector(doc["intercept"], height)
                or not isinstance(doc["weights"], list) or len(doc["weights"]) != height
                or not all(vector(row, width) for row in doc["weights"])):
            raise ValueError
        if not re.fullmatch("[0-9a-f]{64}", doc["dataset_sha256"]):
            raise ValueError
        for key in ("train_rows", "test_rows"):
            if type(metrics[key]) is not int or metrics[key] < minimum:
                raise ValueError
    except (TypeError, KeyError, ValueError, OverflowError, IndexError) as exc:
        raise ValueError("Invalid tabular model schema. Restore a verified revision or retrain.") from exc
    return doc


def read_model(path, digest):
    path = Path(path)
    size = path.stat().st_size
    if size > 4 * 1024**2:
        raise ValueError("Model exceeds 4 MiB. Restore the original artifact.")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Model size or checksum mismatch. Restore the original artifact.")
    return validate(json.loads(raw))


def predict(doc, features: dict) -> str | float:
    keys = doc["features"]
    if not isinstance(features, dict) or features.keys() != set(keys):
        raise ValueError("Supply exactly the feature names listed in /schema.")
    categories = doc.get("categories", {})
    numeric, indicators = [], []
    # Iterate in CSV order, never in the sorted JSON dictionary order.
    for key in keys:
        value = features[key]
        if value is None and "fill" in doc:
            value = doc["fill"][key]
        if key in categories:
            if not isinstance(value, str) or not value.strip() or len(value) > 256 or not value.isprintable():
                raise ValueError(f"Use a nonempty category string or null for {key!r}.")
            value = value.strip()
            indicators.extend(float(value == level) for level in categories[key])
        else:
            if not number(value) or abs(value) > 1e100:
                raise ValueError(f"Use a finite JSON number within ±1e100 for {key!r}.")
            j = len(numeric)
            numeric.append((value - doc["mean"][j]) / doc["scale"][j])
    x = numeric + indicators
    if "tree" in doc:
        # sklearn routes on float32 inputs against double-precision thresholds.
        try:
            cast = struct.Struct(f"{len(x)}f")
            row = cast.unpack(cast.pack(*x))
        except (OverflowError, struct.error) as exc:
            raise ValueError("Tree inputs exceed the float32 range.") from exc
        if not all(map(math.isfinite, row)):
            raise ValueError("Tree inputs exceed the float32 range.")
        node = doc["tree"][0]
        for _ in range(11):
            if "value" in node:
                return node["value"]
            side = "left" if row[node["feature"]] <= node["threshold"] else "right"
            node = doc["tree"][node[side]]
        raise ValueError("Invalid tree depth.")
    scores = [b + sum(v * w for v, w in zip(x, row))
              for b, row in zip(doc["intercept"], doc["weights"])]
    if not all(map(math.isfinite, scores)):
        raise ValueError("Prediction overflow. Check the scale of each feature.")
    if doc.get("task") == "regression":
        return float(scores[0])
    index = int(scores[0] > 0) if len(scores) == 1 else scores.index(max(scores))
    return doc["classes"][index]
