"""Data-only tabular inference. No third-party imports or object deserialization."""
import hashlib
import json
import math
import re
import struct
from pathlib import Path


if __package__:
    from .search_space import ENSEMBLES, EXTENDED, UNSUPERVISED, check_tree_budget, unsupervised_options, verify_report
else:  # Standalone export
    from search_space import ENSEMBLES, EXTENDED, UNSUPERVISED, check_tree_budget, unsupervised_options, verify_report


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
    if doc["format"] == "forge-tabular-v5":
        if doc["task"] not in UNSUPERVISED:
            raise ValueError
    elif doc["format"] not in ("forge-linear-v2", "forge-tabular-v3", "forge-tabular-v4") or doc["task"] not in ("classification", "regression"):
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


def validate_tree(nodes, width, max_depth, classes=(), probabilities=False):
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
            if probabilities:
                if (not vector(value, len(classes)) or any(v < 0 or v > 1 for v in value)
                        or not math.isclose(sum(value), 1.0, abs_tol=1e-10)):
                    raise ValueError
            elif classes:
                if value not in classes:
                    raise ValueError
            elif not number(value):
                raise ValueError
        else:
            if (set(node) != {"feature", "threshold", "left", "right"}
                    or type(node["feature"]) is not int or not 0 <= node["feature"] < width
                    or not number(node["threshold"])):
                raise ValueError
            pending.extend([(node["left"], depth + 1), (node["right"], depth + 1)])
    if len(seen) != len(nodes):
        raise ValueError


def validate_ensemble(doc, width, family):
    count = doc["selection"]["best_params"]["n_estimators"]
    classes = doc["classes"]
    check_tree_budget(family, count, len(classes))
    parts = doc["ensemble"]
    keys = {"random_forest": {"forest"}, "gradient_boosting": {"boosting"},
            "ensemble": {"forest", "boosting"}}
    if not isinstance(parts, dict) or set(parts) != keys[family]:
        raise ValueError
    if "forest" in parts:
        forest = parts["forest"]
        if not isinstance(forest, list) or len(forest) != count:
            raise ValueError
        for tree in forest:
            validate_tree(tree, width, 5, classes, bool(classes))
    if "boosting" in parts:
        boost = parts["boosting"]
        columns = len(classes) if len(classes) > 2 else 1
        if (not isinstance(boost, dict) or set(boost) != {"stages", "base", "rate"}
                or not vector(boost["base"], columns) or boost["rate"] != 0.1
                or not isinstance(boost["stages"], list) or len(boost["stages"]) != count):
            raise ValueError
        for stage in boost["stages"]:
            if not isinstance(stage, list) or len(stage) != columns:
                raise ValueError
            for tree in stage:
                validate_tree(tree, width, 3)


def validate_importance(doc, family):
    expected = {"logistic": "mean_absolute_coefficient", "ridge": "mean_absolute_coefficient",
                "ensemble": "mean_member_impurity"}.get(family, "impurity_decrease")
    summary = doc["importance"]
    values = summary["values"]
    if (summary["method"] != expected or not isinstance(values, dict)
            or set(values) != set(doc["features"])
            or any(not number(v) or not 0 <= v <= 1 for v in values.values())):
        raise ValueError
    total = math.fsum(values.values())
    if total and not math.isclose(total, 1, abs_tol=1e-10):
        raise ValueError


def validate_unsupervised(doc, width):
    task, state, params = doc["task"], doc["state"], doc["parameters"]
    metrics = doc["metrics"]
    train, test = metrics["train_rows"], metrics["test_rows"]
    if (doc["classes"] != [] or not isinstance(state, dict) or not isinstance(params, dict)
            or any(k in doc for k in ("selection", "tree", "weights", "intercept", "ensemble", "importance"))
            or type(train) is not int or type(test) is not int or min(train, test) < 2 or train + test > 100000
            or doc["estimator"] != UNSUPERVISED[task] or params != unsupervised_options(task, **params)):
        raise ValueError

    def bounded(value, low=0, high=1):
        return number(value) and low <= value <= high

    def matrix(rows, n):
        return isinstance(rows, list) and len(rows) == n and all(vector(r, width) for r in rows)

    if task == "clustering":
        k = params["n_clusters"]
        silhouette = metrics["silhouette"]
        if (set(state) != {"centers"} or k > train or not matrix(state["centers"], k)
                or (silhouette is not None and not bounded(silhouette, -1))
                or not bounded(metrics["inertia"], high=1e200)
                or not bounded(metrics["mean_squared_distance"], high=1e200)):
            raise ValueError
    elif task == "dimensionality_reduction":
        n = params["n_components"]
        ratios = state["variance_ratios"]
        if (set(state) != {"center", "components", "variance_ratios"} or n > min(train - 1, width)
                or not vector(state["center"], width) or not matrix(state["components"], n)
                or not vector(ratios, n) or min(ratios) < 0 or sum(ratios) > 1 + 1e-10
                or not number(metrics["explained_variance_ratio"])
                or not math.isclose(sum(ratios), metrics["explained_variance_ratio"], abs_tol=1e-10)
                or not bounded(metrics["reconstruction_mse"], high=1e200)):
            raise ValueError
        for row in state["components"]:
            if not math.isclose(math.hypot(*row), 1.0, abs_tol=1e-9):
                raise ValueError
    else:
        count = metrics["anomaly_count"]
        samples = min(train, 128)
        norm = 1 if samples == 2 else 2 * (math.log(samples - 1) + 0.5772156649015329 - (samples - 1) / samples)
        if (set(state) != {"trees", "normalizer", "threshold"}
                or not isinstance(state["trees"], list) or len(state["trees"]) != 48
                or not bounded(state["threshold"]) or not state["threshold"]
                or not number(state["normalizer"]) or not math.isclose(state["normalizer"], norm)
                or type(count) is not int or not 0 <= count <= test
                or not bounded(metrics["mean_anomaly_score"]) or not bounded(metrics["anomaly_rate"])
                or metrics["anomaly_rate"] != count / test):
            raise ValueError
        for tree in state["trees"]:
            validate_tree(tree, width, math.ceil(math.log2(samples)))
            if any(not bounded(node["value"], 0, 17) for node in tree if "value" in node):
                raise ValueError


def predict_unsupervised(doc, row):
    state = doc["state"]
    if doc["task"] == "clustering":
        centers = state["centers"]
        return min(range(len(centers)), key=lambda i: math.dist(row, centers[i]))
    if doc["task"] == "dimensionality_reduction":
        centered = [v - mean for v, mean in zip(row, state["center"])]
        result = [sum(a * b for a, b in zip(centered, axis)) for axis in state["components"]]
        if not all(map(math.isfinite, result)):
            raise ValueError("PCA projection overflow. Check input scale.")
        return result
    depth = 0.0
    for tree in state["trees"]:
        depth += leaf(tree, row)
    score = 2.0 ** (-depth / (len(state["trees"]) * state["normalizer"]))
    # Treat roundoff at the training percentile as a tie.
    threshold = state["threshold"]
    if math.isclose(score, threshold, rel_tol=1e-15):
        score = threshold
    return {"score": score, "is_anomaly": score > threshold}


def validate(doc: dict) -> dict:
    try:
        if isinstance(doc, dict) and doc.get("format") == "forge-recommend-v7":
            if __package__:
                from .recommendation import validate as validate_recommender
            else:
                from recommendation import validate as validate_recommender
            return validate_recommender(doc)
        if isinstance(doc, dict) and doc.get("format") == "forge-forecast-v6":
            if __package__:
                from .forecasting import validate as validate_series
            else:
                from forecasting import validate as validate_series
            return validate_series(doc)
        if not names(doc["features"], 1, 256):
            raise ValueError
        numeric, width = dimensions(doc)
        metrics = doc["metrics"]
        if doc["format"] == "forge-tabular-v5":
            if (not vector(doc["scale"], numeric) or any(v <= 0 for v in doc["scale"])
                    or not vector(doc["mean"], numeric) or not re.fullmatch("[0-9a-f]{64}", doc["dataset_sha256"])):
                raise ValueError
            validate_unsupervised(doc, width)
            return doc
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
        family = None
        v4 = doc["format"] == "forge-tabular-v4"
        if v4 or doc["format"] == "forge-tabular-v3":
            report = doc["selection"]
            verify_report(doc["task"], report, metrics["train_rows"])
            family = report["best_model"]
            if v4 != (report["options"]["model"] in EXTENDED):
                raise ValueError
        elif "selection" in doc:
            raise ValueError
        if v4:
            validate_importance(doc, family)
        elif "importance" in doc:
            raise ValueError
        if (("tree" in doc) != (family == "tree")
                or ("ensemble" in doc) != (family in ENSEMBLES)):
            raise ValueError
        if family == "tree" or family in ENSEMBLES:
            if "weights" in doc or "intercept" in doc:
                raise ValueError
            if family == "tree":
                validate_tree(doc["tree"], width, report["best_params"]["max_depth"], doc["classes"])
            else:
                validate_ensemble(doc, width, family)
        elif (not vector(doc["intercept"], height)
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


def leaf(nodes, row):
    node = nodes[0]
    for _ in range(11):
        if "value" in node:
            return node["value"]
        side = "left" if row[node["feature"]] <= node["threshold"] else "right"
        node = nodes[node[side]]
    raise ValueError("Invalid tree depth.")


def probabilities(scores):
    # Stable binary sigmoid or multiclass softmax for soft voting.
    if len(scores) == 1:
        z = math.exp(-abs(scores[0]))
        positive = (1 if scores[0] >= 0 else z) / (1 + z)
        return [1 - positive, positive]
    maximum = max(scores)
    exp = [math.exp(s - maximum) for s in scores]
    total = sum(exp)
    return [v / total for v in exp]


def predict_ensemble(parts, row, classes):
    forest = parts.get("forest")
    boost = parts.get("boosting")
    if forest:
        leaves = [leaf(tree, row) for tree in forest]
        if classes:
            votes = [sum(values) / len(forest) for values in zip(*leaves)]
        else:
            votes = [sum(leaves) / len(forest)]
    if boost:
        scores = list(boost["base"])
        for stage in boost["stages"]:
            for j, tree in enumerate(stage):
                scores[j] += boost["rate"] * leaf(tree, row)
        if not forest:
            if classes and len(scores) == 1:
                return classes[int(scores[0] >= 0)]
            votes = scores
        else:
            other = probabilities(scores) if classes else scores
            votes = [(a + b) / 2 for a, b in zip(votes, other, strict=True)]
    return classes[votes.index(max(votes))] if classes else float(votes[0])


def predict(doc, features: dict) -> str | float | int | list[float] | dict:
    if doc.get("format") == "forge-recommend-v7":
        raise ValueError("Use recommend(user_id) or rank(user_id, candidates).")
    if doc.get("task") == "forecasting":
        raise ValueError("Use forecast(steps) for a time series.")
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
    if doc.get("task") in ("clustering", "dimensionality_reduction"):
        if not all(map(math.isfinite, x)):
            raise ValueError("Non-finite transformed features. Check input scale.")
        return predict_unsupervised(doc, x)
    if "tree" in doc or "ensemble" in doc or doc.get("task") == "anomaly_detection":
        # sklearn routes on float32 inputs against double-precision thresholds.
        try:
            cast = struct.Struct(f"{len(x)}f")
            row = cast.unpack(cast.pack(*x))
        except (OverflowError, struct.error) as exc:
            raise ValueError("Tree inputs exceed the float32 range.") from exc
        if not all(map(math.isfinite, row)):
            raise ValueError("Tree inputs exceed the float32 range.")
        if doc.get("task") == "anomaly_detection":
            return predict_unsupervised(doc, row)
        if "ensemble" in doc:
            return predict_ensemble(doc["ensemble"], row, doc["classes"])
        return leaf(doc["tree"], row)
    scores = [b + sum(v * w for v, w in zip(x, row))
              for b, row in zip(doc["intercept"], doc["weights"])]
    if not all(map(math.isfinite, scores)):
        raise ValueError("Prediction overflow. Check the scale of each feature.")
    if doc.get("task") == "regression":
        return float(scores[0])
    index = int(scores[0] > 0) if len(scores) == 1 else scores.index(max(scores))
    return doc["classes"][index]
