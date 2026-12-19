"""Pure scikit-learn training recipe, also shipped verbatim in native exports."""
import csv
import hashlib
import io
import math
import warnings
from collections import Counter
from pathlib import Path

import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def read_csv(path, target, byte_limit):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Choose an existing local CSV file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(byte_limit + 1)
    if len(raw) > byte_limit:
        raise ValueError(f"CSV exceeds {byte_limit} bytes. Use a smaller representative sample.")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = [s.strip() for s in next(rows, [])]
    if (not 2 <= len(columns) <= 257 or len(set(columns)) != len(columns)
            or not all(1 <= len(s) <= 128 and s.isprintable() for s in columns)):
        raise ValueError("Provide unique nonempty headers, one target and 1–256 features.")
    if target not in columns:
        raise ValueError(f"Target {target!r} missing. Choose from {columns}.")
    index = columns.index(target)
    names = [s for s in columns if s != target]
    groups = {}
    count = 0
    for row in rows:
        if not row:
            continue
        line = rows.line_num
        if len(row) != len(columns):
            raise ValueError(f"CSV line {line}: expected {len(columns)} fields.")
        label = row.pop(index).strip()
        if not label or len(label) > 256 or not label.isprintable():
            raise ValueError(f"CSV line {line}: supply a label of 1–256 characters.")
        try:
            x = tuple(map(float, row))
        except ValueError as exc:
            raise ValueError(f"CSV line {line}: fill missing values and encode categorical features.") from exc
        if any(not math.isfinite(t) or abs(t) > 1e100 for t in x):
            raise ValueError(f"CSV line {line}: features must be finite numbers within ±1e100.")
        if x in groups and groups[x][0] != label:
            raise ValueError(f"CSV line {line}: identical features have conflicting labels. Review the data.")
        groups.setdefault(x, [label, 0])[1] += 1
        count += 1
        if count > 100_000 or count * len(names) > 2_000_000:
            raise ValueError("Use at most 100,000 rows and 2 million numeric cells.")
    frequencies = Counter(label for label, _ in groups.values())
    if not 2 <= len(frequencies) <= 64 or min(frequencies.values()) < 2:
        raise ValueError("Need 2–64 classes and at least two distinct feature rows per class.")
    try:
        labels = {label: float(label) for label in frequencies}
    except ValueError:
        labels = {}
    if labels:
        for j, name in enumerate(names):
            if all(x[j] == labels[y] for x, (y, _) in groups.items()):
                raise ValueError(f"Feature {name!r} copies the target. Remove it to avoid leakage.")
    return names, groups, hashlib.sha256(raw).hexdigest()


def fit(data, seed, test_size, max_workers):
    names, groups, digest = data
    # Split unique vectors by class, then restore their observation frequencies.
    # Repeated rows can never land on both sides of this split.
    by_class = {}
    for x, (label, _) in groups.items():
        by_class.setdefault(label, []).append(x)
    train, test = [], []
    for i, vectors in enumerate(by_class.values()):
        size = max(1, min(len(vectors) - 1, round(len(vectors) * test_size)))
        left, right = train_test_split(vectors, test_size=size, random_state=(seed + i) % 2**32)
        train.extend(left)
        test.extend(right)

    def expand(vectors):
        x, y = [], []
        for v in vectors:
            label, times = groups[v]
            x.extend([v] * times)
            y.extend([label] * times)
        return x, y

    x_train, y_train = expand(train)
    x_test, y_test = expand(test)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=seed))
    with threadpool_limits(limits=max_workers), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit(x_train, y_train)
        except ConvergenceWarning as exc:
            raise ValueError("Fit did not converge. Review scales, outliers and class counts.") from exc
    return model, x_test, y_test, len(y_train)


def evaluate(fitted):
    model, x, y, n_train = fitted
    predictions = model.predict(x)
    return dict(train_rows=n_train, test_rows=len(y),
                accuracy=float(accuracy_score(y, predictions)),
                macro_f1=float(f1_score(y, predictions, average="macro")))


def make_artifact(data, fitted, metrics, seed, test_size):
    scaler, classifier = fitted[0]
    return dict(format="forge-linear-v1", features=data[0], dataset_sha256=data[2],
                sklearn=sklearn.__version__, seed=seed, test_size=test_size, metrics=metrics,
                mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                classes=classifier.classes_.tolist(), weights=classifier.coef_.tolist(),
                intercept=classifier.intercept_.tolist())
