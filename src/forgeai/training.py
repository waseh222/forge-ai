"""Standalone, train-only preprocessing and model selection for tabular CSV data."""
import csv
import hashlib
import io
import math
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor,
                              VotingClassifier, VotingRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

if __package__:
    from .search_space import UNSUPERVISED, DEFAULTS, ENSEMBLES, EXTENDED, check_tree_budget, plan, summarize
else:  # Standalone export
    from search_space import UNSUPERVISED, DEFAULTS, ENSEMBLES, EXTENDED, check_tree_budget, plan, summarize

MISSING = {"", "?", "na", "n/a", "nan", "null"}


@dataclass
class Table:
    names: list[str]
    groups: dict
    digest: str
    task: str
    categorical: tuple[str, ...]


def parse_cell(text, force_text, line):
    text = text.strip()
    if text.lower() in MISSING:
        return None
    if not text.isprintable() or len(text) > 256:
        raise ValueError(f"CSV line {line}: use at most 256 printable characters per value.")
    if not force_text:
        try:
            value = float(text)
        except ValueError:
            return text
        if not math.isfinite(value) or abs(value) > 1e100:
            raise ValueError(f"CSV line {line}: supply finite numbers within ±1e100.")
        return value
    return text


def read_csv(path, target, byte_limit, task="classification", categorical=()):
    unlabeled = task in UNSUPERVISED
    if unlabeled and target is not None:
        raise ValueError("Omit the target and supply only feature columns for unsupervised training.")
    if not unlabeled and task not in ("classification", "regression"):
        raise ValueError("Unknown learning task.")
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Choose an existing local CSV file: {path}")
    size = path.stat().st_size
    if size > byte_limit:
        raise ValueError(f"CSV exceeds {byte_limit} bytes. Use a smaller representative sample.")
    with path.open("rb") as stream:
        raw = stream.read(size + 1)
    if len(raw) != size:
        raise ValueError("CSV size changed during loading. Retry with a stable input.")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    columns = [s.strip() for s in next(rows, [])]
    if (not 1 <= len(columns) - int(not unlabeled) <= 256 or len(set(columns)) != len(columns)
            or not all(1 <= len(s) <= 128 and s.isprintable() for s in columns)):
        raise ValueError("Provide unique nonempty headers and 1–256 features.")
    if not unlabeled and target not in columns:
        raise ValueError(f"Target {target!r} missing. Choose from {columns}.")
    index = None if unlabeled else columns.index(target)
    names = [s for s in columns if s != target]
    if (not isinstance(categorical, (list, tuple)) or any(k not in names for k in categorical)
            or len(set(categorical)) != len(categorical)):
        raise ValueError("categorical must list distinct feature names, excluding the target.")
    forced = set(categorical)
    groups = {}
    count = 0
    for row in rows:
        if not row:
            continue
        line = rows.line_num
        if len(row) != len(columns):
            raise ValueError(f"CSV line {line}: expected {len(columns)} fields.")
        label = None if unlabeled else parse_cell(row.pop(index), task == "classification", line)
        if not unlabeled and label is None:
            raise ValueError(f"CSV line {line}: missing target label. Targets cannot be imputed.")
        if task == "regression" and not isinstance(label, float):
            raise ValueError(f"CSV line {line}: regression needs a finite numeric target.")
        x = tuple(parse_cell(v, k in forced, line) for k, v in zip(names, row))
        if task == "classification" and x in groups and groups[x][0] != label:
            raise ValueError(f"CSV line {line}: identical features have conflicting labels. Review the data.")
        groups.setdefault(x, []).append(label)
        count += 1
        if count > 100_000 or count * len(names) > 2_000_000:
            raise ValueError("Use at most 100,000 rows and 2 million feature cells.")

    for j, name in enumerate(names):
        if groups and all(x[j] is None for x in groups):
            raise ValueError(f"Cannot encode entirely missing feature {name!r}. Remove it or supply values.")
    if unlabeled:
        if len(groups) < 4:
            raise ValueError("Unsupervised tasks need at least four distinct feature rows for a holdout.")
        return Table(names, groups, hashlib.sha256(raw).hexdigest(), task, tuple(categorical))
    if task == "classification":
        counts = Counter(ys[0] for ys in groups.values())
        if not 2 <= len(counts) <= 64 or min(counts.values()) < 2:
            raise ValueError("Need 2–64 classes and at least two distinct feature rows per class.")
    elif len(groups) < 4:
        raise ValueError("Regression needs at least four distinct feature rows for a holdout.")
    for j, name in enumerate(names):
        if all(copies_target(x[j], y) for x, ys in groups.items() for y in ys):
            raise ValueError(f"Feature {name!r} copies the target. Remove it to avoid leakage.")
    return Table(names, groups, hashlib.sha256(raw).hexdigest(), task, tuple(categorical))


def copies_target(value, label):
    if value is None:
        return False
    if value == label:
        return True
    try:
        return float(value) == float(label)
    except ValueError:
        return False


def split(data, seed, test_size):
    # Keep identical input vectors together, including repeated regression measurements.
    strata = {}
    for vector, labels in data.groups.items():
        key = labels[0] if data.task == "classification" else None
        strata.setdefault(key, []).append(vector)
    train, test = [], []
    minimum = 1 if data.task == "classification" else 2
    for i, vectors in enumerate(strata.values()):
        size = max(minimum, min(len(vectors) - minimum, round(len(vectors) * test_size)))
        left, right = train_test_split(vectors, test_size=size, random_state=(seed + i) % 2**32)
        train.extend(left)
        test.extend(right)

    def expand(vectors):
        x, y = [], []
        for v in vectors:
            labels = data.groups[v]
            x.extend([v] * len(labels))
            y.extend(labels)
        return x, y

    return *expand(train), *expand(test)


class TabularPreprocessor(TransformerMixin, BaseEstimator):
    """Keep list inputs usable and infer types exclusively from training rows."""

    def __init__(self, names, categorical=()):
        self.names = names
        self.categorical = categorical

    def fit(self, X, y=None):
        self.fit_transform(X, y)
        return self

    def fit_transform(self, X, y=None):
        self.n_samples_seen_ = len(X)
        self.n_features_in_ = len(self.names)
        self.numeric_, self.categorical_ = [], []
        width = 0
        for j, name in enumerate(self.names):
            values = {row[j] for row in X if row[j] is not None}
            if not values:
                raise ValueError(f"Feature {name!r} is entirely missing in training. Add observations or remove it.")
            if name in self.categorical or any(isinstance(v, str) for v in values):
                if any(not isinstance(v, str) for v in values):
                    raise ValueError(f"Mixed numbers and text in {name!r}. Declare it categorical to preserve codes.")
                if len(values) > 256:
                    raise ValueError(f"Too many categories in {name!r}. Use at most 256 distinct training values.")
                self.categorical_.append(j)
                width += len(values)
            else:
                self.numeric_.append(j)
                width += 1
        if width > 2048 or width * len(X) > 4_000_000:
            raise ValueError("Encoded data too large. Reduce categories, columns or rows.")
        branches = []
        if self.numeric_:
            numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            branches.append(("numeric", numeric, self.numeric_))
        if self.categorical_:
            category = make_pipeline(SimpleImputer(strategy="most_frequent", missing_values=None),
                                     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            branches.append(("category", category, self.categorical_))
        self.width_ = width
        self.transformer_ = ColumnTransformer(branches)
        return self.transformer_.fit_transform(self._array(X))

    def _array(self, X):
        values = np.array(X, dtype=object, copy=True)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("Use the original feature order and column count.")
        if values.shape[0] * self.width_ > 4_000_000:
            raise ValueError("Encoded data too large. Predict smaller batches.")
        for j in self.numeric_:
            if any(isinstance(v, str) for v in values[:, j]):
                raise ValueError(f"Text in numeric feature {self.names[j]!r}. Check values or declare it categorical.")
            values[:, j] = values[:, j].astype(float)
        return values

    def transform(self, X):
        return self.transformer_.transform(self._array(X))

    def snapshot(self):
        fitted = self.transformer_.named_transformers_
        fills, categories = {}, {}
        means, scales = [], []
        if self.numeric_:
            imputer, scaler = fitted["numeric"]
            means, scales = scaler.mean_.tolist(), scaler.scale_.tolist()
            fills.update((self.names[j], float(v)) for j, v in zip(self.numeric_, imputer.statistics_))
        if self.categorical_:
            imputer, encoder = fitted["category"]
            for j, value, levels in zip(self.categorical_, imputer.statistics_, encoder.categories_):
                fills[self.names[j]] = str(value)
                categories[self.names[j]] = levels.tolist()
        return dict(fill=fills, categories=categories, mean=means, scale=scales)


def estimator_for(task, seed, family, params):
    classification = task == "classification"
    if family == "random_forest":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(random_state=seed, n_jobs=1, max_depth=5, **params)
    if family == "gradient_boosting":
        cls = GradientBoostingClassifier if classification else GradientBoostingRegressor
        return cls(random_state=seed, max_depth=3, learning_rate=0.1, **params)
    if family == "ensemble":
        members = [(key, estimator_for(task, seed, key, params))
                   for key in ("random_forest", "gradient_boosting")]
        if classification:
            return VotingClassifier(members, voting="soft", n_jobs=1)
        return VotingRegressor(members, n_jobs=1)
    if family == "tree":
        cls = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
        return cls(random_state=seed, **params)
    if family == "ridge":
        return Ridge(solver="lsqr", tol=1e-9, **params)
    if family == "logistic":
        return LogisticRegression(max_iter=1000, random_state=seed, **params)
    raise ValueError("Unsupported model family.")


def fold_indices(x, y, task, cv, seed):
    """Split distinct vectors, then restore every observation in its assigned fold."""
    grouped = {}
    for i, vector in enumerate(x):
        grouped.setdefault(vector, []).append(i)
    groups = list(grouped.values())
    if task == "classification":
        labels = [y[indices[0]] for indices in groups]
        if min(Counter(labels).values()) < cv:
            raise ValueError(f"Need at least {cv} distinct training vectors per class after holdout. Reduce cv.")
        splitter = StratifiedKFold(cv, shuffle=True, random_state=seed).split(range(len(groups)), labels)
    else:
        if len(groups) < cv or len(groups) - math.ceil(len(groups) / cv) < 2:
            raise ValueError("Insufficient distinct training vectors for regression folds. Adjust cv or add data.")
        splitter = KFold(cv, shuffle=True, random_state=seed).split(range(len(groups)))

    def expand(indices):
        return [i for group in indices for i in groups[group]]

    for train, validation in splitter:
        yield expand(train), expand(validation)


def score_fold(metric, actual, predicted):
    if metric == "macro_f1":
        return float(f1_score(actual, predicted, average="macro"))
    function = {"accuracy": accuracy_score, "mae": mean_absolute_error,
                "rmse": root_mean_squared_error}[metric]
    return float(function(actual, predicted))


def cross_validate(data, seed, test_size, max_workers, **options):
    """Search only the development rows. The outer holdout is never scored here."""
    options, candidates = plan(data.task, **options)
    x, y, _, _ = split(data, seed, test_size)
    classes = len(set(y)) if data.task == "classification" else 0
    for candidate in candidates:
        if candidate["model"] in ENSEMBLES:
            check_tree_budget(candidate["model"], candidate["params"]["n_estimators"], classes)
    scores = [[] for _ in candidates]
    sizes = []
    folds = fold_indices(x, y, data.task, options["cv"], seed)
    with threadpool_limits(limits=max_workers), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for fold, (train, validation) in enumerate(folds, start=1):
            y_train = [y[i] for i in train]
            y_valid = [y[i] for i in validation]
            if data.task == "regression" and len(set(y_train)) < 2:
                raise ValueError(f"Fold {fold} has constant training targets. Review data or change cv.")
            # All candidates share this fold's fitted transformation, never another fold's.
            prep = TabularPreprocessor(data.names, data.categorical)
            try:
                x_train = prep.fit_transform([x[i] for i in train])
                x_valid = prep.transform([x[i] for i in validation])
            except ValueError as exc:
                raise ValueError(f"Fold {fold}: {exc}") from exc
            sizes.append(len(validation))
            for trial, candidate in enumerate(candidates):
                estimator = estimator_for(data.task, seed, candidate["model"], candidate["params"])
                try:
                    estimator.fit(x_train, y_train)
                    scores[trial].append(score_fold(options["scoring"], y_valid, estimator.predict(x_valid)))
                except (ValueError, ConvergenceWarning, ArithmeticError) as exc:
                    raise ValueError(f"Fold {fold}, {candidate}: {exc}. Check scales or narrow the grid.") from exc
    return summarize(options, candidates, scores, sizes)


def fit(data, seed, test_size, max_workers, selection=None):
    x_train, y_train, x_test, y_test = split(data, seed, test_size)
    if data.task == "regression" and len(set(y_train)) < 2:
        raise ValueError("Regression training targets are constant. Review the target or split.")
    family = selection["best_model"] if selection else DEFAULTS[data.task]
    params = selection["best_params"] if selection else {}
    if family in ENSEMBLES:
        check_tree_budget(family, params["n_estimators"], len(set(y_train)) if data.task == "classification" else 0)
    estimator = estimator_for(data.task, seed, family, params)
    model = make_pipeline(TabularPreprocessor(data.names, data.categorical), estimator)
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
    result = dict(train_rows=n_train, test_rows=len(y))
    if not hasattr(model[-1], "classes_"):
        result.update(mae=float(mean_absolute_error(y, predictions)),
                      rmse=float(root_mean_squared_error(y, predictions)),
                      r2=float(r2_score(y, predictions)) if len(set(y)) > 1 else None)
    else:
        result.update(accuracy=float(accuracy_score(y, predictions)),
                      macro_f1=float(f1_score(y, predictions, average="macro")))
    return result


def feature_summary(pipeline):
    """Aggregate numeric and one-hot importances back to the original CSV columns."""
    prep, estimator = pipeline
    if isinstance(estimator, (VotingClassifier, VotingRegressor)):
        method = "mean_member_impurity"
        scores = np.mean([part.feature_importances_ for part in estimator.estimators_], axis=0)
    elif hasattr(estimator, "coef_"):
        method = "mean_absolute_coefficient"
        scores = np.mean(np.abs(np.atleast_2d(estimator.coef_)), axis=0)
    else:
        method = "impurity_decrease"
        scores = estimator.feature_importances_
    groups = list(prep.numeric_)
    if prep.categorical_:
        levels = prep.transformer_.named_transformers_["category"][-1].categories_
        for j, values in zip(prep.categorical_, levels, strict=True):
            groups.extend([j] * len(values))
    values = dict.fromkeys(prep.names, 0.0)
    for j, score in zip(groups, scores, strict=True):
        values[prep.names[j]] += float(score)
    total = math.fsum(values.values())
    if total:
        values = {key: val / total for key, val in values.items()}
    return {"method": method, "values": values}


def permutation_scores(pipeline, data, seed, test_size, max_workers, repeats):
    """Shuffle original columns on post-fit holdout rows, never during selection."""
    from sklearn.inspection import permutation_importance
    if type(repeats) is not int or not 1 <= repeats <= 20:
        raise ValueError("Choose 1–20 permutation repeats.")
    _, _, x, y = split(data, seed, test_size)
    metric = "f1_macro" if data.task == "classification" else "neg_root_mean_squared_error"
    with threadpool_limits(limits=max_workers):
        result = permutation_importance(pipeline, np.asarray(x, dtype=object), y, scoring=metric,
                                        n_repeats=repeats, random_state=seed, n_jobs=1)
    return dict(zip(data.names, result.importances_mean.tolist(), strict=True))


def tree_nodes(estimator, probabilities=False):
    """Export only routing and leaf outputs, without fitted Python objects."""
    tree = estimator.tree_
    nodes = []
    for i in range(tree.node_count):
        if tree.children_left[i] == -1:
            value = tree.value[i, 0]
            if probabilities:
                result = value.tolist()
            elif hasattr(estimator, "classes_"):
                result = str(estimator.classes_[np.argmax(value)])
            else:
                result = float(value[0])
            nodes.append({"value": result})
        else:
            nodes.append(dict(feature=int(tree.feature[i]), threshold=float(tree.threshold[i]),
                              left=int(tree.children_left[i]), right=int(tree.children_right[i])))
    return nodes


def ensemble_snapshot(estimator):
    """Store leaf probability vectors for bagging and additive raw scores for boosting."""
    if isinstance(estimator, (VotingClassifier, VotingRegressor)):
        forest, booster = estimator.estimators_
    elif isinstance(estimator, (RandomForestClassifier, RandomForestRegressor)):
        forest, booster = estimator, None
    else:
        forest, booster = None, estimator
    parts = {}
    if forest is not None:
        classification = hasattr(forest, "classes_")
        parts["forest"] = [tree_nodes(tree, probabilities=classification) for tree in forest.estimators_]
    if booster is not None:
        if hasattr(booster, "classes_"):
            priors = booster.init_.class_prior_
            if len(priors) == 2:
                base = [math.log(priors[1] / (1.0 - priors[1]))]
            else:
                logs = np.log(priors)
                base = (logs - np.mean(logs)).tolist()
        else:
            base = [float(booster.init_.constant_.item())]
        parts["boosting"] = dict(base=base, rate=booster.learning_rate,
                                 stages=[[tree_nodes(t) for t in stage] for stage in booster.estimators_])
    return parts


def make_artifact(data, fitted, metrics, seed, test_size, selection=None):
    prep, estimator = fitted[0]
    doc = dict(format="forge-linear-v2", task=data.task, features=data.names,
               declared_categories=list(data.categorical), dataset_sha256=data.digest,
               sklearn=sklearn.__version__, seed=seed, test_size=test_size, metrics=metrics,
               classes=estimator.classes_.tolist() if data.task == "classification" else [], **prep.snapshot())
    if selection is not None:
        doc.update(format="forge-tabular-v3", selection=selection)
        if selection["options"]["model"] in EXTENDED:
            doc.update(format="forge-tabular-v4", importance=feature_summary(fitted[0]))
    if selection and selection["best_model"] in ENSEMBLES:
        doc["ensemble"] = ensemble_snapshot(estimator)
    elif isinstance(estimator, (DecisionTreeClassifier, DecisionTreeRegressor)):
        doc["tree"] = tree_nodes(estimator)
    else:
        doc.update(weights=np.atleast_2d(estimator.coef_).tolist(),
                   intercept=np.atleast_1d(estimator.intercept_).tolist())
    return doc
