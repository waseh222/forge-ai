"""Target-free tabular training, development-only preprocessing and held-out diagnostics."""
import warnings

import numpy as np
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

if __package__:
    from .training import TabularPreprocessor, split, tree_nodes
    from .search_space import UNSUPERVISED, unsupervised_options
else:  # Standalone export
    from training import TabularPreprocessor, split, tree_nodes
    from search_space import UNSUPERVISED, unsupervised_options


def fit(data, seed, test_size, max_workers, options):
    options = unsupervised_options(data.task, **options)
    x, _, holdout, _ = split(data, seed, test_size)
    prep = TabularPreprocessor(data.names, data.categorical)
    with threadpool_limits(limits=max_workers), warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        train = prep.fit_transform(x)
        test = prep.transform(holdout)
        if not np.isfinite(train).all() or not np.isfinite(test).all():
            raise ValueError("Non-finite encoded features. Check input scale.")
        if not np.any(np.ptp(train, axis=0)):
            raise ValueError("No variation after preprocessing. Supply distinct training values.")
        if data.task == "clustering":
            if options["n_clusters"] > len(train):
                raise ValueError("n_clusters exceeds the number of training rows.")
            estimator = KMeans(**options, random_state=seed, n_init=10, algorithm="lloyd")
        elif data.task == "dimensionality_reduction":
            if options["n_components"] > min(len(train) - 1, prep.width_):
                raise ValueError("n_components must fit the encoded width and be below the training row count.")
            estimator = PCA(**options, svd_solver="full")
        else:
            estimator = IsolationForest(**options, random_state=seed, n_estimators=48,
                                        max_samples=min(128, len(train)), n_jobs=1)
        try:
            estimator.fit(train)
        except ConvergenceWarning as exc:
            raise ValueError("Too few distinct encoded observations. Reduce n_clusters.") from exc
        except np.linalg.LinAlgError as exc:
            raise ValueError("Matrix decomposition failed. Check numeric scale.") from exc
    return make_pipeline(prep, estimator), test, len(train), seed, max_workers


def evaluate(fitted):
    pipeline, test, count, seed, workers = fitted
    estimator = pipeline[-1]
    result = dict(train_rows=count, test_rows=len(test))
    with threadpool_limits(limits=workers):
        if isinstance(estimator, KMeans):
            labels = estimator.predict(test)
            residual = test - estimator.cluster_centers_[labels]
            # Bound pairwise distance costs regardless of the test set size.
            sample = np.arange(len(test))
            if len(sample) > 1000:
                sample = np.random.RandomState(seed).choice(len(test), 1000, replace=False)
            n = len(np.unique(labels[sample]))
            score = silhouette_score(test[sample], labels[sample]) if 1 < n < len(sample) else None
            result.update(inertia=float(estimator.inertia_), silhouette=None if score is None else float(score),
                          mean_squared_distance=float(np.mean(np.sum(residual ** 2, axis=1))))
        elif isinstance(estimator, PCA):
            recovered = estimator.inverse_transform(estimator.transform(test))
            result.update(explained_variance_ratio=float(estimator.explained_variance_ratio_.sum()),
                          reconstruction_mse=float(np.mean((recovered - test) ** 2)))
        else:
            scores = -estimator.score_samples(test)
            flagged = int(np.count_nonzero(scores > -estimator.offset_))
            result.update(anomaly_count=flagged, anomaly_rate=flagged / len(test),
                          mean_anomaly_score=float(scores.mean()))
    return result


def path_correction(samples):
    """Expected additional path length for an isolation leaf with multiple samples."""
    if samples <= 2:
        return float(samples - 1)
    return float(2 * (np.log(samples - 1.0) + np.euler_gamma) - 2 * (samples - 1.0) / samples)


def isolation_tree(estimator):
    nodes = tree_nodes(estimator)
    tree = estimator.tree_
    depths = tree.compute_node_depths()
    for i, node in enumerate(nodes):
        if "value" in node:
            # sklearn counts the root as one in compute_node_depths.
            node["value"] = float(depths[i] + path_correction(int(tree.n_node_samples[i])) - 1)
    return nodes


def make_artifact(data, fitted, metrics, seed, test_size, options):
    prep, estimator = fitted[0]
    if isinstance(estimator, KMeans):
        state = dict(centers=estimator.cluster_centers_.tolist())
    elif isinstance(estimator, PCA):
        state = dict(center=estimator.mean_.tolist(), components=estimator.components_.tolist(),
                     variance_ratios=estimator.explained_variance_ratio_.tolist())
    else:
        state = dict(trees=[isolation_tree(tree) for tree in estimator.estimators_],
                     normalizer=path_correction(estimator.max_samples_), threshold=float(-estimator.offset_))
    return dict(format="forge-tabular-v5", task=data.task, features=data.names, classes=[],
                declared_categories=list(data.categorical), dataset_sha256=data.digest,
                sklearn=sklearn.__version__, seed=seed, test_size=test_size, metrics=metrics,
                estimator=UNSUPERVISED[data.task], parameters=options, state=state, **prep.snapshot())
