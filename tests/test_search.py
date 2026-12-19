"""Search isolation, cross-validation arithmetic and bounded refitting."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import statistics

import pytest
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from forgeai import ML
from forgeai.portable import validate
from forgeai.search_space import plan, summarize
from forgeai.store import load
from forgeai.training import TabularPreprocessor, fold_indices, read_csv, split

DATA = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("file,target,task,scoring,skmetric", [
    ("churn", "label", "classification", "accuracy", "accuracy"),
    ("devices", "state", "classification", "macro_f1", "f1_macro"),
    ("housing-numeric", "price", "regression", "mae", "neg_mean_absolute_error"),
    ("housing", "price", "regression", "rmse", "neg_root_mean_squared_error"),
])
def test_reference_scores(file, target, task, scoring, skmetric, settings):
    path = DATA / (file + ".csv")
    m = ML(path, target, task=task, settings=settings)
    report = m.cross_validate(cv=3, model="auto", tune=True, scoring=scoring)
    assert report["cv_fits"] == 18 and not settings.root.exists()
    assert [step["step"] for step in m.runtime.trace] == ["data", "selection"]
    data = read_csv(path, target, settings.csv_limit, task)
    x, y, _, _ = split(data, settings.seed, settings.test_size)
    assert len(set(x)) == len(x) == sum(report["validation_rows"])
    classification = task == "classification"
    splitter = StratifiedKFold if classification else KFold
    for trial in report["trials"]:
        params = trial["params"]
        if trial["model"] == "tree":
            cls = DecisionTreeClassifier if classification else DecisionTreeRegressor
            estimator = cls(random_state=settings.seed, **params)
        elif classification:
            estimator = LogisticRegression(max_iter=1000, random_state=settings.seed, **params)
        else:
            estimator = Ridge(solver="lsqr", tol=1e-9, **params)
        reference = make_pipeline(TabularPreprocessor(data.names), estimator)
        scores = cross_val_score(reference, x, y, scoring=skmetric, error_score="raise",
                                 cv=splitter(3, shuffle=True, random_state=settings.seed))
        if not classification:
            scores = -scores
        assert trial["scores"] == pytest.approx(scores)
        assert trial["mean"] == pytest.approx(statistics.mean(scores))
        assert trial["std"] == pytest.approx(statistics.pstdev(scores))
    winner = (max if classification else min)(report["trials"], key=lambda r: r["mean"])
    assert report["best_model"] == winner["model"] and report["best_params"] == winner["params"]
    m.train(cv=3, model="auto", tune=True, scoring=scoring)
    assert m.selection == report
    assert m.native[0].n_samples_seen_ == len(x)
    assert all(m.native[-1].get_params()[k] == v for k, v in winner["params"].items())
    assert load(settings.root, m.name)[0]["selection"] == report


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_duplicate_vectors_never_cross_folds(task):
    x = [(i,) for i in range(18) for _ in range(i % 3 + 1)]
    y = [str(row[0] % 2) if task == "classification" else i for i, row in enumerate(x)]
    held = []
    for left, right in fold_indices(x, y, task, 4, 42):
        assert set(x[i] for i in left).isdisjoint(x[i] for i in right)
        assert set(left) | set(right) == set(range(len(y)))
        if task == "classification":
            assert {y[i] for i in right} == {"0", "1"}
        held.extend(right)
    assert Counter(held) == Counter(range(len(x)))


def test_holdout_excluded_and_preprocessing_fresh(tmp_path, settings, monkeypatch):
    path = tmp_path / "data.csv"
    def write(changed):
        path.write_text("id,zone,target\n" + "".join(
            f"{i},group{i},{i*i + (10000 if i in changed else 0)}\n" for i in range(48)))
    write(set())
    data = read_csv(path, "target", settings.csv_limit, "regression")
    x, y, held, _ = split(data, settings.seed, settings.test_size)
    observed = []
    original = TabularPreprocessor.fit_transform
    def capture(self, X, y=None):
        out = original(self, X, y)
        observed.append((set(X), self.snapshot()))
        return out
    monkeypatch.setattr(TabularPreprocessor, "fit_transform", capture)
    m = ML(path, "target", task="regression", settings=settings)
    m.train(cv=4, model="auto", tune=True)
    assert len(observed) == 5 and observed[-1][0] == set(x)
    for (seen, prep), (left, right) in zip(observed, fold_indices(x, y, "regression", 4, 42)):
        assert seen == {x[i] for i in left}
        assert not seen.intersection(held)
        assert set(prep["categories"]["zone"]) == {x[i][1] for i in left}
        assert prep["fill"]["id"] == statistics.median(x[i][0] for i in left)
    old, scores = m.selection, m.evaluate()
    write({row[0] for row in held})
    m.train(cv=4, model="auto", tune=True)
    assert m.selection == old and m.evaluate()["rmse"] != scores["rmse"]


def test_read_only_and_default_workflow(trained):
    prior, scores = trained.revision, trained.evaluate()
    assert trained.selection is None
    report = trained.cross_validate(cv=5)
    assert report["cv_fits"] == 5 and report["best_model"] == "logistic"
    assert trained.selection is None and trained.revision == prior and trained.evaluate() == scores
    assert load(trained.settings.root, trained.name)[1] == prior
    trained.train(model="auto", tune=True, max_trials=4)
    assert trained.selection["cv_fits"] == 12
    copy = trained.selection
    copy.clear()
    assert trained.selection
    revision = trained.revision
    assert trained.train(model="auto", tune=True, max_trials=4).revision == revision
    assert trained.train().revision == prior and trained.selection is None


def test_budget_round_robin_and_ties():
    options, trials = plan("classification", model="auto", cv=2, max_trials=3,
                           grid={"tree": [2, 3], "logistic": [0.3, 3]})
    assert [t["params"] for t in trials] == [{"C": .3}, {"max_depth": 2}, {"C": 3}]
    report = summarize(options, trials, [[.25, .75]] * 3, [10, 10])
    assert report["best_model"] == "logistic" and report["best_params"] == {"C": .3}


@pytest.mark.parametrize("kwargs", [
    {"cv": 0}, {"cv": True}, {"cv": 11}, {"max_trials": 13}, {"max_trials": 0},
    {"model": "auto", "max_trials": 1}, {"model": "ridge"}, {"tune": 1}, {"scoring": "rmse"},
    {"grid": {}}, {"grid": {"logistic": []}}, {"grid": {"logistic": [1, 1.0]}},
    {"grid": {"logistic": [0]}}, {"grid": {"logistic": [float("nan")]}},
    {"grid": {"logistic": [True]}}, {"grid": {"unknown": [1]}},
    {"model": "tree", "grid": {"tree": [11]}}, {"model": "tree", "grid": {"tree": [2.0]}},
])
def test_invalid_options_before_read(settings, kwargs):
    with pytest.raises(ValueError):
        ML("missing.csv", "y", settings=settings).train(**kwargs)
    assert not settings.root.exists()


def test_failure_does_not_publish(trained, tmp_path):
    prior = trained.revision
    path = tmp_path / "small.csv"
    path.write_text("x,y\n1,a\n2,a\n3,b\n4,b\n")
    m = ML(path, "y", settings=trained.settings)
    with pytest.raises(ValueError, match="per class"):
        m.train(cv=3)
    assert m.runtime.trace[-1]["step"] == "selection" and not m.runtime.trace[-1]["ok"]
    assert prior == load(trained.settings.root, m.name)[1]
    path.write_text("x,y\n1,3\n2,4\n3,5\n4,6\n")
    with pytest.raises(ValueError, match="Insufficient"):
        ML(path, "y", settings=m.settings, task="regression").train(cv=2)
    assert prior == load(m.settings.root, m.name)[1]


def test_invalid_tree_and_search_metadata(settings):
    model = ML(DATA / "devices.csv", "state", settings=settings).train(model="auto", tune=True)
    doc, _ = load(settings.root, model.name)
    assert doc["selection"]["best_model"] == "tree"
    for mutate in (
        lambda d: d["tree"][0].update(left=0),
        lambda d: d["tree"][0].update(right=999),
        lambda d: d["tree"][0].update(feature=10000),
        lambda d: d["tree"].append({"value": "unknown"}),
        lambda d: d["tree"][-1].update(value="unknown"),
        lambda d: d["tree"][0].update(threshold=float("inf")),
        lambda d: d["selection"].update(best_score=-1),
        lambda d: d["selection"]["trials"][0]["scores"].pop(),
        lambda d: d["selection"]["validation_rows"].pop(),
        lambda d: d.update(format="forge-linear-v2"),
        lambda d: d.update(weights=[]),
    ):
        broken = deepcopy(doc)
        mutate(broken)
        with pytest.raises(ValueError, match="schema"):
            validate(broken)
