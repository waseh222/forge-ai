"""Differential tests for both tasks, soft voting and original-column importance."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from forgeai import ML
from forgeai.portable import predict, validate
from forgeai.search_space import ENSEMBLES, check_tree_budget, plan
from forgeai.store import load
from forgeai.training import TabularPreprocessor, fold_indices, read_csv, split

DATA = Path(__file__).resolve().parents[1] / "examples"
CASES = [("devices", "state", "classification"), ("churn", "label", "classification"),
         ("housing", "price", "regression")]


@pytest.mark.parametrize("file,target,task", CASES)
@pytest.mark.parametrize("family", ENSEMBLES)
def test_reference_and_portable(file, target, task, family, settings):
    m = ML(DATA / (file + ".csv"), target, task=task, settings=settings).train(model=family)
    doc, revision = load(settings.root, m.name)
    assert doc["format"] == "forge-tabular-v4" and doc["selection"]["best_model"] == family
    table = read_csv(m.path, target, settings.csv_limit, task)
    x, y, test, _ = split(table, settings.seed, settings.test_size)
    samples = x + test + [tuple(None for _ in table.names),
                           tuple("unknown" if k in doc["categories"] else None for k in table.names)]
    prep = TabularPreprocessor(table.names)
    matrix = prep.fit_transform(x)
    queries = prep.transform(samples)
    classification = task == "classification"
    rf = RandomForestClassifier if classification else RandomForestRegressor
    gb = GradientBoostingClassifier if classification else GradientBoostingRegressor
    forest = rf(n_estimators=24, max_depth=5, n_jobs=1, random_state=42).fit(matrix, y)
    boost = gb(n_estimators=24, max_depth=3, learning_rate=0.1, random_state=42).fit(matrix, y)
    parts = {"random_forest": [forest], "gradient_boosting": [boost], "ensemble": [forest, boost]}[family]
    if classification:
        probs = np.mean([e.predict_proba(queries) for e in parts], axis=0)
        expected = forest.classes_[np.argmax(probs, axis=1)]
        np.testing.assert_allclose(m.native.predict_proba(samples), probs)
    else:
        expected = np.mean([e.predict(queries) for e in parts], axis=0)
        np.testing.assert_allclose(m.native.predict(samples), expected)
    for row, reference in zip(samples, expected, strict=True):
        fields = dict(zip(table.names, row))
        value = predict(doc, fields)
        assert m.predict(fields) == value
        if classification:
            assert value == reference
        else:
            assert value == pytest.approx(reference, rel=1e-11, abs=1e-8)

    # Aggregate with independent column slices from the learned sklearn transform.
    encoded = np.mean([e.feature_importances_ for e in parts], axis=0)
    offset, grouped = 0, {}
    for key in table.names:
        if key not in doc["categories"]:
            grouped[key] = encoded[offset]
            offset += 1
    for key in table.names:
        if key in doc["categories"]:
            size = len(doc["categories"][key])
            grouped[key] = sum(encoded[offset:offset + size])
            offset += size
    assert offset == len(encoded)
    assert m.feature_importance() == pytest.approx(grouped)
    assert sum(m.feature_importance().values()) == pytest.approx(1)
    report = m.importance_report
    report["values"].clear()
    assert doc["importance"] == m.importance_report
    assert m.train(model=family).revision == revision


@pytest.mark.parametrize("file,target,task", CASES[1:])
def test_cv_tuning_and_permutation(file, target, task, settings):
    path = DATA / (file + ".csv")
    m = ML(path, target, task=task, settings=settings)
    grid = {"random_forest": [5, 10], "gradient_boosting": [6, 12], "ensemble": [4, 8]}
    options = dict(model="auto_ensemble", cv=3, max_trials=10, grid=grid)
    report = m.cross_validate(**options)
    assert not settings.root.exists()
    assert report["cv_fits"] == 30
    assert {t["model"] for t in report["trials"]} >= set(ENSEMBLES)
    m.train(**options)
    assert m.selection == report
    table = read_csv(path, target, settings.csv_limit, task)
    x, y, x_test, y_test = split(table, 42, .25)
    scoring = "f1_macro" if task == "classification" else "neg_root_mean_squared_error"
    for trial in report["trials"]:
        if trial["model"] not in ("random_forest", "gradient_boosting"):
            continue
        if trial["model"] == "random_forest":
            cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
            model = cls(random_state=42, max_depth=5, n_jobs=1, **trial["params"])
        else:
            cls = GradientBoostingClassifier if task == "classification" else GradientBoostingRegressor
            model = cls(random_state=42, max_depth=3, **trial["params"])
        folds = list(fold_indices(x, y, task, 3, 42))
        reference = cross_val_score(make_pipeline(TabularPreprocessor(table.names), model),
                                    x, y, cv=folds, scoring=scoring, error_score="raise")
        assert trial["scores"] == pytest.approx(abs(reference))
    ref = permutation_importance(m.native, np.array(x_test, dtype=object), y_test,
                                 scoring=scoring, n_repeats=3, random_state=42)
    actual = m.feature_importance("permutation", repeats=3)
    assert actual == pytest.approx(dict(zip(table.names, ref.importances_mean)))
    assert actual == m.feature_importance("permutation", repeats=3)


@pytest.mark.parametrize("model", ["default", "tree", "ensemble"])
def test_importance_existing_and_new(model, settings, tmp_path):
    path = tmp_path / "working.csv"
    path.write_bytes((DATA / "churn.csv").read_bytes())
    m = ML(path, "label", settings=settings)
    with pytest.raises(ValueError, match="train"):
        m.feature_importance()
    m.train(model=model)
    revision = m.revision
    result = m.feature_importance()
    assert list(result.values()) == sorted(result.values(), reverse=True)
    assert set(result) == {"months", "tickets", "plan", "region"}
    assert sum(result.values()) == pytest.approx(1)
    with pytest.raises(ValueError, match="method"):
        m.feature_importance("unsupported")
    for bad in (0, True, 21):
        with pytest.raises(ValueError, match="repeats"):
            m.feature_importance("permutation", repeats=bad)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="changed"):
        m.feature_importance("permutation")
    assert m.feature_importance() == result
    assert load(settings.root, m.name)[1] == revision


def test_bounded_search():
    opts, candidates = plan("classification", model="auto_ensemble", tune=True, max_trials=12)
    assert len(candidates) == 12
    assert [c["model"] for c in candidates[:5]] == ["logistic", "tree", *ENSEMBLES]
    assert plan("classification", **opts) == (opts, candidates)
    with pytest.raises(ValueError, match="max_trials"):
        plan("classification", model="auto_ensemble", max_trials=4)
    for invalid in [0, -1, True, 2.5, 65]:
        with pytest.raises(ValueError, match="n_estimators"):
            plan("regression", model="ensemble", grid={"ensemble": [invalid]})
    check_tree_budget("gradient_boosting", 64, 8)
    with pytest.raises(ValueError, match="512"):
        check_tree_budget("ensemble", 64, 8)


def test_malformed_snapshot(settings):
    m = ML(DATA / "churn.csv", "label", settings=settings).train(model="ensemble")
    original, _ = load(settings.root, m.name)
    for mutate in [
        lambda d: d.update(format="forge-tabular-v3"),
        lambda d: d.pop("importance"),
        lambda d: d["importance"]["values"].update(months=-1),
        lambda d: d["importance"]["values"].pop("plan"),
        lambda d: d["importance"].update(method="unsupported"),
        lambda d: d["ensemble"]["forest"].pop(),
        lambda d: d["ensemble"]["forest"][0][-1].update(value=[0.25, 0.1]),
        lambda d: d["ensemble"]["forest"][0][0].update(left=0),
        lambda d: d["ensemble"]["boosting"]["stages"][0].pop(),
        lambda d: d["ensemble"]["boosting"].update(base=[float("nan")]),
        lambda d: d["ensemble"]["boosting"].update(rate=0.7),
        lambda d: d.update(tree=[]),
        lambda d: d.update(weights=[]),
        lambda d: d["ensemble"].pop("boosting"),
    ]:
        bad = deepcopy(original)
        mutate(bad)
        with pytest.raises(ValueError, match="schema"):
            validate(bad)
