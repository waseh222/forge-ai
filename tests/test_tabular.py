import copy
import math
import statistics
from pathlib import Path

import pytest
from sklearn.model_selection import train_test_split

from forgeai import ML
from forgeai.portable import predict, read_model, validate
from forgeai.store import load
from forgeai.training import read_csv, split

DATA = Path(__file__).resolve().parents[1] / "examples"


def table(tmp_path, content):
    path = tmp_path / "data.csv"
    path.write_text(content, encoding="utf-8")
    return path


def test_file_limits(tmp_path):
    path = table(tmp_path, "x,y\n1,2\n")
    with pytest.raises(ValueError, match="exceeds"):
        read_csv(path, "y", 4)
    with path.open("wb") as f:
        f.truncate(4 * 1024**2 + 1)
    with pytest.raises(ValueError, match="exceeds"):
        read_model(path, "0" * 64)


@pytest.mark.parametrize("filename,target,task", [
    ("housing.csv", "price", "regression"),
    ("housing-numeric.csv", "price", "regression"),
    ("churn.csv", "label", "classification"),
])
def test_all_rows_and_metrics(filename, target, task, settings):
    path = DATA / filename
    m = ML(path, target, task=task, settings=settings).train()
    doc, revision = load(settings.root, m.name)
    assert doc["task"] == task
    data = read_csv(path, target, settings.csv_limit, task)
    x_train, y_train, x_test, y_test = split(data, settings.seed, settings.test_size)
    assert not set(x_test).intersection(x_train)
    rows = x_train + x_test
    assert len(rows) == 160
    native = m.native.predict(rows)
    for row, expected in zip(rows, native):
        actual = predict(doc, dict(zip(data.names, row)))
        if task == "regression":
            assert isinstance(actual, float)
            assert actual == pytest.approx(expected, rel=1e-11, abs=1e-8)
        else:
            assert actual == expected
    metrics = m.evaluate()
    assert metrics["test_rows"] == len(y_test) and metrics["train_rows"] == len(y_train)
    y_hat = native[len(x_train):]
    if task == "regression":
        errors = [float(p) - y for p, y in zip(y_hat, y_test)]
        assert metrics["mae"] == pytest.approx(statistics.mean(map(abs, errors)))
        assert metrics["rmse"] == pytest.approx(math.sqrt(statistics.mean(e**2 for e in errors)))
        total = sum((v - statistics.mean(y_test))**2 for v in y_test)
        assert metrics["r2"] == pytest.approx(1 - sum(e**2 for e in errors) / total)
        assert metrics["r2"] > .8
    else:
        assert metrics["accuracy"] == sum(a == b for a, b in zip(y_hat, y_test)) / len(y_test)
    assert m.train().revision == revision


def test_train_only_schema_and_imputation(tmp_path, settings):
    train, test = train_test_split(list(range(16)), test_size=4, random_state=42)
    def write_fixture(value, category):
        rows = ["id,area,zone,y"]
        for i in range(16):
            area = value if i in test else ("" if i == train[0] else i)
            zone = category if i in test else ("A" if i in train[:7] else "B")
            rows.append(f"{i},{area},{zone},{2*i+10}")
        return table(tmp_path, "\n".join(rows))
    first = ML(write_fixture(1e8, "Rare"), "y", settings=settings, task="regression").train()
    doc = load(settings.root, first.name)[0]
    assert doc["fill"]["area"] == statistics.median(train[1:])
    assert doc["fill"]["zone"] == "A"
    assert doc["categories"]["zone"] == ["A", "B"]
    assert doc["mean"][1] == pytest.approx(statistics.mean(train[1:] + [doc["fill"]["area"]]))
    sample = {"zone": "Rare", "area": None, "id": 7}
    assert first.predict(sample) == pytest.approx(first.native.predict([[7, None, "Rare"]])[0])
    assert first.native[0].transform([[7, None, "Rare"]])[0, -2:].tolist() == [0, 0]
    second = ML(write_fixture(-1e9, "Other"), "y", settings=settings, task="regression").train()
    changed = load(settings.root, second.name)[0]
    for key in ("fill", "categories", "mean", "scale", "weights", "intercept"):
        assert changed[key] == doc[key]


def test_grouped_regression_and_undefined_r2(tmp_path, settings):
    train, test = train_test_split(list(range(8)), test_size=2, random_state=42)
    rows = ["x,y"] + [f"{i},{42 if i in test else i+10}" for i in range(8)]
    rows.append(f"{train[0]},31")
    p = table(tmp_path, "\n".join(rows))
    m = ML(p, "y", task="regression", settings=settings).train()
    assert m.evaluate()["r2"] is None
    assert m.evaluate()["train_rows"] == 7
    assert m.evaluate()["test_rows"] == 2
    assert load(settings.root, m.name)[0]["metrics"]["r2"] is None


def test_category_only_and_forced_codes(tmp_path, settings):
    path = table(tmp_path, "zone,code,y\n" + "".join(
        f"{zone},{code},{10+i*5+j}\n"
        for i, zone in enumerate(["west", "east", "central", "south"])
        for j, code in enumerate(["01", "1", "02", "03"])))
    m = ML(path, "y", task="regression", categorical=["code"], settings=settings).train()
    doc = load(settings.root, m.name)[0]
    assert doc["categories"]["code"] == ["01", "02", "03", "1"]
    assert doc["mean"] == doc["scale"] == []
    for sample in [["west", "01"], [None, None], ["unseen", "04"]]:
        assert m.predict(dict(zip(doc["features"], sample))) == pytest.approx(m.native.predict([sample])[0])


@pytest.mark.parametrize("token", ["", "  ", "NA", "n/a", "null", "?", "NaN"])
def test_missing_tokens(token, tmp_path, settings):
    text = "x,group,y\n" + "".join(f"{i},{token if i % 3 == 0 else 'OK'},{i%3}\n" for i in range(30))
    path = table(tmp_path, text)
    m = ML(path, "y", settings=settings).train()
    doc = load(settings.root, m.name)[0]
    assert doc["categories"]["group"] == ["OK"]
    assert m.predict({"x": None, "group": None}) == m.predict(doc["fill"])
    assert m.predict({"x": 9, "group": "unseen"}) == m.native.predict([[9, "unseen"]])[0]


@pytest.mark.parametrize("rows,kwargs,problem", [
    ("1,2\n2,3", {}, "four distinct"),
    ("1,three", {}, "numeric target"),
    ("1,NaN", {}, "missing target"),
    ("1,inf", {}, "finite"),
    (",1\n,2\n,3\n,4", {}, "entirely missing"),
    ("1,7\n2,7\n3,7\n4,7", {}, "constant"),
    ("1,1\n2,2\n3,3\n4,4", {}, "copies the target"),
    ("1,2", {"categorical": ["y"]}, "categorical"),
    ("1,2", {"categorical": ["x", "x"]}, "categorical"),
    ("1,2", {"categorical": "x"}, "categorical"),
    ("1,2", {"task": "forecast"}, "task"),
    pytest.param("\n".join(f"item{i},{i}" for i in range(400)), {}, "Too many categories",
                 id="category-limit"),
])
def test_bad_data(rows, kwargs, problem, tmp_path, settings):
    path = table(tmp_path, "x,y\n" + rows)
    with pytest.raises(ValueError, match=problem):
        ML(path, "y", settings=settings, **{"task": "regression", **kwargs}).train()
    assert not settings.root.exists()


def test_all_missing_only_in_train(tmp_path, settings):
    _, test = train_test_split(list(range(12)), test_size=3, random_state=42)
    text = "x,z,y\n" + "".join(f"{i},{'x' if i in test else ''},{i+3}\n" for i in range(12))
    with pytest.raises(ValueError, match="entirely missing in training"):
        ML(table(tmp_path, text), "y", task="regression", settings=settings).train()


def test_corrupt_v2(settings):
    m = ML(DATA / "housing.csv", "price", task="regression", settings=settings).train()
    doc = load(settings.root, m.name)[0]
    for mutation in (
        lambda d: d["categories"]["style"].append("loft"),
        lambda d: d["fill"].update(zone="not-trained"),
        lambda d: d["fill"].pop("age"),
        lambda d: d["fill"].update(age=True),
        lambda d: d.update(task="forecast"),
        lambda d: d["weights"][0].pop(),
        lambda d: d["metrics"].update(rmse=-1),
        lambda d: d["metrics"].update(r2=math.nan),
        lambda d: d.update(format="forge-linear-v1"),
    ):
        invalid = copy.deepcopy(doc)
        mutation(invalid)
        with pytest.raises(ValueError, match="schema"):
            validate(invalid)
