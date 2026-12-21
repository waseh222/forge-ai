import json
import math
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai import API, ML
from forgeai.cli import main
from forgeai.portable import validate
from forgeai.recommendation import Index, evaluate, split
from forgeai.store import load

DATA = Path(__file__).resolve().parents[1] / "examples/interactions.csv"


@pytest.fixture
def fitted(settings):
    return ML(DATA, task="recommendation", settings=settings).train(k=3)


def test_cosine_and_rank(fitted, settings):
    expected = [{"item_id": name, "score": pytest.approx(1 / math.sqrt(3))}
                for name in ("lunar", "orbit")]
    assert fitted.recommend("u1", 2) == expected
    assert fitted.rank("u1", ["orbit", "atlas", "lunar"]) == expected
    assert fitted.rank("u1", ["atlas", "comet"]) == []
    assert fitted.rank("u1", ["atlas"], include_seen=True)[0]["item_id"] == "atlas"
    assert fitted.recommend("missing", 1) == [{"item_id": "atlas", "score": 0.5}]
    assert fitted.recommend("u1", 100) == fitted.native.rank("u1", None, 100)
    rev = fitted.revision
    scores = fitted.evaluate()
    assert scores["recall"] == .5 and scores["precision"] == pytest.approx(1/6)
    assert fitted.train(k=3).revision == rev
    fitted.train(model="popularity")
    assert fitted.revision != rev
    assert fitted.evaluate()["ndcg"] == fitted.evaluate()["baseline_ndcg"]
    assert load(settings.root, fitted.name, rev)[0]["metrics"] == scores
    with pytest.raises(ValueError):
        fitted.train(model="none")
    assert fitted.native.estimator == "popularity"


def test_weighted_and_global_time_boundary(tmp_path, settings):
    path = tmp_path / "events.csv"
    path.write_text("who,what,value,when\na,i,2,2025-01-01\nb,i,1,2025-01-01\n"
                    "b,j,3,2025-01-02\nc,k,1,2025-01-02\n"
                    "a,j,7,2025-01-03\nd,z,1,2025-01-03\nc,i,1,2025-01-03\n")
    m = ML(path, "value", task="ranking", user_column="who", item_column="what",
           time_column="when", settings=settings).train(k=1)
    metrics = m.evaluate()
    assert (metrics["train_rows"], metrics["test_rows"], metrics["cold_users"], metrics["unseen_items"]) == (4, 3, 1, 1)
    assert metrics["ndcg"] == pytest.approx(2/3)
    assert m.native.rows["a"]["j"] == 7
    assert m.rank("a", ["j"]) == []
    assert m.rank("c", ["j"])[0]["score"] == pytest.approx(17 / (2 * math.sqrt(6*58)))
    # Future strengths cannot influence evaluation. They do affect full-history serving.
    before = m.revision
    path.write_text(path.read_text().replace("a,j,7", "a,j,1"))
    assert m.train(k=1).evaluate() == metrics
    assert m.revision != before


def test_no_leakage_or_dropped_unknowns():
    events = [("1", "a", "x", 1.), ("1", "b", "y", 1.), ("2", "a", "z", 1.)]
    train, test = split(events, True, .25, 42)
    assert "z" not in Index(train, "item_cosine").items
    assert evaluate(train, test, "item_cosine", 10)["recall"] == 0
    train, test = split(events, False, .25, 42)
    assert train["a"].keys().isdisjoint(test["a"])
    assert "b" not in test


@pytest.mark.parametrize("rows", [
    "u,a\nu,a\nv,b", "u,a\n,b", "u,a\nv,", "u,a\nv,a", "u,a\nu,b",
    "u,a\nv,b", "u,a\nv,b,3", "u, a\nv,b", "u,a\nv," + "z"*129,
])
def test_bad_data(rows, tmp_path, settings):
    path = tmp_path / "bad.csv"
    path.write_text("user_id,item_id\n"+rows)
    with pytest.raises(ValueError):
        ML(path, task="recommendation", settings=settings).train()
    assert not (settings.root / "models").exists()


@pytest.mark.parametrize("weight", ["0", "-1", "nan", "inf", "1000001", ""])
def test_invalid_weight(weight, tmp_path, settings):
    path = tmp_path / "invalid.csv"
    path.write_text(f"user_id,item_id,w\nu,a,{weight}\nu,b,1\nv,c,1")
    with pytest.raises(ValueError):
        ML(path, "w", task="ranking", settings=settings).train()


def test_wrong_options_and_requests(fitted, settings):
    for options in (dict(k=True), dict(k=0), dict(k=101), dict(cv=2), dict(tune=True),
                    dict(n_clusters=2), dict(horizon=1), dict(model="auto")):
        with pytest.raises(ValueError):
            fitted.train(**options)
    for candidates in (None, [], ["missing"], ["atlas", "atlas"], "atlas", [42]):
        with pytest.raises(ValueError):
            fitted.rank("u1", candidates)
    for call in (lambda: fitted.recommend(""), lambda: fitted.recommend("u", 1.1),
                 lambda: fitted.recommend("u", include_seen=1), fitted.cross_validate,
                 fitted.feature_importance, lambda: fitted.predict({}),
                 lambda: ML(DATA, "x", settings=settings).train(k=3)):
        with pytest.raises(ValueError):
            call()


def test_snapshot_validation(fitted):
    doc = fitted._trained()
    for changes in ({"parameters": {"k": -1}}, {"state": []}, {"state": {"x": {}, "y": {}}},
                    {"metrics": dict(doc["metrics"], ndcg=1.1)}, {"task": "forecasting"},
                    {"estimator": "other"}, {"user_column": "item_id"}):
        with pytest.raises(ValueError):
            validate(dict(doc, **changes))
    bad = deepcopy(doc)
    bad["state"]["u1"]["atlas"] = float("inf")
    with pytest.raises(ValueError):
        validate(bad)


def test_api_and_site(fitted, settings):
    app = API("Catalog", settings=settings).model(fitted.name).crud("projects")
    checks = app.test()
    assert {"POST /recommend 200", "POST /rank 200", "POST /rank 422", "POST /projects 201"} <= set(checks)
    with fitted.create_site(0, open_browser=False, block=False) as site:
        with TestClient(site.app, base_url=site.url) as client:
            schema = client.get("/schema").json()
            meta = client.get("/studio/model").json()
            assert schema["items"] == 7 and schema["users"] == 8
            assert "state" not in meta and "state" not in schema
            assert client.post("/recommend", json={"user_id": meta["preview_user"]}).json()["cold_start"]
            payload = {"user_id": "u1", "k": 2}
            assert client.post("/recommend", json=payload).json()["items"] == fitted.recommend("u1", 2)
            payload["candidates"] = ["fern", "orbit"]
            assert client.post("/rank", json=payload).json()["items"] == fitted.rank("u1", payload["candidates"])
            assert client.post("/recommend", json=payload).status_code == 422
            for changes in ({"k": True}, {"k": 0}, {"candidates": ["x"]}, {"include_seen": "false"}):
                assert client.post("/rank", json=dict(payload, **changes)).status_code == 422
    with pytest.raises(ValueError):
        API("Collision", settings=settings).crud("rank").model(fitted.name).api()


def test_cli_and_native(fitted, settings, tmp_path, capsys):
    prefix = ["--root", str(settings.root)]
    assert main(prefix + ["train", str(DATA), "--task", "recommendation", "--k", "3"]) == 0
    assert json.loads(capsys.readouterr().out)["revision"] == fitted.revision
    assert main(prefix + ["inspect"]) == 0
    assert "state" not in json.loads(capsys.readouterr().out)
    assert main(prefix + ["recommend", "--user", "u1"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == fitted.recommend("u1")
    assert main(prefix + ["rank", "--user", "u1", "--candidate", "orbit"]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == fitted.rank("u1", ["orbit"])
    trainer = fitted.export_code(directory=tmp_path/"trainer")
    server = API("Catalog", settings=settings).model(fitted.name).export_code(tmp_path/"server")
    def run(script, *args):
        return subprocess.check_output([sys.executable, "-B", script, *args], cwd=script.parent, text=True)
    assert json.loads(run(trainer/"train.py", DATA)) == fitted._trained()
    run(trainer/"test_train.py", DATA)
    assert "POST /rank 200" in run(server/"test_api.py")
