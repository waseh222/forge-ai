"""Compatibility, portable inference, CLI, real HTTP and independent exports."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai import API, ML
from forgeai.cli import main
from forgeai.portable import read_model
from forgeai.store import load
from forgeai.training import read_csv
from test_export import standalone
from test_loopback import running

DATA = Path(__file__).resolve().parents[1] / "examples"
BASE = "http://127.0.0.1"


@pytest.mark.parametrize("case,target,task,digest", [
    ("churn", "label", "classification", "53c71d1efe2c2a7653aebaf2777356a3e8ad68f39e2b60b4f29ab444855336dc"),
    ("housing", "price", "regression", "289cf69324ea2d9d7362c4c0254a99cbc0a4961494d7bcb4a43845b7dbed02eb"),
])
def test_v2_compatibility(case, target, task, digest, settings, tmp_path):
    fixture = Path(__file__).parent / "fixtures" / (task + "-v2.json")
    legacy = read_model(fixture, digest)
    root = settings.root / "models" / "old"
    root.mkdir(parents=True)
    (root / (digest + ".json")).write_bytes(fixture.read_bytes())
    (root / "current").write_text(digest)
    app = API("Pinned", settings=settings).model("old").api()
    model = ML(DATA / (case + ".csv"), target, task=task, settings=settings, name="old").train()
    assert model.evaluate() == pytest.approx(legacy["metrics"])
    assert model.selection is None
    model.train(model="auto", tune=True)
    assert len(app.test()) == 4
    out = app.export_code(tmp_path / "server")
    assert (out / "model.json").read_bytes() == fixture.read_bytes()
    assert load(settings.root, "old", digest)[0] == legacy


@pytest.mark.parametrize("case,target,task,kind", [
    ("devices", "state", "classification", "auto"),
    ("housing", "price", "regression", "tree"),
    ("churn", "label", "classification", "logistic"),
    ("housing", "price", "regression", "ridge"),
])
def test_selected_prediction_and_api(case, target, task, kind, settings):
    path = DATA / (case + ".csv")
    m = ML(path, target, task=task, settings=settings).train(model=kind, tune=True)
    data = read_csv(path, target, settings.csv_limit, task)
    doc, _ = load(settings.root, m.name)
    assert doc["format"] == "forge-tabular-v3"
    family = "tree" if kind == "auto" else kind
    assert doc["selection"]["best_model"] == family
    cases = list(data.groups) + [(None,) * len(data.names)]
    cases.append(tuple("unseen" if k in doc["categories"] else None for k in data.names))
    for vector, expected in zip(cases, m.native.predict(cases)):
        value = m.predict(dict(zip(data.names, vector)))
        if task == "classification":
            assert value == expected
        else:
            assert value == pytest.approx(expected, rel=1e-11, abs=1e-8)
    app = API("Selected", settings=settings).model(m.name).crud("projects")
    assert len(app.test()) == 10
    with TestClient(app.native, base_url=BASE) as c:
        assert c.get("/schema").json()["estimator"] == family
        sample = dict(zip(data.names, cases[-1]))
        assert c.post("/predict", json={"features": sample}).json()["prediction"] == m.predict(sample)
        if family == "tree":
            sample[data.names[0]] = 1e95
            assert c.post("/predict", json={"features": sample}).status_code == 422


@pytest.mark.parametrize("file,target,task", [
    ("devices", "state", "classification"), ("housing", "price", "regression"),
])
def test_standalone_search_and_server(file, target, task, tmp_path, settings):
    m = ML(DATA / (file + ".csv"), target, task=task, settings=settings)
    m.train(cv=3, model="auto", tune=True)
    trainer = m.export_code(directory=tmp_path / "train")
    actual = json.loads(standalone(trainer, "train.py", m.path))
    assert actual == load(settings.root, m.name)[0]
    assert "train_rows" in standalone(trainer, "test_train.py", m.path)
    server = API("Demo", settings=settings).model(m.name).export_code(tmp_path / "api")
    assert "POST /predict 200" in standalone(server, "test_api.py")
    (server / "probe.py").write_text(
        "import json,sys\nfrom main import model,predict\n"
        "print(json.dumps(predict(model,json.loads(sys.argv[1]))))\n", encoding="utf-8")
    payload = dict.fromkeys(actual["features"])
    assert json.loads(standalone(server, "probe.py", json.dumps(payload))) == m.predict(payload)


def test_cli_selection_and_loopback(settings, capsys):
    root = ["--root", str(settings.root)]
    options = [str(DATA / "devices.csv"), "--target", "state", "--cv", "4",
               "--model", "auto", "--grid", '{"logistic":[1,2],"tree":[3,6]}',
               "--max-trials", "3", "--scoring", "accuracy"]
    assert main(root + ["cross-validate"] + options) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cv_fits"] == 12 and not settings.root.exists()
    assert main(root + ["train"] + options) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["selection"] == report and "accuracy" in result["metrics"]
    assert main(root + ["inspect"]) == 0
    assert json.loads(capsys.readouterr().out)["selection"] == report
    assert main(root + ["train"] + options + ["--cv", "1"]) == 2
    assert "cv" in json.loads(capsys.readouterr().err)["error"]
    with running(settings.root) as c:
        data = {"features": {"speed": 150, "pressure": 30, "mode": None}}
        c.request("POST", "/predict", json.dumps(data), {"Content-Type": "application/json"})
        assert json.load(c.getresponse())["prediction"] == "fast"
        c.close()
