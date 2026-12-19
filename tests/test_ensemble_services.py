"""CLI, service and native package checks for the v4 artifact contract."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai import API, ML
from forgeai.cli import main
from forgeai.store import load
from test_export import standalone
from test_loopback import running

DATA = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("task,digest", [
    ("classification", "cb7f3b0eba8547fbd89d8fdf6dbb3ca861ae18a2468ea392c9e9ff2714e114ac"),
    ("regression", "06dc795579228e05c2819e820631dca3c4dfbdd45e6f74916ece8f25cbc7a8f0"),
])
def test_v3_still_works(task, digest, settings, tmp_path):
    folder = settings.root / "models" / "earlier"
    folder.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures" / (task + "-v3.json")
    (folder / (digest + ".json")).write_bytes(fixture.read_bytes())
    (folder / "current").write_text(digest)
    app = API("Legacy", settings=settings).model("earlier")
    assert len(app.test()) == 4
    assert (app.export_code(tmp_path / "legacy") / "model.json").read_bytes() == fixture.read_bytes()


@pytest.mark.parametrize("name,target,task,family", [
    ("devices", "state", "classification", "ensemble"),
    ("churn", "label", "classification", "random_forest"),
    ("housing", "price", "regression", "gradient_boosting"),
])
def test_independent_export(name, target, task, family, settings, tmp_path):
    model = ML(DATA / (name + ".csv"), target, task=task, settings=settings).train(model=family)
    doc, _ = load(settings.root, model.name)
    app = API("Mixed", settings=settings).crud("projects").model(model.name)
    assert len(app.test()) == 11
    sample = dict.fromkeys(doc["features"])
    with TestClient(app.native, base_url="http://127.0.0.1") as c:
        assert c.get("/schema").json()["estimator"] == family
        assert c.get("/schema/importance").json() == doc["importance"]
        assert c.post("/predict", json={"features": sample}).json()["prediction"] == model.predict(sample)
        sample[doc["features"][0]] = 1e95
        assert c.post("/predict", json={"features": sample}).status_code == 422
    trainer = model.export_code(directory=tmp_path / "trainer")
    assert json.loads(standalone(trainer, "train.py", model.path)) == doc
    server = app.export_code(tmp_path / "server")
    assert "GET /schema/importance 200" in standalone(server, "test_api.py")
    (server / "probe.py").write_text(
        "import sys,json\nsys.modules['sklearn']=sys.modules['numpy']=None\n"
        "from main import model, predict\n"
        "print(json.dumps(predict(model,model['fill'])))\n", encoding="utf-8")
    assert json.loads(standalone(server, "probe.py")) == model.predict(doc["fill"])


def test_cli_http_and_token(settings, capsys, monkeypatch):
    root = ["--root", str(settings.root)]
    options = [str(DATA / "devices.csv"), "--target", "state", "--model", "ensemble",
               "--grid", '{"ensemble":[6,12]}', "--cv", "3"]
    assert main(root + ["cross-validate"] + options) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["cv_fits"] == 6 and not settings.root.exists()
    assert main(root + ["train"] + options) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["selection"] == report
    assert main(root + ["inspect"]) == 0
    assert json.loads(capsys.readouterr().out)["importance"] == info["importance"]
    with running(settings.root) as c:
        c.request("GET", "/schema/importance")
        assert json.load(c.getresponse()) == info["importance"]
        c.close()
    monkeypatch.setenv("FORGE_TOKEN", "local-test-configuration-value")
    app = API("Auth", settings=settings).model("trained_model")
    with TestClient(app.native, base_url="http://127.0.0.1") as c:
        assert c.get("/schema/importance").status_code == 401
