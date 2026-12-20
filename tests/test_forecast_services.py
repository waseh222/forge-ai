"""End-to-end forecast interfaces including independent native recipes."""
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


@pytest.mark.parametrize("name,family", [("weekly", "seasonal_naive"), ("hourly", "lag_ridge"),
                                         ("walk", "naive"), ("walk", "drift")])
def test_service_and_exports(name, family, settings, tmp_path):
    m = ML(DATA / (name + ".csv"), "value", task="forecasting", time_column="time",
           settings=settings).train(horizon=7, model=family, season_length=7)
    app = API("Live", settings=settings).model(m.name, revision=m.revision).crud("projects")
    assert len(app.test()) == 11
    with TestClient(app.native, base_url="http://127.0.0.1") as client:
        assert client.get("/schema").json()["estimator"] == family
        assert client.post("/forecast", json={}).json()["forecast"] == m.forecast()
        assert client.post("/forecast", json={"steps": 2}).json()["forecast"] == m.forecast(2)
        for bad in ({"steps": 8}, {"steps": True}, {"steps": "1"}, {"extra": "ignored"}):
            assert client.post("/forecast", json=bad).status_code == 422
    doc, _ = load(settings.root, m.name)
    trainer = m.export_code(directory=tmp_path / "trainer")
    assert json.loads(standalone(trainer, "train.py", m.path)) == doc
    server = app.export_code(tmp_path / "server")
    assert "POST /forecast 200" in standalone(server, "test_api.py")
    (server / "probe.py").write_text(
        "import sys,json\nsys.modules['numpy']=sys.modules['sklearn']=None\n"
        "from main import model\nfrom forecasting import forecast\n"
        "print(json.dumps(forecast(model)))\n", encoding="utf-8")
    assert json.loads(standalone(server, "probe.py")) == m.forecast()


def test_cli_and_loopback(settings, capsys):
    root = ["--root", str(settings.root)]
    args = [str(DATA / "hourly.csv"), "--task", "forecasting", "--time-column", "time",
            "--target", "value", "--horizon", "24", "--lags", "24", "--season-length", "24"]
    assert main(root + ["cross-validate"] + args) == 0
    selection = json.loads(capsys.readouterr().out)
    assert not settings.root.exists()
    assert main(root + ["train"] + args) == 0
    trained = json.loads(capsys.readouterr().out)
    assert main(root + ["inspect"]) == 0
    meta = json.loads(capsys.readouterr().out)
    assert "state" not in meta and meta["interval_seconds"] == 3600
    assert trained["selection"] == selection == meta["selection"]
    assert main(root + ["forecast", "--steps", "3", "--revision", meta["revision"]]) == 0
    subset = json.loads(capsys.readouterr().out)
    assert subset["forecast"] == trained["forecast"][:3]
    with running(settings.root) as client:
        client.request("POST", "/forecast", '{"steps":3}', {"Content-Type": "application/json"})
        response = client.getresponse()
        assert response.status == 200 and json.load(response)["forecast"] == subset["forecast"]
    assert main(root + ["forecast", "--steps", "25"]) == 2
    assert json.loads(capsys.readouterr().err)["command"] == "forecast"


def test_access_and_route_collision(settings, monkeypatch):
    m = ML(DATA / "weekly.csv", "value", time_column="time", settings=settings, task="forecasting").train()
    with pytest.raises(ValueError, match="resource"):
        API("Live", settings=settings).model(m.name).crud("forecast").api()
    assert len(API("Original", settings=settings).crud("forecast").test()) == 8
    monkeypatch.setenv("FORGE_TOKEN", "local-forecast-test-token-value")
    service = API("Secured", settings=settings).model(m.name)
    with TestClient(service.native, base_url="http://127.0.0.1") as client:
        assert client.post("/forecast", json={}).status_code == 401
    assert len(service.test()) == 5
