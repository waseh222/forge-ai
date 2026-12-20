"""The interactive site is opt-in and uses the trained revision's prediction pipeline."""
import http.client
import json
import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai import ML, site
from forgeai.cli import main
from forgeai.service import build_service

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("task,filename,target,options", [
    ("classification", "churn.csv", "label", {"model": "ensemble"}),
    ("regression", "housing.csv", "price", {}),
    ("clustering", "sensors-mixed.csv", None, {"n_clusters": 3}),
    ("dimensionality_reduction", "sensors-mixed.csv", None, {"n_components": 2}),
    ("anomaly_detection", "sensors-mixed.csv", None, {"contamination": 0.05}),
    ("forecasting", "hourly.csv", "value", {"horizon": 24, "season_length": 24, "lags": 24}),
])
def test_live_site_matches_sdk(settings, task, filename, target, options):
    future = task == "forecasting"
    model = ML(EXAMPLES / filename, target, task=task, settings=settings,
               time_column="time" if future else None).train(**options)
    with model.create_site(port=0, open_browser=False, block=False) as running:
        assert running.url == f"http://127.0.0.1:{running.port}"
        c = http.client.HTTPConnection("127.0.0.1", running.port, timeout=10)
        try:
            c.request("GET", "/studio/model")
            meta = json.load(c.getresponse())
            assert meta["revision"] == model.revision
            assert meta["metrics"] == model.evaluate()
            assert not {"state", "dataset_sha256", "weights", "history"} & meta.keys()
            if future:
                payload = {"steps": 5}
                expected = {"forecast": model.forecast(5)}
            else:
                features = meta["defaults"].copy()
                assert meta["categories"]
                features[next(iter(meta["categories"]))] = None
                payload = {"features": features}
                expected = {"prediction": model.predict(features)}
                if target:
                    assert meta["importance"] == model.importance_report
            c.request("POST", meta["endpoint"], json.dumps(payload),
                      {"Origin": running.url, "Content-Type": "application/json"})
            response = c.getresponse()
            assert response.status == 200
            assert json.load(response) == expected
        finally:
            c.close()
    assert not running._thread.is_alive()


def test_assets_and_authentication(trained, monkeypatch):
    token = "testing-only-0123456789abcdef"
    monkeypatch.setenv("FORGE_TOKEN", token)
    url = "http://127.0.0.1:8097"
    app = site.build_site(trained.name, trained._trained(), trained.revision)
    with TestClient(app, base_url=url) as client:
        for path in ("/", "/studio.css", "/studio.js"):
            response = client.get(path)
            assert response.status_code == 200
            assert "frame-ancestors 'none'" in response.headers["content-security-policy"]
            assert response.headers["cache-control"] == "no-store"
            assert token not in response.text
        for path in ("/schema", "/studio/model", "/health", "/openapi.json"):
            assert client.get(path).status_code == 401
        assert client.post("/predict", json={}).status_code == 401
        client.headers["Authorization"] = "Bearer " + token
        for origin in ("null", "http://example.org", url + "1", "http://localhost:8097"):
            assert client.get("/studio/model", headers={"origin": origin}).status_code == 403
        for host in ("example.org", "localhost:8080@example.org"):
            assert client.get("/", headers={"host": host}).status_code == 400
        assert client.get("/site.py").status_code == 404
        defaults = client.get("/studio/model").json()["defaults"]
        payload = {"features": defaults}
        assert client.post("/predict", json=payload, headers={"origin": url}).json() == {
            "prediction": trained.predict(defaults)}
        assert client.post("/predict", json={"features": {}}).status_code == 422


def test_plain_api_disallows_even_same_origin():
    with TestClient(build_service("API", (), None), base_url="http://localhost") as client:
        assert client.get("/health", headers={"origin": "http://localhost"}).status_code == 403
        assert client.get("/studio/model").status_code == 404
        assert client.get("/").status_code == 404


def test_arguments_and_launch(trained, settings, monkeypatch):
    with pytest.raises(ValueError, match="train"):
        ML(EXAMPLES / "dataset.csv", "label", settings=settings).create_site()
    for options in ({"port": True}, {"port": -1}, {"port": 65536}, {"block": 1}, {"open_browser": 0}):
        with pytest.raises(ValueError):
            trained.create_site(**options)
    opened = []
    monkeypatch.setattr(site.webbrowser, "open_new_tab", opened.append)
    with trained.create_site(port=0, block=False) as running:
        assert opened == [running.url]
        with pytest.raises(OSError, match="port=0"):
            trained.create_site(port=running.port, block=False)
        revision = trained.revision
        trained.train(model="random_forest")
        assert trained.revision != revision
        with TestClient(running.app, base_url=running.url) as client:
            assert client.get("/studio/model").json()["revision"] == revision
    running.close()
    with socket.socket() as sock:
        sock.settimeout(2)
        assert sock.connect_ex(("127.0.0.1", running.port)) != 0


def test_cli_opens_saved_revision_without_training(trained, settings, monkeypatch):
    opened = []
    monkeypatch.setattr(site, "launch", lambda *args, **kwargs: opened.append((args, kwargs)))
    revision = trained.revision
    trained.train(model="random_forest")
    assert main(["--root", str(settings.root), "site", "--model", trained.name,
                 "--revision", revision, "--port", "0", "--no-browser"]) == 0
    (name, doc, chosen), options = opened[0]
    assert (name, chosen) == (trained.name, revision)
    assert doc["features"]
    assert options == {"port": 0, "open_browser": False}
