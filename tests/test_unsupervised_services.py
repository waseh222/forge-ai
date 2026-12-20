"""SDK, CLI and self-contained service integration checks."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai import API, ML
from forgeai.cli import main
from forgeai.store import load
from test_export import standalone
from test_loopback import running

PATH = Path(__file__).resolve().parents[1] / "examples/sensors-mixed.csv"
ROW = dict(level=15, load=None, heat=72, vibration=7, mode="new")


@pytest.mark.parametrize("task,family,flag,value", [
    ("clustering", "kmeans", "--n-clusters", "3"),
    ("dimensionality_reduction", "pca", "--n-components", "2"),
    ("anomaly_detection", "isolation_forest", "--contamination", "0.05"),
])
def test_end_to_end(task, family, flag, value, settings, tmp_path, capsys):
    root = ["--root", str(settings.root)]
    trainer = tmp_path / "trainer"
    assert main(root + ["train", str(PATH), "--task", task, "--model", family, flag, value,
                        "--export", str(trainer)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert main(root + ["inspect"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["estimator"] == family
    assert report["parameters"] == summary["parameters"]
    model = ML(PATH, task=task, settings=settings).train()
    doc, revision = load(settings.root, model.name)
    assert revision == report["revision"] == summary["revision"]
    app = API("Unlabeled", settings=settings).crud("projects").model(model.name, revision=revision)
    assert len(app.test()) == 10
    with TestClient(app.native, base_url="http://127.0.0.1") as client:
        schema = client.get("/schema").json()
        assert schema["estimator"] == family and schema["parameters"] == model.parameters
        assert client.post("/predict", json={"features": ROW}).json()["prediction"] == model.predict(ROW)
        assert client.post("/predict", json={"features": {**ROW, "level": "a"}}).status_code == 422
    assert json.loads(standalone(trainer, "train.py", PATH)) == doc
    server = app.export_code(tmp_path / "server")
    assert "POST /predict 200" in standalone(server, "test_api.py")
    (server / "probe.py").write_text(
        "import json,sys\nsys.modules['sklearn']=sys.modules['numpy']=None\n"
        "from main import model,predict\n"
        f"print(json.dumps(predict(model,{ROW!r})))\n", encoding="utf-8")
    assert json.loads(standalone(server, "probe.py")) == model.predict(ROW)


def test_anomaly_http(settings):
    model = ML(PATH, task="anomaly_detection", settings=settings).train()
    with running(settings.root) as client:
        client.request("POST", "/predict", json.dumps(dict(features=ROW)), {"Content-Type": "application/json"})
        response = client.getresponse()
        assert response.status == 200
        assert json.load(response)["prediction"] == model.predict(ROW)


def test_invalid_cli(settings, capsys):
    root = ["--root", str(settings.root)]
    for cmd in (["train", str(PATH)], ["train", str(PATH), "--task", "clustering", "--target", "mode"],
                ["cross-validate", str(PATH), "--task", "anomaly_detection"]):
        assert main(root + cmd) == 2
        assert json.loads(capsys.readouterr().err)["error"]
    assert not settings.root.exists()
