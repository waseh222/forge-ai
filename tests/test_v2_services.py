import csv
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from forgeai import API, ML
from forgeai.cli import main
from forgeai.portable import predict
from forgeai.store import load
from test_export import standalone
from test_loopback import running

DATA = Path(__file__).resolve().parents[1] / "examples"
BASE = "http://127.0.0.1"
HOUSE = {"area": 115, "zone": "Unknown", "age": None, "style": "flat"}
CHURN = {"months": 15, "plan": None, "tickets": 2, "region": "New"}
V1 = "d7ab44367db17ba5cc54a2b1a376a0a248b18802f725fa2018b1e58376f3c43b"


def test_real_v1_snapshot_and_upgrade(settings, tmp_path):
    folder = settings.root / "models" / "example"
    folder.mkdir(parents=True)
    fixture = Path(__file__).parent / "fixtures" / "classifier-v1.json"
    (folder / (V1 + ".json")).write_bytes(fixture.read_bytes())
    (folder / "current").write_text(V1)
    legacy, _ = load(settings.root, "example")
    app = API("Earlier", settings=settings).model("example").api()
    newer = ML(DATA / "dataset.csv", "label", name="example", settings=settings).train()
    assert newer.evaluate() == legacy["metrics"]
    assert newer.revision != V1
    with (DATA / "dataset.csv").open() as stream:
        for row in csv.DictReader(stream):
            sample = {k: float(row[k]) for k in legacy["features"]}
            assert newer.predict(sample) == predict(legacy, sample)
    assert load(settings.root, "example", V1)[0] == legacy
    with TestClient(app.native, base_url=BASE) as client:
        assert client.get("/schema").json()["nullable"] is False
        assert client.post("/predict", json={"features": sample}).json()["prediction"] == newer.predict(sample)
        assert client.post("/predict", json={"features": dict(sample, tickets=None)}).status_code == 422
    out = app.export_code(tmp_path / "legacy")
    assert (out / "model.json").read_bytes() == fixture.read_bytes()
    assert "POST /predict 200" in standalone(out, "test_api.py")


@pytest.mark.parametrize("file,target,task,sample", [
    ("housing.csv", "price", "regression", HOUSE), ("churn.csv", "label", "classification", CHURN),
])
def test_new_services_and_exports(file, target, task, sample, settings, tmp_path):
    m = ML(DATA / file, target, task=task, settings=settings).train()
    app = API("Test", settings=settings).model(m.name).crud("projects")
    assert len(app.test()) == 10
    with TestClient(app.native, base_url=BASE) as c:
        schema = c.get("/schema").json()
        assert schema["task"] == task and schema["nullable"]
        assert len(schema["categorical"]) == 2
        for payload in [sample, dict.fromkeys(sample)]:
            result = c.post("/predict", json={"features": payload})
            assert result.status_code == 200
            assert result.json()["prediction"] == m.predict(payload)
        for bad in (dict(sample, extra=True), dict(sample, **{schema["categorical"][0]: 1}),
                    dict(sample, **{schema["features"][0]: "3"}), {list(sample)[0]: None}):
            assert c.post("/predict", json={"features": bad}).status_code == 422
    trainer = m.export_code(directory=tmp_path / "trainer")
    assert "train_rows" in standalone(trainer, "test_train.py", m.path)
    assert json.loads(standalone(trainer, "train.py", m.path)) == load(settings.root, m.name)[0]
    out = app.export_code(tmp_path / "api")
    assert "POST /predict 200" in standalone(out, "test_api.py")
    (out / "probe.py").write_text(
        "import json,sys\nfrom main import model,predict\n"
        "print(json.dumps(predict(model,json.loads(sys.argv[1]))))\n", encoding="utf-8")
    assert json.loads(standalone(out, "probe.py", json.dumps(sample))) == m.predict(sample)


def test_cli_categorical_codes(tmp_path, capsys, settings):
    path = tmp_path / "codes.csv"
    path.write_text("x,code,y\n" + "".join(f"{i},{i%3:02d},{2*i+7}\n" for i in range(24)))
    root = ["--root", str(settings.root)]
    out = tmp_path / "native"
    assert main(root + ["train", str(path), "--target", "y", "--task", "regression",
                        "--categorical", "code", "--export", str(out)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["task"] == "regression" and "rmse" in result["metrics"]
    assert main(root + ["inspect"]) == 0
    assert json.loads(capsys.readouterr().out)["categorical"] == ["code"]
    assert "rmse" in standalone(out, "test_train.py", path)
    assert main(root + ["test", "--model", "trained_model"]) == 0


def test_regression_http(settings):
    m = ML(DATA / "housing.csv", "price", task="regression", settings=settings).train()
    with running(settings.root) as c:
        c.request("POST", "/predict", json.dumps({"features": HOUSE}), {"Content-Type": "application/json"})
        result = json.load(c.getresponse())
        assert isinstance(result["prediction"], float)
        assert result["prediction"] == m.predict(HOUSE)
        c.close()
