import csv
import json

import pytest

from forgeai import ML, Settings
from forgeai.portable import predict, validate
from forgeai.store import load


def test_native_parity_and_reproducibility(trained, settings):
    model, digest = load(settings.root, trained.name)
    assert digest == trained.revision
    assert trained.evaluate()["test_rows"] + trained.evaluate()["train_rows"] == 96
    assert 0.6 < trained.evaluate()["accuracy"] <= 1
    with trained.path.open() as f:
        for row in csv.DictReader(f):
            sample = {k: float(row[k]) for k in model["features"]}
            expected = trained.native.predict([list(sample.values())])[0]
            assert predict(model, sample) == trained.predict(sample) == expected
    assert trained.train().revision == digest
    other = ML(trained.path, "label", settings=Settings(root=settings.root, seed=5)).train()
    assert other.revision != digest and load(settings.root, trained.name, digest)[0] == model
    assert load(settings.root, trained.name)[1] == other.revision


def test_grouped_split_and_multiclass(tmp_path, settings):
    path = tmp_path / "data.csv"
    path.write_text("x,y\n" + "".join(f"{i},{i//3}\n" * 3 for i in range(9)))
    m = ML(path, "y", settings=settings).train()
    assert m.evaluate()["test_rows"] == 9
    assert m.native[0].n_samples_seen_ == 18
    for x in range(9):
        assert m.native.predict([[x]])[0] == m.predict({"x": x})


@pytest.mark.parametrize("data,problem", [
    ("a,a\n", "headers"), ("a,y\n1,x\n", "classes"),
    ("a,y\n1,\n", "label"), ("a,y\n,yes\n", "encode"),
    ("a,y\n1,x\n1,z\n", "conflicting"), ("a,y\ninf,y\n", "finite"),
    ("a,y\n1,x,3\n", "fields"), ("a,b\n", "Target"),
    ("a,b,y\n0,1,0\n0,2,0\n1,3,1\n1,4,1\n", "copies the target"),
])
def test_invalid_csv(tmp_path, settings, data, problem):
    path = tmp_path / "data.csv"
    path.write_text(data)
    m = ML(path, "y", settings=settings)
    with pytest.raises(ValueError, match="train"):
        m.evaluate()
    with pytest.raises(ValueError, match=problem):
        m.train()
    assert m.runtime.trace[-1]["ok"] is False
    assert not settings.root.exists()


def test_artifact_tampering(trained, settings):
    doc, digest = load(settings.root, trained.name)
    doc["scale"][0] = 0
    with pytest.raises(ValueError, match="schema"):
        validate(doc)
    path = settings.root / "models" / trained.name / (digest + ".json")
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="checksum"):
        load(settings.root, trained.name)
    with pytest.raises(ValueError, match="revision"):
        load(settings.root, trained.name, "../other")
    with pytest.raises(ValueError, match="Missing"):
        load(settings.root, "absent")
