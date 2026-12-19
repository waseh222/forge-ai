import pytest
from fastapi.testclient import TestClient

from forgeai import API, Forge, ML, Settings

BASE = "http://127.0.0.1"
SAMPLE = {"sessions": 2, "days_idle": 25, "tickets": 3}


def test_crud_persistence_isolation(settings):
    app = API("ProjectManager", settings=settings).crud("projects").crud("users")
    assert len(app.test()) == 14 and not app.database.exists()
    with TestClient(app.native, base_url=BASE) as c:
        body = {"name": "O'Neil", "description": "Write report"}
        assert c.post("/projects", json=body).json() == {"id": 1, **body}
        assert c.get("/users/1").status_code == 404
        assert c.put("/users/1", json=body).status_code == 404
        assert c.delete("/users/1").status_code == 404
        assert c.get("/projects?limit=1&offset=1").json() == []
        assert c.get("/projects?limit=101").status_code == 422
        assert c.post("/projects", json={"name": " "}).status_code == 422
        assert c.post("/projects", json={"name": "x", "id": 2}).status_code == 422
        assert c.get("/projects/9223372036854775809").status_code == 422
        assert c.post("/projects", json={"name": "x" * 70000}).status_code == 413
        assert c.get("/health", headers={"Host": "example.org"}).status_code == 400
        assert c.get("/health", headers={"Origin": "https://example.org"}).status_code == 403
    app.test()
    restarted = API("ProjectManager", settings=settings).crud("projects")
    with TestClient(restarted.native, base_url=BASE) as c:
        assert c.get("/projects/1").json() == {"id": 1, **body}


def test_combined_and_pinned_revision(trained, settings):
    app = Forge.project("PredictionAPI", settings=settings).model("trained_model").api()
    assert len(app.test()) == 4
    ML(trained.path, "label", settings=Settings(root=settings.root, seed=3)).train()
    app.crud("projects")
    assert len(app.test()) == 10
    with TestClient(app.native, base_url=BASE) as c:
        assert c.get("/schema").json()["features"] == list(SAMPLE)
        result = c.post("/predict", json={"features": SAMPLE})
        assert result.json() == {"prediction": trained.predict(SAMPLE)}
        response = c.post("/predict", content='{"features":{"a":1e999}}',
                          headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        for bad in [{}, {"extra": 2, **SAMPLE}, {"tickets": 1},
                    {**SAMPLE, "tickets": True}, {**SAMPLE, "tickets": "3"}]:
            assert c.post("/predict", json={"features": bad}).status_code == 422


def test_token(monkeypatch, settings):
    monkeypatch.setenv("FORGE_TOKEN", "weak")
    with pytest.raises(ValueError, match="FORGE_TOKEN"):
        API("Test", settings=settings).crud("things").api()
    token = "dummy-test-value" * 2
    monkeypatch.setenv("FORGE_TOKEN", token)
    app = API("Test", settings=settings).crud("things")
    assert app.test()
    with TestClient(app.native, base_url=BASE) as c:
        assert c.get("/things").status_code == 401
        assert c.get("/things", headers={"Authorization": "Bearer " + token}).status_code == 200


@pytest.mark.parametrize("name", ["../outside", " ", "bad;", "a/b", "COM1", "health", "predict"])
def test_identifiers(name):
    with pytest.raises(ValueError):
        API("App").crud(name)
