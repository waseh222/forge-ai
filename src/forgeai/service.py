"""Native FastAPI and SQLite service, shared with standalone exports."""
import math
import os
import re
import secrets
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, FastAPI, HTTPException, Path as PathParam, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt
from starlette.middleware.trustedhost import TrustedHostMiddleware


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    name: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=4000)


class Stored(Record):
    id: int


class RecommendationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    user_id: str
    k: int | None = None
    include_seen: bool = False


class RankingRequest(RecommendationRequest):
    candidates: list[str] = Field(min_length=1, max_length=1000)


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: StrictInt | None = None


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    features: dict[str, StrictInt | StrictFloat | str | None] = Field(min_length=1, max_length=256)


ItemId = Annotated[int, PathParam(ge=1, le=2**63 - 1)]


@contextmanager
def connection(path):
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        db.row_factory = sqlite3.Row
        yield db


def resource_router(resource: str, path: Path):
    router = APIRouter(prefix="/" + resource, tags=[resource])

    def get_record(db, item_id):
        row = db.execute("SELECT id,name,description FROM records WHERE resource=? AND id=?",
                         (resource, item_id)).fetchone()
        if row is None:
            raise HTTPException(404, "Record not found.")
        return dict(row)

    @router.post("", status_code=201)
    def create(item: Record) -> Stored:
        with connection(path) as db:
            cursor = db.execute("INSERT INTO records(resource,name,description) VALUES(?,?,?)",
                                (resource, item.name, item.description))
            return Stored(id=cursor.lastrowid, **item.model_dump())

    @router.get("")
    def listing(limit: int = Query(50, ge=1, le=100),
                offset: int = Query(0, ge=0, le=2**63 - 1)) -> list[Stored]:
        with connection(path) as db:
            rows = db.execute("SELECT id,name,description FROM records WHERE resource=? "
                              "ORDER BY id LIMIT ? OFFSET ?", (resource, limit, offset))
            return [Stored(**row) for row in rows]

    @router.get("/{item_id}")
    def get_one(item_id: ItemId) -> Stored:
        with connection(path) as db:
            return Stored(**get_record(db, item_id))

    @router.put("/{item_id}")
    def replace(item_id: ItemId, item: Record) -> Stored:
        with connection(path) as db:
            db.execute("UPDATE records SET name=?,description=? WHERE resource=? AND id=?",
                       (item.name, item.description, resource, item_id))
            return Stored(**get_record(db, item_id))

    @router.delete("/{item_id}", status_code=204)
    def remove(item_id: ItemId):
        with connection(path) as db:
            result = db.execute("DELETE FROM records WHERE resource=? AND id=?", (resource, item_id))
            if not result.rowcount:
                raise HTTPException(404, "Record not found.")

    return router


def build_service(title, resources, database, model=None, predict=None, *, site_paths=frozenset()):
    token = os.getenv("FORGE_TOKEN")
    if token is not None and (len(token) < 24 or not token.isascii() or not token.isprintable()
                              or any(c.isspace() for c in token)):
        raise ValueError("Set FORGE_TOKEN to at least 24 visible ASCII characters without spaces.")
    app = FastAPI(title=title, version="0.7.0", docs_url=None, redoc_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        # Avoid reflecting raw fields or serializing non-finite input in errors.
        errors = [{"type": e["type"], "location": list(e["loc"])[:3]}
                  for e in exc.errors()[:8]]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.middleware("http")
    async def local_requests(request: Request, call_next):
        hosts = request.headers.getlist("host")
        if site_paths and (len(hosts) != 1 or not re.fullmatch(
                r"(?:127\.0\.0\.1|localhost)(?::[0-9]{1,5})?", hosts[0])):
            return JSONResponse({"detail": "Invalid local host."}, status_code=400)
        origins = request.headers.getlist("origin")
        if origins and (not site_paths or origins != ["http://" + hosts[0]]):
            return JSONResponse({"detail": "Browser origins disabled."}, status_code=403)
        public_asset = request.method == "GET" and request.url.path in site_paths
        if not public_asset and token is not None and not secrets.compare_digest(
                request.headers.get("authorization", "").encode(), f"Bearer {token}".encode()):
            return JSONResponse({"detail": "Bearer token required."}, status_code=401,
                                headers={"WWW-Authenticate": "Bearer"})
        if request.method in ("POST", "PUT"):
            length = request.headers.get("content-length", "")
            if ("transfer-encoding" in request.headers or not length.isdecimal()
                    or len(length) > 6 or int(length) > 65536):
                return JSONResponse({"detail": "Supply Content-Length up to 65536."}, status_code=413)
        response = await call_next(request)
        if site_paths:
            response.headers["Cache-Control"] = "no-store"
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["Content-Security-Policy"] = (
                "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    ranking = model is not None and model.get("format") == "forge-recommend-v7"
    if ranking and {"rank", "recommend"}.intersection(resources):
        raise ValueError("Choose another collection name. This model uses /rank and /recommend.")
    if model and model.get("task") == "forecasting" and "forecast" in resources:
        raise ValueError("Choose a different resource name. This model uses /forecast.")
    if resources:
        database = Path(database)
        database.parent.mkdir(parents=True, exist_ok=True)
        with connection(database) as db:
            db.execute("CREATE TABLE IF NOT EXISTS records(id INTEGER PRIMARY KEY AUTOINCREMENT,"
                       "resource TEXT NOT NULL,name TEXT NOT NULL,description TEXT NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS records_by_resource ON records(resource,id)")
        for resource in resources:
            app.include_router(resource_router(resource, database))

    if ranking:
        if __package__:
            from .recommendation import Index
        else:
            from recommendation import Index
        index = Index(model["state"], model["estimator"])

        @app.get("/schema")
        def interaction_schema():
            return {**{k: model[k] for k in ("task", "estimator", "parameters", "user_column",
                                              "item_column", "target", "time_column")},
                    "users": len(index.rows), "items": len(index.items)}

        def ranked(request, candidates):
            k = model["parameters"]["k"] if request.k is None else request.k
            try:
                items = index.rank(request.user_id, candidates, k, request.include_seen)
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
            return {"items": items, "cold_start": request.user_id not in index.rows}

        @app.post("/recommend")
        def recommend(request: RecommendationRequest):
            return ranked(request, None)

        @app.post("/rank")
        def rank(request: RankingRequest):
            return ranked(request, request.candidates)

    elif model is not None and model.get("task") == "forecasting":
        if __package__:
            from .forecasting import forecast
        else:
            from forecasting import forecast

        @app.get("/schema")
        def forecast_schema():
            return {k: model[k] for k in ("time_column", "target", "task", "estimator", "parameters",
                                           "last_timestamp", "interval_seconds")}

        @app.post("/forecast")
        def future(item: ForecastRequest):
            try:
                return {"forecast": forecast(model, item.steps)}
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc

    elif model is not None:
        @app.get("/schema")
        def schema():
            if model.get("format") == "forge-tabular-v5":
                return {"features": model["features"], "classes": [], "task": model["task"], "nullable": True,
                        "estimator": model["estimator"], "parameters": model["parameters"],
                        "categorical": [k for k in model["features"] if k in model["categories"]],
                        **{k: model["state"][k] for k in ("threshold", "variance_ratios") if k in model["state"]}}
            return {"features": model["features"], "classes": model["classes"],
                    "task": model.get("task", "classification"), "nullable": "fill" in model,
                    "estimator": model.get("selection", {}).get("best_model",
                        "ridge" if model.get("task") == "regression" else "logistic"),
                    "categorical": [k for k in model["features"] if k in model.get("categories", {})]}

        if "importance" in model:
            @app.get("/schema/importance")
            def importance():
                return model["importance"]

        @app.post("/predict")
        def infer(item: Sample) -> dict[str, str | float | int | list[float] | dict[str, float | bool]]:
            try:
                return {"prediction": predict(model, item.features)}
            except ValueError as exc:
                raise HTTPException(422, str(exc)) from exc
    return app


def serve(app, port=8000):
    import uvicorn
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Use a TCP port from 1 to 65535.")
    uvicorn.run(app, host="127.0.0.1", port=port, access_log=False, proxy_headers=False,
                ws="none", limit_concurrency=32)


def smoke(app, resources, model):
    """Use with a disposable database only."""
    from fastapi.testclient import TestClient

    checks = []

    def expect(response, code):
        if response.status_code != code:
            raise RuntimeError(f"{response.request.method} {response.request.url.path}: "
                               f"expected {code}, got {response.status_code}")
        checks.append(f"{response.request.method} {response.request.url.path} {code}")
        return response

    token = os.getenv("FORGE_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    with TestClient(app, base_url="http://127.0.0.1", headers=headers) as client:
        expect(client.get("/health"), 200)
        expect(client.get("/openapi.json"), 200)
        for key in resources:
            url = "/" + key
            created = expect(client.post(url, json={"name": "Example"}), 201).json()
            item = url + "/" + str(created["id"])
            expect(client.get(item), 200)
            expect(client.put(item, json={"name": "Revised"}), 200)
            if expect(client.get(url), 200).json()[0]["name"] != "Revised":
                raise RuntimeError("Update was not persisted.")
            expect(client.delete(item), 204)
            expect(client.get(item), 404)
        if model and model.get("format") == "forge-recommend-v7":
            expect(client.get("/schema"), 200)
            user = next(iter(model["state"]))
            payload = dict(user_id=user, k=1, include_seen=True)
            items = expect(client.post("/recommend", json=payload), 200).json()["items"]
            payload["candidates"] = [items[0]["item_id"]]
            if expect(client.post("/rank", json=payload), 200).json()["items"] != items:
                raise RuntimeError("Inconsistent item scores.")
            expect(client.post("/rank", json={}), 422)
        elif model and model.get("task") == "forecasting":
            meta = expect(client.get("/schema"), 200).json()
            points = expect(client.post("/forecast", json={}), 200).json()["forecast"]
            if (meta["last_timestamp"] != model["last_timestamp"]
                    or len(points) != model["parameters"]["horizon"]
                    or any(not math.isfinite(p["prediction"]) for p in points)):
                raise RuntimeError("Invalid forecast response.")
            expect(client.post("/forecast", json={"steps": 0}), 422)
        elif model:
            if "importance" in model:
                response = expect(client.get("/schema/importance"), 200)
                if response.json() != model["importance"]:
                    raise RuntimeError("Incorrect feature importance.")
            fields = model.get("fill") or dict(zip(model["features"], model["mean"]))
            result = expect(client.post("/predict", json={"features": fields}), 200)
            value = result.json()["prediction"]
            if model.get("task") == "regression":
                if type(value) is not float or not math.isfinite(value):
                    raise RuntimeError("Invalid regression prediction.")
            elif model.get("task") == "clustering":
                if type(value) is not int or not 0 <= value < model["parameters"]["n_clusters"]:
                    raise RuntimeError("Invalid cluster.")
            elif model.get("task") == "dimensionality_reduction":
                if len(value) != model["parameters"]["n_components"] or not all(map(math.isfinite, value)):
                    raise RuntimeError("Invalid PCA coordinates.")
            elif model.get("task") == "anomaly_detection":
                if type(value["is_anomaly"]) is not bool or not 0 <= value["score"] <= 1:
                    raise RuntimeError("Invalid anomaly result.")
            elif value not in model["classes"]:
                raise RuntimeError("Invalid prediction class.")
            expect(client.post("/predict", json={"features": {}}), 422)
    return checks
