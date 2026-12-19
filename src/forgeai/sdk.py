"""Builders for the first three Forge workflows."""
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

from .adapters import builtins
from .config import Settings, configure, current, identifier
from .engine import Runtime, Step, Workflow
from .portable import predict

TRAIN = Workflow((
    Step("data", "sklearn.read"),
    Step("fit", "sklearn.fit", ("data",)),
    Step("metrics", "sklearn.evaluate", ("fit",)),
    Step("model", "sklearn.encode", ("data", "fit", "metrics")),
    Step("revision", "store.save", ("model",)),
))


class ML:
    workflow = TRAIN

    def __init__(self, path: str | Path, target: str, *, name: str = "trained_model",
                 settings: Settings | None = None, task: str = "classification",
                 categorical: list[str] | tuple[str, ...] = ()):
        if task not in ("classification", "regression"):
            raise ValueError("Choose task='classification' or task='regression'.")
        if not isinstance(categorical, (tuple, list)):
            raise ValueError("Use a list of categorical feature names.")
        self.task = task
        self.categorical = tuple(categorical)
        self.settings = settings or current()
        self.path = Path(path).resolve()
        self.target = target
        self.name = identifier(name)
        self.runtime = Runtime(builtins(), {"csv.read", "model.write"})
        self.revision = None
        self._document = None
        self._native = None

    def train(self) -> Self:
        result = self.runtime.run(self.workflow, self)
        self._native = result["fit"][0]
        self._document = result["model"]
        self.revision = result["revision"]
        return self

    def _trained(self) -> dict:
        if self._document is None:
            raise ValueError("Call train() before evaluating, predicting or exporting.")
        return self._document

    @property
    def native(self):
        self._trained()
        return self._native

    def evaluate(self) -> dict:
        """Return the held-out metrics measured during the last successful train()."""
        return dict(self._trained()["metrics"])

    def predict(self, features: dict) -> str | float:
        return predict(self._trained(), features)

    def export_code(self, target: str = "sklearn", directory: str | Path = "native-ml") -> Path:
        from .export import export_training
        if target != "sklearn":
            raise ValueError("Use target='sklearn'.")
        return export_training(directory, self.target, self.settings, self._trained())


@dataclass(frozen=True)
class ServiceSpec:
    title: str
    resources: tuple[str, ...]
    database: Path
    settings: Settings
    model_name: str | None
    revision: str | None


class API:
    def __init__(self, name: str, *, settings: Settings | None = None):
        self.title = identifier(name)
        self.settings = settings or current()
        self.database = self.settings.root / "databases" / (name + ".sqlite3")
        self.runtime = Runtime(builtins(), {"model.read", "sqlite.write"})
        self._resources = []
        self._model = self._revision = self._app = self._loaded = None

    def crud(self, resource: str) -> Self:
        key = identifier(resource)
        if key.lower() in {"health", "schema", "predict", "docs", "redoc"} or key in self._resources:
            raise ValueError("Choose a distinct, non-reserved resource name.")
        self._resources.append(key)
        self._app = None
        return self

    def model(self, name: str, *, revision: str | None = None) -> Self:
        self._model, self._revision = identifier(name), revision
        self._app = self._loaded = None
        return self

    def api(self) -> Self:
        """Materialize the FastAPI application, pinning its selected model revision."""
        self._ensure()
        return self

    @property
    def workflow(self) -> Workflow:
        if self._model:
            op = "combined" if self._resources else "prediction"
            return Workflow((Step("snapshot", "store.load"),
                             Step("app", f"fastapi.{op}", ("snapshot",))))
        if not self._resources:
            raise ValueError("Call crud('projects') or model('trained_model') before building an API.")
        return Workflow((Step("app", "fastapi.crud"),))

    def _build(self, database):
        spec = ServiceSpec(self.title, tuple(self._resources), database, self.settings,
                           self._model, self._loaded[1] if self._loaded else self._revision)
        return self.runtime.run(self.workflow, spec)

    def _ensure(self):
        if self._app is None:
            result = self._build(self.database)
            self._app = result["app"]
            self._loaded = result.get("snapshot")

    @property
    def native(self):
        self._ensure()
        return self._app

    def test(self) -> list[str]:
        """Test the declared routes in isolation, without modifying the service's records."""
        with TemporaryDirectory() as folder:
            result = self._build(Path(folder) / "test.sqlite3")
            from .service import smoke
            self._loaded = result.get("snapshot")
            return smoke(result["app"], self._resources, self._loaded[0] if self._loaded else None)

    def run(self, port: int = 8000) -> None:
        self._ensure()
        from .service import serve
        serve(self.native, port)

    def export_code(self, directory: str | Path = "native-api") -> Path:
        from .export import export_service
        self._ensure()
        return export_service(directory, self.title, self._resources, self._loaded)


class Forge:
    config = staticmethod(configure)
    project = staticmethod(API)
