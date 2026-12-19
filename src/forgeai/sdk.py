"""Builders for the first three Forge workflows."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

from .adapters import builtins
from .config import Settings, configure, current, identifier
from .engine import Runtime, Step, Workflow
from .portable import predict
from .search_space import plan

TRAIN = Workflow((
    Step("data", "sklearn.read"),
    Step("fit", "sklearn.fit", ("data",)),
    Step("metrics", "sklearn.evaluate", ("fit",)),
    Step("model", "sklearn.encode", ("data", "fit", "metrics")),
    Step("revision", "store.save", ("model",)),
))


VALIDATE = Workflow((TRAIN.steps[0], Step("selection", "sklearn.select", ("data",))))
SEARCH = Workflow((*VALIDATE.steps,
    Step("fit", "sklearn.refit", ("data", "selection")),
    TRAIN.steps[2],
    Step("model", "sklearn.encode_selected", ("data", "fit", "metrics", "selection")),
    TRAIN.steps[4],
))


@dataclass(frozen=True)
class SearchContext:
    path: Path
    target: str
    task: str
    categorical: tuple[str, ...]
    settings: Settings
    name: str
    options: dict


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

    def _search(self, workflow, cv, model, tune, scoring, max_trials, grid):
        options, _ = plan(self.task, cv=cv, model=model, tune=tune, scoring=scoring,
                          max_trials=max_trials, grid=grid)
        ctx = SearchContext(self.path, self.target, self.task, self.categorical,
                            self.settings, self.name, options)
        result = self.runtime.run(workflow, ctx)
        self.workflow = workflow
        return result

    def cross_validate(self, cv: int = 3, *, model: str = "default", tune: bool = False,
                       scoring: str | None = None, max_trials: int = 6, grid: dict | None = None) -> dict:
        """Compare on development folds without refitting, writing or replacing a model."""
        return self._search(VALIDATE, cv, model, tune, scoring, max_trials, grid)["selection"]

    def train(self, *, cv: int | None = None, model: str = "default", tune: bool = False,
              scoring: str | None = None, max_trials: int = 6, grid: dict | None = None) -> Self:
        """Opt into CV with cv, model, tune, scoring or a grid. Default training remains one fit."""
        if (cv is None and model == "default" and tune is False and scoring is None
                and grid is None and type(max_trials) is int and max_trials == 6):
            result = self.runtime.run(TRAIN, self)
            self.workflow = TRAIN
        else:
            result = self._search(SEARCH, 3 if cv is None else cv, model, tune, scoring, max_trials, grid)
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

    @property
    def selection(self) -> dict | None:
        """Copy of the most recently trained model's CV report, if requested."""
        return deepcopy(self._trained().get("selection"))

    def evaluate(self) -> dict:
        """Return the held-out metrics measured during the last successful train()."""
        return dict(self._trained()["metrics"])

    @property
    def importance_report(self) -> dict:
        """Method and per-column normalized scores for the most recent successful fit."""
        doc = self._trained()
        if "importance" in doc:
            return deepcopy(doc["importance"])
        from .training import feature_summary
        return feature_summary(self.native)

    def feature_importance(self, method: str = "native", *, repeats: int = 5) -> dict[str, float]:
        """Rank original columns using fitted parameters or held-out permutation scores."""
        doc = self._trained()
        from . import training
        if method == "native":
            values = self.importance_report["values"]
        elif method == "permutation":
            data = training.read_csv(self.path, self.target, self.settings.csv_limit,
                                     doc["task"], doc["declared_categories"])
            if data.digest != doc["dataset_sha256"]:
                raise ValueError("CSV changed since training. Restore the original input before permutation.")
            values = training.permutation_scores(self.native, data, doc["seed"], doc["test_size"],
                                                  self.settings.max_workers, repeats)
        else:
            raise ValueError("Use method='native' or 'permutation'.")
        return dict(sorted(values.items(), key=lambda pair: (-pair[1], pair[0])))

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
