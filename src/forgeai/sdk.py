"""Local training, forecasting and service builders."""
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

from . import forecasting, recommendation
from .adapters import builtins
from .config import Settings, configure, current, identifier
from .engine import Runtime, Step, Workflow
from .portable import predict
from .search_space import UNSUPERVISED, plan, unsupervised_options

TRAIN = Workflow((
    Step("data", "sklearn.read"),
    Step("fit", "sklearn.fit", ("data",)),
    Step("metrics", "sklearn.evaluate", ("fit",)),
    Step("model", "sklearn.encode", ("data", "fit", "metrics")),
    Step("revision", "store.save", ("model",)),
))


RECOMMEND = Workflow((
    Step("data", "sklearn.read_interactions"),
    Step("fit", "sklearn.fit_recommender", ("data",)),
    Step("model", "sklearn.encode_recommender", ("fit",)),
    TRAIN.steps[4],
))


DISCOVER = Workflow((TRAIN.steps[0],
    Step("fit", "sklearn.discover", ("data",)),
    Step("metrics", "sklearn.diagnose", ("fit",)),
    Step("model", "sklearn.snapshot", ("data", "fit", "metrics")),
    TRAIN.steps[4],
))


BACKTEST = Workflow((
    Step("data", "sklearn.read_series"),
    Step("selection", "sklearn.backtest", ("data",)),
))
FORECAST = Workflow((*BACKTEST.steps,
    Step("fit", "sklearn.fit_series", ("data", "selection")),
    Step("model", "sklearn.encode_series", ("data", "selection", "fit")),
    TRAIN.steps[4],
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
    target: str | None
    task: str
    categorical: tuple[str, ...]
    settings: Settings
    name: str
    options: dict
    time_column: str | None = None


class ML:
    workflow = TRAIN

    def __init__(self, path: str | Path, target: str | None = None, *, name: str = "trained_model",
                 settings: Settings | None = None, task: str = "classification",
                 categorical: list[str] | tuple[str, ...] = (), time_column: str | None = None,
                 user_column: str | None = None, item_column: str | None = None):
        self.user_column = "user_id" if user_column is None else user_column
        self.item_column = "item_id" if item_column is None else item_column
        if task not in recommendation.TASKS and (user_column is not None or item_column is not None):
            raise ValueError("User and item columns require recommendation or ranking.")
        if task not in recommendation.TASKS and task != "forecasting" and time_column is not None:
            raise ValueError("time_column requires task='forecasting'.")
        self.time_column = time_column
        if task in recommendation.TASKS:
            recommendation.columns(self.user_column, self.item_column, target, time_column)
            if categorical:
                raise ValueError("Interaction IDs are already text. Omit categorical overrides.")
        elif task == "forecasting":
            if not target or not time_column or categorical:
                raise ValueError("Forecasting requires time_column, target and no categorical overrides.")
        elif task in UNSUPERVISED:
            if target is not None:
                raise ValueError("Omit target and supply only features for this task.")
        elif task not in ("classification", "regression"):
            raise ValueError(f"Choose a task from classification, regression, forecasting, recommendation, ranking or {tuple(UNSUPERVISED)}.")
        elif target is None:
            raise ValueError("A target is required for classification and regression.")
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
        if self.task in UNSUPERVISED or self.task in recommendation.TASKS:
            raise ValueError("Cross-validation and model search require a supervised task.")
        options, _ = plan(self.task, cv=cv, model=model, tune=tune, scoring=scoring,
                          max_trials=max_trials, grid=grid)
        ctx = SearchContext(self.path, self.target, self.task, self.categorical,
                            self.settings, self.name, options)
        result = self.runtime.run(workflow, ctx)
        self.workflow = workflow
        return result

    def _series(self, workflow, model, horizon, lags, season_length, cv, scoring, tune, grid, max_trials):
        if tune is not False or grid is not None or type(max_trials) is not int or max_trials != 6:
            raise ValueError("Forecasting uses fixed candidates. Set model, horizon, season_length or lags.")
        opts = forecasting.options(model, 1 if horizon is None else horizon, 7 if lags is None else lags,
                                   season_length, 3 if cv is None else cv, "rmse" if scoring is None else scoring)
        ctx = SearchContext(self.path, self.target, self.task, (), self.settings, self.name, opts, self.time_column)
        result = self.runtime.run(workflow, ctx)
        self.workflow = workflow
        return result

    def cross_validate(self, cv: int = 3, *, model: str = "default", tune: bool = False,
                       scoring: str | None = None, max_trials: int = 6, grid: dict | None = None,
                       horizon: int | None = None, lags: int | None = None,
                       season_length: int | None = None) -> dict:
        """Compare on development folds without refitting, writing or replacing a model."""
        if self.task == "forecasting":
            return self._series(BACKTEST, model, horizon, lags, season_length, cv, scoring,
                                tune, grid, max_trials)["selection"]
        if any(v is not None for v in (horizon, lags, season_length)):
            raise ValueError("Forecast options require task='forecasting'.")
        return self._search(VALIDATE, cv, model, tune, scoring, max_trials, grid)["selection"]

    def train(self, *, cv: int | None = None, model: str = "default", tune: bool = False,
              scoring: str | None = None, max_trials: int = 6, grid: dict | None = None,
              n_clusters: int | None = None, n_components: int | None = None,
              contamination: float | None = None, horizon: int | None = None,
              lags: int | None = None, season_length: int | None = None, k: int | None = None) -> Self:
        """Fit one model or opt into supervised cross-validation and search."""
        if self.task in recommendation.TASKS:
            if (any(v is not None for v in (cv, scoring, grid, n_clusters, n_components, contamination,
                                            horizon, lags, season_length)) or tune is not False
                    or type(max_trials) is not int or max_trials != 6):
                raise ValueError("Use only model and k for recommendation and ranking.")
            estimator = "item_cosine" if model == "default" else model
            if estimator not in recommendation.MODELS:
                raise ValueError("Choose item_cosine or popularity.")
            cutoff = 10 if k is None else k
            recommendation.check_k(cutoff)
            options = dict(task=self.task, estimator=estimator, user_column=self.user_column,
                           item_column=self.item_column, target=self.target, time_column=self.time_column,
                           seed=self.settings.seed, test_size=self.settings.test_size, parameters={"k": cutoff})
            ctx = SearchContext(self.path, self.target, self.task, (), self.settings, self.name, options)
            result = self.runtime.run(RECOMMEND, ctx)
            self.workflow = RECOMMEND
        elif k is not None:
            raise ValueError("k requires recommendation or ranking.")
        elif self.task == "forecasting":
            if any(v is not None for v in (n_clusters, n_components, contamination)):
                raise ValueError("Unsupervised parameters cannot be used with forecasting.")
            result = self._series(FORECAST, model, horizon, lags, season_length, cv, scoring, tune, grid, max_trials)
        elif any(v is not None for v in (horizon, lags, season_length)):
            raise ValueError("Forecast options require task='forecasting'.")
        elif self.task in UNSUPERVISED:
            if (cv is not None or tune is not False or scoring is not None or grid is not None
                    or type(max_trials) is not int or max_trials != 6):
                raise ValueError("Cross-validation and tuning require a supervised task.")
            options = unsupervised_options(self.task, model, n_clusters=n_clusters,
                                           n_components=n_components, contamination=contamination)
            ctx = SearchContext(self.path, None, self.task, self.categorical, self.settings, self.name, options)
            result = self.runtime.run(DISCOVER, ctx)
            self.workflow = DISCOVER
        elif any(v is not None for v in (n_clusters, n_components, contamination)):
            raise ValueError("Unsupervised parameters require an unsupervised task.")
        elif (cv is None and model == "default" and tune is False and scoring is None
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

    @property
    def parameters(self) -> dict:
        """Return fitted task settings, including defaults."""
        doc = self._trained()
        return deepcopy(doc.get("parameters", doc.get("selection", {}).get("best_params", {})))

    def evaluate(self) -> dict:
        """Return diagnostics measured during the last successful train()."""
        return dict(self._trained()["metrics"])

    @property
    def importance_report(self) -> dict:
        """Method and per-column normalized scores for the most recent successful fit."""
        doc = self._trained()
        if self.task not in ("classification", "regression"):
            raise ValueError("Feature importance requires classification or regression.")
        if "importance" in doc:
            return deepcopy(doc["importance"])
        from .training import feature_summary
        return feature_summary(self.native)

    def feature_importance(self, method: str = "native", *, repeats: int = 5) -> dict[str, float]:
        """Rank original columns using fitted parameters or held-out permutation scores."""
        doc = self._trained()
        if self.task not in ("classification", "regression"):
            raise ValueError("Feature importance requires classification or regression.")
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

    def transform(self, features: dict) -> list[float]:
        if self.task != "dimensionality_reduction":
            raise ValueError("transform requires a dimensionality_reduction model.")
        return self.predict(features)

    def anomaly_score(self, features: dict) -> float:
        if self.task != "anomaly_detection":
            raise ValueError("anomaly_score requires an anomaly_detection model.")
        return self.predict(features)["score"]

    def recommend(self, user_id: str, k: int | None = None, *, include_seen: bool = False) -> list[dict]:
        """Suggest up to k items. Unknown users receive the popularity ranking."""
        return recommendation.query(self._trained(), user_id, k, include_seen=include_seen)

    def rank(self, user_id: str, candidates: list[str], k: int | None = None, *,
             include_seen: bool = False) -> list[dict]:
        """Score and order a supplied list of catalog items."""
        if candidates is None:
            raise ValueError("Provide candidate item IDs.")
        return recommendation.query(self._trained(), user_id, k, candidates=candidates, include_seen=include_seen)

    def forecast(self, steps: int | None = None) -> list[dict]:
        """Issue dated predictions after the last observed timestamp."""
        return forecasting.forecast(self._trained(), steps)

    def predict(self, features: dict) -> str | float | int | list[float] | dict:
        return predict(self._trained(), features)

    def create_site(self, port: int = 8000, *, open_browser: bool = True, block: bool = True):
        """Open an interactive site for this fit. Use block=False in a notebook."""
        doc = self._trained()
        from .site import launch
        importance = self.importance_report if self.task in ("classification", "regression") else None
        return launch(self.name, doc, self.revision, port=port, open_browser=open_browser, block=block,
                      target=self.target, importance=importance)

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
