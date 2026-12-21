from .engine import Adapter, Operation, Registry


def _sklearn():
    from . import training, unsupervised, forecasting, recommendation

    def read(ctx):
        return training.read_csv(ctx.path, ctx.target, ctx.settings.csv_limit, ctx.task, ctx.categorical)

    def select(ctx, table):
        s = ctx.settings
        return training.cross_validate(table, s.seed, s.test_size, s.max_workers, **ctx.options)

    def train(ctx, table, selection=None):
        s = ctx.settings
        return training.fit(table, s.seed, s.test_size, s.max_workers, selection)

    def encode(ctx, table, fitted, scores, selection=None):
        return training.make_artifact(table, fitted, scores, ctx.settings.seed, ctx.settings.test_size, selection)

    def discover(ctx, table):
        s = ctx.settings
        return unsupervised.fit(table, s.seed, s.test_size, s.max_workers, ctx.options)

    def snapshot(ctx, table, fitted, scores):
        s = ctx.settings
        return unsupervised.make_artifact(table, fitted, scores, s.seed, s.test_size, ctx.options)

    def read_series(ctx):
        return forecasting.read_series(ctx.path, ctx.time_column, ctx.target, ctx.settings.csv_limit)

    def backtest(ctx, series):
        return forecasting.backtest(series, ctx.options, ctx.settings.max_workers)

    def fit_series(ctx, series, report):
        return forecasting.fit(series, report, ctx.settings.max_workers)

    def interactions(ctx):
        opts = ctx.options
        return recommendation.read(ctx.path, ctx.settings.csv_limit, opts["user_column"],
                                   opts["item_column"], ctx.target, opts["time_column"])

    return {"read_interactions": interactions,
            "fit_recommender": lambda ctx, data: recommendation.fit(data, ctx.options),
            "encode_recommender": lambda ctx, fitted: fitted[1],
            "read_series": read_series, "backtest": backtest, "fit_series": fit_series,
            "encode_series": lambda ctx, *args: forecasting.artifact(*args),
            "discover": discover, "diagnose": lambda ctx, fit: unsupervised.evaluate(fit),
            "snapshot": snapshot, "read": read, "fit": train, "evaluate": lambda ctx, fit: training.evaluate(fit),
            "encode": encode, "select": select, "refit": train, "encode_selected": encode}


def _storage():
    from . import store
    return {"save": lambda ctx, doc: store.save(ctx.settings.root, ctx.name, doc),
            "load": lambda ctx: store.load(ctx.settings.root, ctx.model_name, ctx.revision)}


def _web():
    from .portable import predict
    from .service import build_service

    def build(ctx, loaded=None):
        return build_service(ctx.title, ctx.resources, ctx.database, loaded[0] if loaded else None, predict)

    return {"crud": build, "prediction": build, "combined": build}


def builtins() -> Registry:
    registry = Registry()
    registry.register(Adapter("sklearn", "6", (
        Operation("read_interactions", (), "interactions", ("csv.read",)),
        Operation("fit_recommender", ("interactions",), "recommender"),
        Operation("encode_recommender", ("recommender",), "predictor"),
        Operation("read_series", (), "series", ("csv.read",)),
        Operation("backtest", ("series",), "forecast_selection"),
        Operation("fit_series", ("series", "forecast_selection"), "forecaster"),
        Operation("encode_series", ("series", "forecast_selection", "forecaster"), "predictor"),
        Operation("read", (), "table", ("csv.read",)),
        Operation("discover", ("table",), "unsupervised"),
        Operation("diagnose", ("unsupervised",), "metrics"),
        Operation("snapshot", ("table", "unsupervised", "metrics"), "predictor"),
        Operation("select", ("table",), "selection"),
        Operation("refit", ("table", "selection"), "fitted"),
        Operation("encode_selected", ("table", "fitted", "metrics", "selection"), "predictor"),
        Operation("fit", ("table",), "fitted"),
        Operation("evaluate", ("fitted",), "metrics"),
        Operation("encode", ("table", "fitted", "metrics"), "predictor"),
    ), ("numpy>=1.24,<3", "scikit-learn>=1.6,<2", "threadpoolctl>=3.5,<4"),
        "CPU, in-memory, bounded CSV", "Linear models, trees, random forests, gradient boosting, voting, K-Means, PCA, Isolation Forest, forecasting and item ranking", _sklearn), trusted=True)
    registry.register(Adapter("store", "6", (
        Operation("save", ("predictor",), "revision", ("model.write",)),
        Operation("load", (), "snapshot", ("model.read",)),
    ), (), "Local filesystem", "4 MiB JSON revisions, trusted root", _storage), trusted=True)
    registry.register(Adapter("fastapi", "6", (
        Operation("crud", (), "asgi", ("sqlite.write",)),
        Operation("prediction", ("snapshot",), "asgi"),
        Operation("combined", ("snapshot",), "asgi", ("sqlite.write",)),
    ), ("fastapi>=0.163.2,<1", "pydantic>=2.10,<3", "starlette>=1.6,<2",
        "uvicorn>=0.35,<1", "httpx2>=2.1,<3"),
        "CPU, optional SQLite file", "Local HTTP only", _web), trusted=True)
    return registry
