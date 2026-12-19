from .engine import Adapter, Operation, Registry


def _sklearn():
    from . import training

    def read(ctx):
        return training.read_csv(ctx.path, ctx.target, ctx.settings.csv_limit, ctx.task, ctx.categorical)

    def train(ctx, table):
        s = ctx.settings
        return training.fit(table, s.seed, s.test_size, s.max_workers)

    def encode(ctx, table, fitted, scores):
        return training.make_artifact(table, fitted, scores, ctx.settings.seed, ctx.settings.test_size)

    return {"read": read, "fit": train, "evaluate": lambda ctx, fit: training.evaluate(fit),
            "encode": encode}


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
    registry.register(Adapter("sklearn", "2", (
        Operation("read", (), "table", ("csv.read",)),
        Operation("fit", ("table",), "fitted"),
        Operation("evaluate", ("fitted",), "metrics"),
        Operation("encode", ("table", "fitted", "metrics"), "linear"),
    ), ("numpy>=1.24,<3", "scikit-learn>=1.6,<2", "threadpoolctl>=3.5,<4"),
        "CPU, in-memory, bounded CSV", "Tabular logistic classification and ridge regression", _sklearn), trusted=True)
    registry.register(Adapter("store", "2", (
        Operation("save", ("linear",), "revision", ("model.write",)),
        Operation("load", (), "snapshot", ("model.read",)),
    ), (), "Local filesystem", "4 MiB JSON revisions, trusted root", _storage), trusted=True)
    registry.register(Adapter("fastapi", "2", (
        Operation("crud", (), "asgi", ("sqlite.write",)),
        Operation("prediction", ("snapshot",), "asgi"),
        Operation("combined", ("snapshot",), "asgi", ("sqlite.write",)),
    ), ("fastapi>=0.163.2,<1", "pydantic>=2.10,<3", "starlette>=1.6,<2",
        "uvicorn>=0.35,<1", "httpx2>=2.1,<3"),
        "CPU, optional SQLite file", "Local HTTP only", _web), trusted=True)
    return registry
