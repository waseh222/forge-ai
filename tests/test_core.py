import json
import subprocess
import sys

import pytest

from forgeai import API, Forge, ML, Settings
from forgeai.adapters import builtins
from forgeai.engine import Adapter, Operation, Registry, Runtime, Step, Workflow


@pytest.mark.parametrize("options", [
    {"mode": "cloud"}, {"version": 2}, {"seed": True}, {"test_size": 1.5},
    {"max_workers": 0}, {"max_ram": "0GB"}, {"auto_download": True}, {"api_budget": 1},
    {"require_approval": False}, {"reproducible": False}, {"prefer_local": False},
])
def test_settings(options):
    with pytest.raises(ValueError):
        Settings(**options)


def test_overrides(tmp_path):
    from contextvars import Context
    def run():
        first = Forge.config(root=tmp_path, max_workers=2, max_ram="6GB")
        app = Forge.project("Test")
        second = Forge.config(seed=10)
        assert app.settings == first and second.seed == 10 and second.root == tmp_path
    Context().run(run)


def test_lightweight_import():
    code = "import forgeai, sys;print(set(['sklearn','fastapi','numpy']) & sys.modules.keys())"
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "set()"


def test_registry_and_gates():
    calls = []
    def loader():
        calls.append("load")
        return {"start": lambda ctx: ctx, "double": lambda ctx, x: x * 2}
    adapter = Adapter("numbers", "1", (Operation("start", (), "integer"),
                                      Operation("double", ("integer",), "integer", ("compute",))),
                      (), "CPU", "trusted input", loader)
    reg = Registry()
    with pytest.raises(PermissionError):
        reg.register(adapter)
    reg.register(adapter, trusted=True)
    with pytest.raises(ValueError):
        reg.register(adapter, trusted=True)
    graph = Workflow((Step("b", "numbers.double", ("a",)), Step("a", "numbers.start")))
    with pytest.raises(PermissionError):
        Runtime(reg).run(graph, 3)
    assert not calls
    rt = Runtime(reg, {"compute"})
    assert rt.run(graph, 3)["b"] == 6
    assert rt.run(graph, 4)["b"] == 8
    assert calls == ["load"] and [t["step"] for t in rt.trace] == ["a", "b"]
    with pytest.raises(ValueError, match="cycle"):
        rt.run(Workflow((Step("a", "numbers.double", ("a",)),)), 0)
    with pytest.raises(ValueError, match="missing"):
        rt.run(Workflow((Step("a", "numbers.double", ("b",)),)), 0)


def test_preflight_and_ir():
    reg = builtins()
    assert "adapter_version" in json.dumps(ML.workflow.describe(reg))
    with pytest.raises(ValueError, match="Unknown"):
        reg.resolve("not.installed")
    with pytest.raises(TypeError, match="expected"):
        Runtime(reg, {"model.read"}).run(Workflow((
            Step("a", "store.load"), Step("b", "sklearn.fit", ("a",)))), None)
    with pytest.raises(ValueError):
        Workflow((Step("a", "store.load"),) * 2).plan(reg, frozenset())
    with pytest.raises(ValueError):
        API("Empty").workflow


def test_diagnostics():
    reg = Registry()
    op = (Operation("x", (), "out"),)
    reg.register(Adapter("bad", "1", op, ("packaging<1", "forge-missing-test>=1"),
                         "CPU", "", lambda: {}), trusted=True)
    with pytest.raises(RuntimeError, match="forge doctor"):
        reg.resolve("bad.x")
    reg.register(Adapter("partial", "1", op, (), "CPU", "", lambda: {}), trusted=True)
    with pytest.raises(TypeError, match="Incomplete"):
        reg.resolve("partial.x")
