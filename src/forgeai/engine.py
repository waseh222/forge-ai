"""Typed, versioned DAGs over explicitly registered, trusted Python functions."""
from dataclasses import asdict, dataclass
from graphlib import CycleError, TopologicalSorter
from importlib.metadata import PackageNotFoundError, version
from time import perf_counter
from typing import Callable

from packaging.requirements import Requirement


@dataclass(frozen=True)
class Operation:
    name: str
    inputs: tuple[str, ...]
    output: str
    permissions: tuple[str, ...] = ()


@dataclass(frozen=True)
class Adapter:
    name: str
    version: str
    operations: tuple[Operation, ...]
    dependencies: tuple[str, ...]
    resources: str
    limits: str
    loader: Callable[[], dict[str, Callable]]

    def problems(self) -> list[str]:
        issues = []
        for spec in self.dependencies:
            req = Requirement(spec)
            try:
                installed = version(req.name)
                if installed not in req.specifier:
                    issues.append(f"Need {spec}, found {installed}.")
            except PackageNotFoundError:
                issues.append(f"Install {spec}.")
        return issues


class Registry:
    def __init__(self):
        self.adapters: dict[str, Adapter] = {}
        self._functions = {}

    def register(self, adapter: Adapter, *, trusted: bool = False):
        if trusted is not True:
            raise PermissionError("Review adapter code before registering with trusted=True.")
        names = [op.name for op in adapter.operations]
        if not names or len(names) != len(set(names)) or adapter.name in self.adapters:
            raise ValueError("Adapter name and operation names must be unique within their scope.")
        self.adapters[adapter.name] = adapter

    def contract(self, key: str) -> tuple[Adapter, Operation]:
        provider, _, capability = key.partition(".")
        if provider in self.adapters:
            adapter = self.adapters[provider]
            for op in adapter.operations:
                if op.name == capability:
                    return adapter, op
        raise ValueError(f"Unknown operation {key}. Check the registered adapters.")

    def resolve(self, key: str) -> Callable:
        adapter, op = self.contract(key)
        if adapter.name not in self._functions:
            issues = adapter.problems()
            if issues:
                raise RuntimeError(f"{adapter.name}: {' '.join(issues)} Run forge doctor.")
            functions = adapter.loader()
            if any(not callable(functions.get(o.name)) for o in adapter.operations):
                raise TypeError(f"Incomplete implementation of {adapter.name}.")
            self._functions[adapter.name] = functions
        return self._functions[adapter.name][op.name]


@dataclass(frozen=True)
class Step:
    id: str
    operation: str
    inputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class Workflow:
    steps: tuple[Step, ...]
    version: int = 1

    def plan(self, registry: Registry, grants: frozenset[str]) -> list[Step]:
        nodes = {s.id: s for s in self.steps}
        if self.version != 1 or not nodes or len(nodes) != len(self.steps) or "" in nodes:
            raise ValueError("Use IR version 1 with distinct nonempty step IDs.")
        specs = {k: registry.contract(s.operation)[1] for k, s in nodes.items()}
        for key, step in nodes.items():
            if set(step.inputs) - nodes.keys():
                raise ValueError(f"{key}: missing input step")
            op = specs[key]
            types = tuple(specs[i].output for i in step.inputs)
            if types != op.inputs:
                raise TypeError(f"{key}: expected {op.inputs}, received {types}")
            denied = set(op.permissions) - grants
            if denied:
                raise PermissionError(f"{key} needs {sorted(denied)}")
        try:
            order = TopologicalSorter({k: s.inputs for k, s in nodes.items()}).static_order()
            return [nodes[k] for k in order]
        except CycleError as exc:
            raise ValueError("Workflow has a dependency cycle.") from exc

    def describe(self, registry: Registry) -> dict:
        steps = []
        for step in self.steps:
            adapter, contract = registry.contract(step.operation)
            steps.append({**asdict(step), "contract": asdict(contract), "adapter_version": adapter.version})
        return {"version": self.version, "steps": steps}


class Runtime:
    def __init__(self, registry: Registry, grants=()):
        self.registry = registry
        self.grants = frozenset(grants)
        self.trace: list[dict] = []

    def run(self, workflow: Workflow, context) -> dict:
        self.trace.clear()
        plan = workflow.plan(self.registry, self.grants)
        # Resolve every dependency before the first operation can write.
        calls = {s.id: self.registry.resolve(s.operation) for s in plan}
        results = {}
        for step in plan:
            start = perf_counter()
            ok = False
            try:
                results[step.id] = calls[step.id](context, *(results[i] for i in step.inputs))
                ok = True
            except Exception as exc:
                exc.add_note(f"Forge step {step.id} ({step.operation})")
                raise
            finally:
                self.trace.append(dict(step=step.id, ok=ok, ms=(perf_counter() - start) * 1000))
        return results
