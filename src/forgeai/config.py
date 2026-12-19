"""Local execution policy. Builders snapshot the active settings at construction."""
import re
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    version: int = 1
    root: Path = Path(".forge")
    mode: str = "local"
    seed: int = 42
    test_size: float = 0.25
    max_workers: int = 1
    max_ram: str = "6GB"
    api_budget: int = 0
    prefer_local: bool = True
    reproducible: bool = True
    auto_download: bool = False
    require_approval: bool = True

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1 or self.mode != "local":
            raise ValueError("Use configuration version 1 and mode='local'.")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer.")
        if type(self.test_size) is not float or not 0 < self.test_size < 1:
            raise ValueError("test_size must be a fraction between 0 and 1.")
        if type(self.max_workers) is not int or not 1 <= self.max_workers <= 32:
            raise ValueError("Choose max_workers from 1 through 32.")
        if not isinstance(self.max_ram, str) or not re.fullmatch(r"[1-9][0-9]{0,2}GB", self.max_ram):
            raise ValueError("Use whole GB for max_ram, e.g. '6GB'.")
        if (type(self.api_budget) is not int or self.api_budget != 0 or self.prefer_local is not True
                or self.reproducible is not True or self.auto_download is not False
                or self.require_approval is not True):
            raise ValueError("Only local, reproducible, zero-cost policy with approvals and no downloads is supported.")
        root = Path(self.root).resolve()
        if root.exists() and not root.is_dir():
            raise ValueError("Choose a directory for root.")
        object.__setattr__(self, "root", root)

    @property
    def csv_limit(self) -> int:
        # Admission heuristic, not a process memory limit.
        return min(32 * 1024**2, int(self.max_ram[:-2]) * 10**9 // 128)


_active: ContextVar[Settings | None] = ContextVar("forge_settings", default=None)


def current() -> Settings:
    return _active.get() or Settings()


def configure(**changes) -> Settings:
    settings = replace(current(), **changes)
    _active.set(settings)
    return settings


def identifier(name: str) -> str:
    if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,62}", name)
            or re.fullmatch(r"CON|PRN|AUX|NUL|(?:COM|LPT)[0-9]", name, re.I)):
        raise ValueError("Use a portable identifier starting with a letter, then letters, digits, '-' or '_' (up to 63).")
    return name
