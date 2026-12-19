from pathlib import Path

import pytest

from forgeai import ML, Settings

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def clean_token(monkeypatch):
    monkeypatch.delenv("FORGE_TOKEN", raising=False)


@pytest.fixture
def settings(tmp_path):
    return Settings(root=tmp_path / "state")


@pytest.fixture
def trained(settings):
    return ML(EXAMPLES / "dataset.csv", "label", settings=settings).train()
