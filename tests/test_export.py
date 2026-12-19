import json
import os
import subprocess
import sys

import pytest

from forgeai import API
from forgeai.cli import main
from forgeai.store import load


def standalone(path, script, *args):
    # Block Forge imports even if installed into the test interpreter.
    command = ("import runpy,sys; sys.modules['forgeai']=None; sys.path.insert(0,'.'); "
               "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")
    env = dict(os.environ, PYTHONPATH="")
    return subprocess.check_output([sys.executable, "-I", "-c", command, script, *args],
                                   cwd=path, env=env, timeout=60, text=True)


def test_training_export(trained, tmp_path, settings):
    out = trained.export_code("sklearn", tmp_path / "trainer")
    with pytest.raises(FileExistsError):
        trained.export_code(directory=out)
    assert "accuracy" in standalone(out, "test_train.py", trained.path)
    doc = json.loads(standalone(out, "train.py", trained.path))
    assert doc == load(settings.root, trained.name)[0]
    assert not list(out.glob("*.csv"))


@pytest.mark.parametrize("attach", [True, False])
def test_exported_app(attach, trained, settings, tmp_path):
    app = API("Demo", settings=settings).crud("projects")
    if attach:
        app.model("trained_model")
    out = app.export_code(tmp_path / "server")
    checks = standalone(out, "test_api.py")
    assert "DELETE" in checks and ("predict" in checks) == attach
    assert not list(out.glob("*.sqlite3"))


def test_cli(tmp_path, capsys, trained, settings):
    root = ["--root", str(settings.root)]
    assert main(["doctor"]) == 0
    assert json.loads(capsys.readouterr().out)["sklearn"] == []
    assert main(root + ["train", str(trained.path), "--target", "label"]) == 0
    assert json.loads(capsys.readouterr().out)["revision"] == trained.revision
    assert main(root + ["inspect"]) == 0
    assert json.loads(capsys.readouterr().out)["metrics"] == trained.evaluate()
    assert main(root + ["test", "--model", trained.name]) == 0
    assert "POST /predict 200" in json.loads(capsys.readouterr().out)["checks"]
    assert main(root + ["export", str(tmp_path / "app"), "--crud", "things"]) == 0
    assert main(root + ["test"]) == 2
    assert "crud" in json.loads(capsys.readouterr().err)["error"]
