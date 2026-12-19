"""Actual server lifecycle on an ephemeral IPv4 loopback port."""
import http.client
import json
import socket
import subprocess
import sys
import time
from contextlib import contextmanager


@contextmanager
def running(root):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [sys.executable, "-m", "forgeai", "--root", str(root), "serve", "--port", str(port),
               "--name", "Demo", "--model", "trained_model", "--crud", "projects"]
    server = subprocess.Popen(command)
    try:
        deadline = time.monotonic() + 30
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                    break
            except OSError:
                time.sleep(0.05)
        else:
            raise RuntimeError("Loopback service failed to start.")
        yield http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait(timeout=10)


def test_http_restart(trained, settings):
    with running(settings.root) as c:
        c.request("POST", "/projects", '{"name":"Local"}', {"Content-Type": "application/json"})
        assert json.load(c.getresponse())["id"] == 1
        sample = dict(sessions=3, days_idle=14, tickets=1)
        c.request("POST", "/predict", json.dumps(dict(features=sample)), {"Content-Type": "application/json"})
        assert json.load(c.getresponse())["prediction"] == trained.predict(sample)
        c.close()
    with running(settings.root) as c:
        c.request("GET", "/projects/1")
        assert json.load(c.getresponse())["name"] == "Local"
        c.close()
