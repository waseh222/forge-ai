"""Optional, loopback-only browser playground for one fitted model revision."""
import socket
import threading
import time
import webbrowser
from pathlib import Path

from .adapters import builtins
from .portable import predict

ASSETS = Path(__file__).with_name("web")
PUBLIC_FILES = {"/": "index.html", "/studio.css": "studio.css", "/studio.js": "studio.js"}


def build_site(name, document, revision, *, importance=None, target=None):
    """Keep model parameters, filesystem paths and raw training rows out of the page."""
    issues = builtins().adapters["fastapi"].problems()
    if issues:
        raise RuntimeError("Install forgeai-local[api] to use create_site(). " + " ".join(issues))
    from fastapi.responses import FileResponse
    from .service import build_service

    app = build_service("Forge AI", (), None, document, predict, site_paths=frozenset(PUBLIC_FILES))

    def asset(path):
        def serve_file():
            return FileResponse(path)
        return serve_file

    for route, filename in PUBLIC_FILES.items():
        app.add_api_route(route, asset(ASSETS / filename), methods=["GET"], include_in_schema=False)

    @app.get("/studio/model", include_in_schema=False)
    def details():
        task = document.get("task", "classification")
        fields = document.get("features", [])
        defaults = document.get("fill")
        if defaults is None and fields:
            defaults = dict(zip(fields, document["mean"], strict=True))
        preview = None
        if task in ("recommendation", "ranking"):
            preview = "new-user"
            suffix = 0
            while preview in document["state"]:
                suffix += 1
                preview = f"new-user-{suffix}"
        return dict(name=name, revision=revision, metrics=document["metrics"], preview_user=preview,
                    target=document.get("target", target), categories=document.get("categories", {}),
                    defaults=defaults, selection=document.get("selection"),
                    importance=document.get("importance", importance), format=document["format"],
                    endpoint={"forecasting": "/forecast", "ranking": "/recommend",
                              "recommendation": "/recommend"}.get(task, "/predict"))
    return app


class LocalSite:
    """A running Uvicorn server. Use close() or a with block to stop it."""

    def __init__(self, app, port):
        import uvicorn

        self.app = app
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self._socket.bind(("127.0.0.1", port))
        except OSError as exc:
            self._socket.close()
            raise OSError(f"Cannot use localhost port {port}. Try another port or port=0.") from exc
        self.port = self._socket.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._server = uvicorn.Server(uvicorn.Config(
            app, host="127.0.0.1", port=self.port, access_log=False, log_level="warning",
            proxy_headers=False, ws="none", limit_concurrency=32, timeout_graceful_shutdown=3))
        self._thread = threading.Thread(target=self._server.run, kwargs={"sockets": [self._socket]},
                                        name=f"ForgeSite-{self.port}", daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 10
        try:
            while not self._server.started:
                if not self._thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("Local site failed to start.")
                time.sleep(0.02)
        except BaseException:
            self.close()
            raise

    def close(self):
        self._server.should_exit = True
        self._thread.join(timeout=6)
        if self._thread.is_alive():
            raise RuntimeError("The site is still finishing active requests.")
        self._socket.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def launch(name, document, revision, *, port=8000, open_browser=True, block=True, **metadata):
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("Use an integer port from 0 to 65535.")
    if type(open_browser) is not bool or type(block) is not bool:
        raise ValueError("open_browser and block must be booleans.")
    site = LocalSite(build_site(name, document, revision, **metadata), port)
    detached = False
    try:
        print(f"Forge AI site running at {site.url}" + ("  (Ctrl+C to stop)" if block else ""), flush=True)
        if open_browser:
            try:
                webbrowser.open_new_tab(site.url)
            except (webbrowser.Error, OSError):
                print("Open the local URL above in a browser.", flush=True)
        if not block:
            detached = True
            return site
        while site._thread.is_alive():
            site._thread.join(timeout=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        if not detached:
            site.close()
