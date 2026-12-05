"""Fixtures: a real bus server on a free port with a temp database, and a tiny HTTP caller."""

import importlib.machinery
import importlib.util
import io
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent
TOKEN = "test-token-0123456789abcdef"


def load(filename):
    """Import a tool file (`bus` has no .py) under a private name, without touching sys.path."""
    loader = importlib.machinery.SourceFileLoader(f"agentbus_{Path(filename).stem}", str(TOOL / filename))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(loader.name, loader))
    loader.exec_module(module)
    return module


@pytest.fixture
def url(tmp_path):
    srv = load("server.py").make_server("127.0.0.1", 0, TOKEN, tmp_path / "bus.sqlite3", log=io.StringIO())
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def call(url):
    def call(method, path, body=None, token=TOKEN):
        data = None if body is None else json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        request = urllib.request.Request(url + path, data, headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=20) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    return call
