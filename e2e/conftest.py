"""Black-box tests of the running API (#166): HTTP only, checked against docs/API.md and shared/contracts/."""

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import jsonschema
import pytest
from PIL import Image, ImageDraw
from referencing import Registry, Resource

SCHEMAS = {
    p.name.removesuffix(".schema.json"): json.loads(p.read_text("utf-8"))
    for p in (Path(__file__).resolve().parents[1] / "shared" / "contracts").glob("*.schema.json")
}
REGISTRY = Registry().with_resources((s["$id"], Resource.from_contents(s)) for s in SCHEMAS.values())
MESSAGES = {  # docs/API.md 4.1, the codes whose message has no parameter
    "not_found": "Kayıt bulunamadı. Silinmiş ya da süresi dolmuş olabilir.",
    "not_ready": "Önce üç zorunlu fotoğrafı yükleyin ve hataları düzeltin.",
    "job_active": "Bu fotoğraflar için model zaten hazırlanıyor.",
    "job_not_done": "Model henüz hazır değil.",
    "invalid_request": "İstek geçersiz.",
    "invalid_changes": "Değişiklik listesi geçersiz.",
    "queue_full": "Sistem şu an dolu. Biraz sonra tekrar deneyin.",
}


def check_schema(instance, name):
    jsonschema.Draft202012Validator(SCHEMAS[name], registry=REGISTRY).validate(instance)


def ok(response, status=200):
    assert response.status_code == status, response.text
    return response.json()


def check_error(response, status, code):
    """Section 4: the HTTP status, the error shape, the code and, where it is fixed, the message."""
    check_schema(ok(response, status), "api_error")
    error = response.json()["error"]
    assert (error["code"], error["message"]) == (code, MESSAGES.get(code, error["message"]))
    return error


def picture(fmt="JPEG", size=(64, 48), seed=0, **save):
    """An invented picture, a yellow ellipse on blue: never a face (RULES.md 5)."""
    image = Image.new("RGB", size, (40 * seed, 120, 200))
    ImageDraw.Draw(image).ellipse((8, 8, size[0] - 8, size[1] - 8), fill=(250, 200, 60))
    image.save(out := io.BytesIO(), fmt, **save)
    return out.getvalue()


class Api:
    """The steps the web app takes, over HTTP."""

    def __init__(self, base):
        self.http = httpx.Client(base_url=base, timeout=20)

    def capture(self):
        return ok(self.http.post("/api/v1/captures"), 201)

    def put(self, cid, slot, data, name="x.jpg"):
        files = {"file": (name, data, "image/jpeg")}
        return self.http.put(f"/api/v1/captures/{cid}/inputs/{slot}", files=files)

    def ready_capture(self):
        cid = self.capture()["id"]
        answer = [ok(self.put(cid, s, picture(seed=i))) for i, s in enumerate(("front", "right45", "left45"))]
        assert answer[-1]["ready"] is True, answer[-1]
        return answer[-1]

    def start_job(self, cid):
        return ok(self.http.post(f"/api/v1/captures/{cid}/jobs"), 202)

    def wait_job(self, job_id, limit_s=30.0):
        """Poll until done or failed; return every answer seen."""
        seen, end = [ok(self.http.get(f"/api/v1/jobs/{job_id}"))], time.monotonic() + limit_s
        while seen[-1]["status"] not in ("done", "failed"):
            assert time.monotonic() < end, seen[-1]
            time.sleep(0.05)
            seen.append(ok(self.http.get(f"/api/v1/jobs/{job_id}")))
        return seen

    def done_job(self):
        last = self.wait_job(self.start_job(self.ready_capture()["id"])["id"])[-1]
        assert last["status"] == "done", last
        return last


@pytest.fixture(scope="session")
def start_api(tmp_path_factory):
    """Factory: an API with the fake pipeline plus NOSEME_* overrides. Every one is stopped at session end."""
    procs = []

    def start(**settings):
        data = tmp_path_factory.mktemp("api")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = os.environ | {"NOSEME_PIPELINE": "fake", "NOSEME_FAKE_SECONDS": "0.5", **settings}
        env |= {"NOSEME_DATA_DIR": str(data), "PORT": str(port)}
        with open(data / "api.log", "wb") as log:
            procs.append(
                subprocess.Popen([sys.executable, "-m", "noseme_api"], env=env, stdout=log, stderr=log)
            )
        base, end = f"http://127.0.0.1:{port}", time.monotonic() + 30
        while procs[-1].poll() is None and time.monotonic() < end:
            with contextlib.suppress(httpx.TransportError):
                if httpx.get(base + "/healthz", timeout=1).status_code == 200:
                    return Api(base)
            time.sleep(0.1)
        raise RuntimeError("API did not answer /healthz: " + (data / "api.log").read_text(errors="replace"))

    yield start
    for proc in procs:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


@pytest.fixture(scope="session")
def api(start_api):
    return start_api()
