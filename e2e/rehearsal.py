"""Test-day rehearsal: run N captures in a row through the HTTP API and print the jury's clock.

Per capture: create, upload front/right45/left45, start the job, poll it, download every file, export a
GLB with one change, delete the capture. The headline is "upload -> files ready": from the first upload
byte to the last downloaded file (project report 9.4: photos uploaded to editable model on screen).

    uv run python e2e/rehearsal.py --base-url http://127.0.0.1:8000 --captures 3 [--photos DIR] [--keep]

Without --photos it uploads invented Pillow images (no face), which only the fake pipeline accepts.
With --photos DIR it uses DIR/s01/front.jpg, right45.jpg, left45.jpg, then s02, ... (FLAME-only renders).
Exit code 1 when a job fails, times out or a step answers an error.
"""

from __future__ import annotations

import argparse
import io
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx
from PIL import Image, ImageDraw

SLOTS = ("front", "right45", "left45")
STAGES = ("qc", "landmarks", "fit", "nose", "texture", "tools", "export")


def invented_photo(capture: int, slot: str) -> bytes:
    """A made-up JPEG: a gradient with circles. No face, no person."""
    img = Image.new("RGB", (768, 1024))
    draw = ImageDraw.Draw(img)
    for y in range(0, 1024, 8):
        draw.rectangle((0, y, 768, y + 8), fill=(40 + y // 8, 90 + 17 * capture % 120, 160))
    for i in range(SLOTS.index(slot) + 3):
        x, y = 120 + 150 * i, 300 + 60 * i
        draw.ellipse((x, y, x + 120, y + 120), fill=(230, 200 - 30 * i, 90))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    return buf.getvalue()


def photo_bytes(photos: Path | None, capture: int, slot: str) -> bytes:
    if photos is None:
        return invented_photo(capture, slot)
    return (photos / f"s{capture:02d}" / f"{slot}.jpg").read_bytes()


def check(r: httpx.Response, what: str) -> httpx.Response:
    if r.status_code >= 400:
        raise RuntimeError(f"{what}: HTTP {r.status_code} {r.text[:300]}")
    return r


def iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def run_capture(client: httpx.Client, n: int, args, limits: dict) -> dict:
    row: dict = {"capture": n, "ok": False}
    cap = check(client.post("/api/v1/captures"), "create capture").json()
    try:
        t0 = time.perf_counter()
        for slot in SLOTS:
            data = photo_bytes(args.photos, n, slot)
            r = client.put(
                f"/api/v1/captures/{cap['id']}/inputs/{slot}", files={"file": (f"{slot}.jpg", data)}
            )
            cap = check(r, f"upload {slot}").json()
        row["upload"] = time.perf_counter() - t0
        if not cap["ready"]:
            raise RuntimeError(f"capture not ready after upload, qc: {cap['qc']}")
        t_job = time.perf_counter()
        job = check(client.post(f"/api/v1/captures/{cap['id']}/jobs"), "start job").json()
        seen: dict[str, float] = {}  # first time each status/stage was seen, from t_job
        timeout = limits["job_timeout_s"]
        while job["status"] not in ("done", "failed"):
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError(f"job {job['id']} over job_timeout_s={timeout}")
            time.sleep(limits["poll_ms"] / 1000)
            job = check(client.get(f"/api/v1/jobs/{job['id']}"), "poll job").json()
            key = job["stage"] if job["status"] == "running" else job["status"]
            seen.setdefault(key, time.perf_counter() - t_job)
        if job["status"] == "failed":
            raise RuntimeError(f"job failed: {job['error']}")
        created, started, finished = iso(job["created_at"]), iso(job["started_at"]), iso(job["finished_at"])
        row["queue"] = (started - created).total_seconds() if started else 0.0
        row["job"] = (finished - created).total_seconds() if finished else seen["done"]
        order = [k for k in (*STAGES, "done") if k in seen]
        row["stages"] = {a: seen[b] - seen[a] for a, b in zip(order, order[1:], strict=False)}
        t_dl = time.perf_counter()
        files = {}
        for name, path in job["files"].items():
            files[name] = check(client.get(path), f"download {name}").content
        t_ready = time.perf_counter()
        row["download"] = t_ready - t_dl
        row["headline"] = t_ready - t0
        if "report.json" in files:
            report = httpx.Response(200, content=files["report.json"]).json()
            row["report"] = {s["id"]: s["ms"] / 1000 for s in report.get("stages", [])}
        row["zip"] = export_glb(client, job["id"], files.get("tools.json"))
        row["ok"] = True
    finally:
        if not args.keep:
            try:
                check(client.delete(f"/api/v1/captures/{cap['id']}"), "delete capture")
            except (RuntimeError, httpx.HTTPError) as error:  # never hides an error already on its way out
                row["ok"] = False
                row.setdefault("error", str(error))
    return row


def export_glb(client: httpx.Client, job_id: str, tools_raw: bytes | None) -> float:
    """POST export with one change (the first tool at its max), as the editor would. Returns seconds.

    With no tools (the real pipeline may write "tools": []) it exports with no change, as the schema allows.
    """
    tools = httpx.Response(200, content=tools_raw).json()["tools"] if tools_raw else []
    changes = [{"id": t["id"], "value": t["max"], "unit": t["unit"]} for t in tools[:1]]
    body = {
        "format": "glb",
        "changes": {
            "version": "1.0",
            "model": "head.glb",
            "tools_version": "1.0",
            "created_at": datetime.now(UTC).isoformat(),
            "changes": changes,
        },
    }
    t = time.perf_counter()
    r = check(client.post(f"/api/v1/jobs/{job_id}/export", json=body), "export")
    if not r.content.startswith(b"PK"):
        raise RuntimeError("export is not a zip")
    return time.perf_counter() - t


def fmt(v: float | None) -> str:
    return "-" if v is None else f"{v:7.2f}"


def print_table(rows: list[dict]) -> None:
    cols = ["upload", "queue", *STAGES, "job", "download", "zip", "headline"]
    print("Seconds. Stages as seen by polling, so +-poll_ms. report: report.json stage times (fake: fixed).")
    print("job = created -> finished (server). zip = GLB export. headline = upload -> files ready.")
    print(f"{'capture':<9}" + "".join(f"{c:>10}" for c in cols))
    for row in rows:
        if not row["ok"]:
            print(f"{row['capture']:<9}FAILED: {row.get('error')}")
            continue
        cells = []
        for c in cols:
            v = row["stages"].get(c) if c in STAGES else row.get(c)
            cells.append(f"{fmt(v):>10}")
        print(f"{row['capture']:<9}" + "".join(cells))
        if row.get("report"):
            print(f"{'  report':<9}" + " " * 20 + "".join(f"{fmt(row['report'].get(s)):>10}" for s in STAGES))
    ok = [r for r in rows if r["ok"]]
    for name, fn in (("min", min), ("median", statistics.median), ("max", max)):
        if not ok:
            break
        cells = []
        for c in cols:
            vals = [r["stages"].get(c) if c in STAGES else r.get(c) for r in ok]
            vals = [v for v in vals if v is not None]
            cells.append(f"{fmt(fn(vals) if vals else None):>10}")
        print(f"{name:<9}" + "".join(cells))
    if ok:
        worst = max(r["headline"] for r in ok)
        print(f"\nWorst upload -> files ready: {worst:.2f} s ({'under' if worst < 60 else 'OVER'} 60 s)")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--captures", type=int, default=3)
    p.add_argument("--photos", type=Path, help="folder of sNN/front.jpg, right45.jpg, left45.jpg")
    p.add_argument("--keep", action="store_true", help="do not delete the captures at the end")
    args = p.parse_args()
    with httpx.Client(base_url=args.base_url, timeout=60) as client:
        health = check(client.get("/healthz"), "healthz").json()
        limits = check(client.get("/api/v1/limits"), "limits").json()
        print(
            f"{args.base_url}: pipeline={health['pipeline']} ready={health['ready']} "
            f"poll_ms={limits['poll_ms']} job_timeout_s={limits['job_timeout_s']}"
        )
        rows = []
        for n in range(1, args.captures + 1):
            try:
                rows.append(run_capture(client, n, args, limits))
            except Exception as error:  # one bad capture gives a FAILED row, never stops the table
                rows.append({"capture": n, "ok": False, "error": f"{type(error).__name__}: {error}"})
    print_table(rows)
    return 0 if all(r["ok"] for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
