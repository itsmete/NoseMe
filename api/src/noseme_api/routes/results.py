"""Result endpoints (docs/API.md sections 3.4 and 3.5): the files of a done job, and the export zip."""

import io
import json
import zipfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse, Response
from jsonschema import Draft202012Validator
from jsonschema.exceptions import best_match
from pydantic import BaseModel, ConfigDict

from noseme_api.errors import ApiError
from noseme_api.jobs import Job, now

router = APIRouter(prefix="/api/v1")
CONTRACTS = Path(__file__).resolve().parents[4] / "shared" / "contracts"  # the repo root, as pipeline/fake.py
CHANGES = Draft202012Validator(json.loads((CONTRACTS / "changes.schema.json").read_text("utf-8")))
NO_STORE = {"Cache-Control": "no-store"}  # section 3.4: a shared device keeps no face data
JSON = "application/json"
TYPES = {"head.glb": "model/gltf-binary", "head.obj": "text/plain", "head.mtl": "text/plain",
         "texture.png": "image/png", "tools.json": JSON, "landmarks.json": JSON, "views.json": JSON,
         "report.json": JSON}  # fmt: skip  # section 3.4: the only names, with their content types
MODEL_FILES = {"glb": ("head.glb",), "obj": ("head.obj", "head.mtl", "texture.png")}  # section 3.5


def done_job(job_id: str, request: Request) -> Job:
    """The job of the path when its files can be served: 404 if unknown or being deleted, 409 until done."""
    state = request.app.state
    if state.worker.is_cancelled(job_id):  # CASE: deleted, but still stopping: it is gone already
        raise ApiError("not_found")
    job = state.jobs.get(job_id)  # 404 for an unknown or malformed id
    # DECISION: a failed job has no files either, so it answers 409 like a running one
    if job.status != "done":
        raise ApiError("job_not_done")
    return job


DoneJob = Annotated[Job, Depends(done_job)]  # DECISION: a dependency, so a bad job answers before a bad body


@router.get("/jobs/{job_id}/files/{name}")
def read_file(name: str, job: DoneJob) -> FileResponse:
    # DECISION: the name is looked up in TYPES first, so a request value never becomes a path
    if name not in TYPES or not (job.out_dir / name).is_file():  # CASE: a stub stage did not write it
        raise ApiError("not_found")
    return FileResponse(job.out_dir / name, media_type=TYPES[name], headers=NO_STORE)  # streamed in chunks


class ExportRequest(BaseModel):
    """api_export.schema.json. DECISION: `changes` stays raw here, so every problem with it is
    `invalid_changes` (checked below) and only the other fields give `invalid_request`."""

    model_config = ConfigDict(extra="forbid")
    format: Literal["glb", "obj"]
    changes: Any = None


def invalid(detail: str) -> ApiError:
    return ApiError("invalid_changes", {"detail": detail})


def check_changes(changes: Any, out_dir: Path) -> None:
    """Section 3.5: the schema, then this job's tools.json: id known, same unit, value from min to max."""
    schema_error = best_match(CHANGES.iter_errors(changes))
    if schema_error:
        raise invalid(f"{schema_error.json_path}: {schema_error.message}")
    try:
        tools = json.loads((out_dir / "tools.json").read_text("utf-8"))["tools"]
    except OSError:  # CASE: a stub stage did not write it
        raise ApiError("not_found") from None
    by_id = {tool["id"]: tool for tool in tools}
    for i, change in enumerate(changes["changes"]):
        tool, where = by_id.get(change["id"]), f"$.changes[{i}]"
        if tool is None:
            raise invalid(f"{where}: {change['id']} is not a tool of this model")
        if change["unit"] != tool["unit"]:
            raise invalid(f"{where}: {change['id']} is in {tool['unit']}, not {change['unit']}")
        if not tool["min"] <= change["value"] <= tool["max"]:  # written so that NaN fails too
            raise invalid(f"{where}: {change['id']} must be from {tool['min']} to {tool['max']}")


@router.post("/jobs/{job_id}/export")
def export(body: ExportRequest, job: DoneJob) -> Response:
    check_changes(body.changes, job.out_dir)
    names = MODEL_FILES[body.format]
    if not all((job.out_dir / name).is_file() for name in names):  # CASE: a stub stage did not write one
        raise ApiError("not_found")
    zipped = io.BytesIO()  # the API keeps no copy: the zip lives in memory until it is sent
    with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(job.out_dir / name, name)  # the unedited model (decision 9), read in chunks
        archive.writestr("changes.json", json.dumps(body.changes, indent=2, ensure_ascii=False))
    disposition = f'attachment; filename="noseme-{now():%Y%m%d-%H%M%S}.zip"'
    # DECISION: the zip is no-store too, it holds the face
    headers = NO_STORE | {"Content-Disposition": disposition}
    return Response(zipped.getvalue(), media_type="application/zip", headers=headers)
