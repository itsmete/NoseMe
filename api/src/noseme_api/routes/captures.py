"""Capture endpoints (docs/API.md section 3.2): create, read, put or remove one input slot or extra photo."""

import tempfile
from pathlib import Path
from typing import Annotated, BinaryIO

from fastapi import APIRouter, Depends, Request, Response, UploadFile

from noseme_api.cleanup import delete_capture
from noseme_api.errors import UNSUPPORTED_VIDEO, ApiError
from noseme_api.routes.health import MB
from noseme_api.sniff import accepts, sniff
from noseme_api.store import Slot, Store, check_idle, get_store, public

router = APIRouter(prefix="/api/v1/captures")
StoreDep = Annotated[Store, Depends(get_store)]


def receive(source: BinaryIO, slot: str, max_mb: int, folder: Path) -> tuple[Path, str]:
    """Copy an upload into a temp file in `folder`, 1 MB at a time, and give back (path, type).

    It stops at the first byte over the limit, so a video is never held whole in memory.
    A 415 or a 413 leaves no file behind.
    """
    chunk = source.read(MB)
    mime = sniff(chunk)
    if not accepts(slot, mime):
        raise ApiError("unsupported_file", message=UNSUPPORTED_VIDEO if slot == "video" else None)
    size = 0
    try:
        out = tempfile.NamedTemporaryFile(dir=folder, suffix=".part", delete=False)
    except FileNotFoundError:  # CASE: the capture was deleted while the file arrived
        raise ApiError("not_found") from None
    with out:
        try:
            while chunk:
                size += len(chunk)
                if size > max_mb * MB:
                    raise ApiError("file_too_large", {"max_mb": max_mb})
                out.write(chunk)
                chunk = source.read(MB)
        except BaseException:
            Path(out.name).unlink(missing_ok=True)  # CASE: the folder went with a delete, so did the file
            raise
    return Path(out.name), mime


@router.post("", status_code=201)
def create_capture(request: Request, store: StoreDep) -> dict:
    return public(store.create(request.app.state.settings.captures_max))


@router.get("/{capture_id}")
def read_capture(capture_id: str, store: StoreDep) -> dict:
    return public(store.get(capture_id))


@router.put("/{capture_id}/inputs/{slot}")
def put_input(capture_id: str, slot: Slot, file: UploadFile, request: Request, store: StoreDep) -> dict:
    settings = request.app.state.settings
    folder = store.inputs_dir(capture_id)  # an unknown capture answers 404 before the file is read
    max_mb = settings.video_max_mb if slot == "video" else settings.photo_max_mb
    part, mime = receive(file.file, slot, max_mb, folder)
    try:
        with store.lock(capture_id):  # a job cannot start while the input changes
            check_idle(store.get(capture_id), request.app.state.jobs)
            record = store.put_input(capture_id, slot, part, mime, request.app.state.pipeline.check_photos)
        return public(record)
    finally:
        part.unlink(missing_ok=True)  # CASE: still there only if something failed before the move into place


@router.delete("/{capture_id}/inputs/{slot}")
def delete_input(capture_id: str, slot: Slot, request: Request, store: StoreDep) -> dict:
    with store.lock(capture_id):  # a job cannot start while the input changes
        check_idle(store.get(capture_id), request.app.state.jobs)
        return public(store.remove_input(capture_id, slot, request.app.state.pipeline.check_photos))


@router.post("/{capture_id}/extras", status_code=201)
def post_extra(
    capture_id: str, file: UploadFile, request: Request, response: Response, store: StoreDep
) -> dict:
    state = request.app.state
    folder = store.inputs_dir(capture_id)  # an unknown capture answers 404 before the file is read
    part, mime = receive(file.file, "extra", state.settings.photo_max_mb, folder)  # photos only
    try:
        with store.lock(capture_id):  # a job cannot start while the input changes
            check_idle(store.get(capture_id), state.jobs)
            record, extra_id = store.put_extra(capture_id, part, mime, state.pipeline.check_photos)
        # DECISION: the header names the new extra; with uploads at once, "the last in the list" may not be it
        response.headers["Location"] = f"/api/v1/captures/{capture_id}/extras/{extra_id}"
        return public(record)
    finally:
        part.unlink(missing_ok=True)  # CASE: still there only if something failed before the move into place


@router.delete("/{capture_id}/extras/{extra_id}")
def delete_extra(capture_id: str, extra_id: str, request: Request, store: StoreDep) -> dict:
    with store.lock(capture_id):  # a job cannot start while the input changes
        check_idle(store.get(capture_id), request.app.state.jobs)
        return public(store.remove_extra(capture_id, extra_id, request.app.state.pipeline.check_photos))


@router.delete("/{capture_id}", status_code=204)
def remove_capture(capture_id: str, request: Request, store: StoreDep) -> None:
    state = request.app.state
    delete_capture(store, state.jobs, state.worker, capture_id)
