"""Job endpoints (docs/API.md section 3.3): start a reconstruction for a ready capture, read its progress."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from noseme_api.errors import ApiError
from noseme_api.jobs import public
from noseme_api.store import Store, check_idle, get_store

router = APIRouter(prefix="/api/v1")
StoreDep = Annotated[Store, Depends(get_store)]


@router.post("/captures/{capture_id}/jobs", status_code=202)
def start_job(capture_id: str, request: Request, store: StoreDep) -> dict:
    state = request.app.state
    with store.lock:  # DECISION: one lock for check, create, submit, set_job_id: one job, inputs frozen
        record = store.get(capture_id)
        if not record["ready"]:
            raise ApiError("not_ready")
        check_idle(record, state.jobs)
        job = state.jobs.create(capture_id)
        try:
            state.worker.submit(job.id, store.input_paths(record))
        except ApiError:  # CASE: queue_full, with Retry-After: no job is left behind
            state.jobs.delete(job.id)
            raise
        store.set_job_id(capture_id, job.id)
    return answer(state, job.id)


@router.get("/jobs/{job_id}")
def read_job(job_id: str, request: Request) -> dict:
    if request.app.state.worker.is_cancelled(job_id):  # CASE: deleted, but still stopping: it is gone already
        raise ApiError("not_found")
    return answer(request.app.state, job_id)


def answer(state, job_id: str) -> dict:
    position = state.worker.queue_position(job_id)  # first: a job that starts meanwhile reads as running
    return public(state.jobs.get(job_id), position, state.worker.ready)
