"""GET /healthz and GET /api/v1/limits (docs/API.md section 3.1)."""

from fastapi import APIRouter, Request

from noseme_api import API_VERSION

router = APIRouter()
MB = 1024 * 1024  # 1 MB is 1,048,576 bytes


@router.get("/healthz")
def healthz(request: Request) -> dict:
    state = request.app.state
    queue = {"running": 0, "waiting": 0}  # until the job queue slice
    return {"status": "ok", "api_version": API_VERSION, "pipeline": state.settings.pipeline,
            "ready": state.ready, "queue": queue}  # fmt: skip


@router.get("/api/v1/limits")
def limits(request: Request) -> dict:
    s = request.app.state.settings
    return {
        "photo": {"max_bytes": s.photo_max_mb * MB, "types": ["image/jpeg", "image/png", "image/heic"]},
        "video": {"max_bytes": s.video_max_mb * MB, "max_seconds": s.video_max_s,
                  "types": ["video/mp4", "video/quicktime"]},
        "job_timeout_s": s.job_timeout_s,
        "poll_ms": s.poll_ms,
    }  # fmt: skip
