"""The demo head (docs/API.md section 3.7, decision 20): two files from NOSEME_DEMO_DIR, nothing else."""

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse

from noseme_api.errors import ApiError

router = APIRouter(prefix="/api/v1")
TYPES = {"head.glb": "model/gltf-binary", "hero.png": "image/png"}  # section 3.7: the only names
CACHE = {"Cache-Control": "max-age=3600"}  # no personal data in these files, so a cache may keep them


@router.get("/demo/{name}")
def read_demo(name: str, request: Request) -> FileResponse:
    # DECISION: the name is looked up in TYPES first, so a request value never becomes a path
    path = request.app.state.settings.demo_dir / name
    if name not in TYPES or not path.is_file():  # CASE: the pipeline has not written it (yet, or at all)
        raise ApiError("not_found")
    return FileResponse(path, media_type=TYPES[name], headers=CACHE)  # streamed in chunks
