"""The door check (docs/API.md 3.2): a too-big upload gets 413 before Starlette spools its body to disk."""

import re

from noseme_api.errors import ApiError, answer
from noseme_api.pipeline.base import SLOTS
from noseme_api.routes.health import MB

UPLOAD = re.compile(r"/api/v1/captures/[^/]+/inputs/(?P<slot>[^/]+)")
EXTRA = re.compile(r"/api/v1/captures/[^/]+/extras")
OVERHEAD = 64 * 1024  # the multipart boundary and headers around the file


async def guard_upload(request, call_next):
    """`PUT .../inputs/{slot}` or `POST .../extras` with a `Content-Length` over the limit plus OVERHEAD: 413.

    DECISION: no `Connection: close` in the answer. A browser still sending would get a reset instead of it.
    """
    path, method = request.url.path, request.method
    found = UPLOAD.fullmatch(path) if method == "PUT" else None
    slot = found["slot"] if found else "extra" if method == "POST" and EXTRA.fullmatch(path) else None
    if slot in (*SLOTS, "extra"):  # CASE: an unknown slot goes on; the route answers it. An extra is a photo.
        settings = request.app.state.settings
        max_mb = settings.video_max_mb if slot == "video" else settings.photo_max_mb
        try:
            length = int(request.headers.get("content-length", ""))
        except ValueError:  # CASE: no Content-Length, or junk: goes on; `receive` in the route caps the file
            length = 0
        if length > max_mb * MB + OVERHEAD:
            return answer(ApiError("file_too_large", {"max_mb": max_mb}))
    return await call_next(request)
