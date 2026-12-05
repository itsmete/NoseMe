"""The door check (docs/API.md 3.2): a too-big upload gets 413 before Starlette spools its body to disk."""

import re

from noseme_api.errors import ApiError, answer
from noseme_api.pipeline.base import SLOTS
from noseme_api.routes.health import MB

UPLOAD = re.compile(r"/api/v1/captures/[^/]+/inputs/(?P<slot>[^/]+)")
OVERHEAD = 64 * 1024  # the multipart boundary and headers around the file


async def guard_upload(request, call_next):
    """`PUT .../inputs/{slot}` with a `Content-Length` over the slot's limit plus OVERHEAD: 413.

    DECISION: no `Connection: close` in the answer. A browser still sending would get a reset instead of it.
    """
    found = UPLOAD.fullmatch(request.url.path) if request.method == "PUT" else None
    if found and found["slot"] in SLOTS:  # CASE: an unknown slot goes on; the route answers it
        settings = request.app.state.settings
        max_mb = settings.video_max_mb if found["slot"] == "video" else settings.photo_max_mb
        try:
            length = int(request.headers.get("content-length", ""))
        except ValueError:  # CASE: no Content-Length, or junk: goes on; `receive` in the route caps the file
            length = 0
        if length > max_mb * MB + OVERHEAD:
            return answer(ApiError("file_too_large", {"max_mb": max_mb}))
    return await call_next(request)
