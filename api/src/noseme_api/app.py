"""The FastAPI app. `create_app` builds a fresh one; nothing global happens at import."""

import logging
import time

from fastapi import FastAPI

from noseme_api import API_VERSION
from noseme_api.errors import add_error_handlers
from noseme_api.pipeline import get_pipeline
from noseme_api.routes import captures, health
from noseme_api.settings import Settings

LOG = logging.getLogger("noseme_api.access")


async def log_request(request, call_next):
    """One line per request: method, path, status, ms. Never a query, a body, a file or a file name."""
    start, status = time.perf_counter(), 500  # 500 stays if the app raises
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        ms = (time.perf_counter() - start) * 1000
        LOG.info("%s %s %d %d ms", request.method, request.url.path, status, ms)


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="NoseMe API", version=API_VERSION)
    app.state.settings = settings  # routes read it as request.app.state.settings
    app.state.ready = True  # DECISION: true at start for now; the job queue slice ties it to warmup()
    app.state.pipeline = get_pipeline(settings)
    add_error_handlers(app)
    app.middleware("http")(log_request)

    # One include_router line per route file.
    app.include_router(health.router)
    app.include_router(captures.router)
    return app
