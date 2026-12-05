"""The FastAPI app. `create_app` builds a fresh one; nothing global happens at import."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI

from noseme_api import API_VERSION
from noseme_api.cleanup import Retention
from noseme_api.errors import add_error_handlers
from noseme_api.jobs import JobStore
from noseme_api.pipeline import get_pipeline
from noseme_api.routes import captures, demo, health, jobs, results
from noseme_api.settings import Settings
from noseme_api.store import Store
from noseme_api.worker import Worker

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    """The worker thread and the retention thread start and stop with the app."""
    app.state.worker.start()
    app.state.retention.start()
    yield
    app.state.retention.stop()
    app.state.worker.stop()


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="NoseMe API", version=API_VERSION, lifespan=lifespan)
    app.state.settings = settings  # routes read it as request.app.state.settings
    app.state.pipeline = get_pipeline(settings)
    app.state.store = Store(settings.data_dir / "captures")  # made here: the retention thread needs it too
    app.state.jobs = JobStore(settings.data_dir / "jobs")
    app.state.jobs.load()  # jobs the last run left `queued` or `running` become `failed`
    app.state.worker = Worker(settings, app.state.pipeline, app.state.jobs)  # `ready` is its warmup
    app.state.retention = Retention(settings, app.state.store, app.state.jobs, app.state.worker)
    add_error_handlers(app)
    app.middleware("http")(log_request)

    # One include_router line per route file.
    app.include_router(health.router)
    app.include_router(captures.router)
    app.include_router(jobs.router)
    app.include_router(results.router)
    app.include_router(demo.router)
    return app
