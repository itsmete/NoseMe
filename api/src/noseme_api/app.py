"""The FastAPI app. `create_app` builds a fresh one; nothing global happens at import."""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from noseme_api import API_VERSION
from noseme_api.cleanup import Retention
from noseme_api.errors import add_error_handlers
from noseme_api.guard import guard_upload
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


# The web app's screen addresses (web/src/router.ts PATHS): each one answers with the app's page.
APP_PAGES = frozenset({"cek", "fotograflar", "model", "duzenle"})


class WebFiles(StaticFiles):
    """The built web app. An unknown path ends in our JSON `not_found`, never in a page of the web app."""

    async def get_response(self, path, scope):
        if path.strip("/") in APP_PAGES:  # CASE: a screen's address (a reload, a link): the app's own page
            path = "index.html"
        response = await super().get_response(path, scope)
        # CASE: a `404.html` in the folder: `html=True` would serve it as the page
        if response.status_code == 404:
            raise HTTPException(404)  # the error handler of errors.py answers
        return response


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
    app.middleware("http")(guard_upload)  # added before CORS and the access log, so both wrap it
    if settings.cors_origins:  # CASE: empty (the default) adds no CORS header at all
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(settings.cors_origins),
            allow_methods=["GET", "POST", "PUT", "DELETE"],
            allow_headers=["*"],
            allow_credentials=False,
            # the export zip name, the 429 wait, the new extra photo
            expose_headers=["Content-Disposition", "Retry-After", "Location"],
        )
    app.middleware("http")(log_request)

    # One include_router line per route file.
    app.include_router(health.router)
    app.include_router(captures.router)
    app.include_router(jobs.router)
    app.include_router(results.router)
    app.include_router(demo.router)
    # DECISION: the web app goes last, so every route above keeps its path. A path nobody answers falls to the
    # mount, whose 404 the error handler turns into our JSON `not_found`. No index fallback needed.
    if settings.web_dist.is_dir():  # CASE: no folder (not built yet): no mount, `/` is the JSON 404
        app.mount("/", WebFiles(directory=settings.web_dist, html=True), name="web")
    return app
