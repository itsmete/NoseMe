"""Start the API: `uv run python -m noseme_api`. Reads PORT and NOSEME_* from the environment."""

import logging
import sys

import uvicorn

from noseme_api.app import create_app
from noseme_api.settings import Settings, SettingsError


def main() -> None:
    try:
        settings = Settings.from_env()
    except SettingsError as error:
        raise SystemExit(f"noseme_api: bad setting. {error}") from None
    logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(asctime)s %(message)s")
    # DECISION: our own access log replaces uvicorn's, so the log line format is ours.
    uvicorn.run(create_app(settings), host="0.0.0.0", port=settings.port, access_log=False)


if __name__ == "__main__":
    main()
