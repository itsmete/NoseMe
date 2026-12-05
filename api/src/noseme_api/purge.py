"""End of the event: `uv run python -m noseme_api.purge` deletes what the API made (docs/API.md 3.6)."""

import shutil

from noseme_api.settings import Settings, SettingsError

# DECISION (MC, 5 Dec): only the folders the API makes; never the data dir or any other file.
FOLDERS = ("captures", "jobs", "fake_cache")


def main() -> None:
    try:
        settings = Settings.from_env()
    except SettingsError as error:
        raise SystemExit(f"noseme_api: bad setting. {error}") from None
    found = [settings.data_dir / name for name in FOLDERS if (settings.data_dir / name).is_dir()]
    for folder in found:
        shutil.rmtree(folder)  # no ignore_errors: a folder that cannot go is an error the user must see
        print(f"deleted {folder}")
    if not found:
        print(f"nothing to delete in {settings.data_dir}")
    print("Stop the API before you purge: a running one keeps its jobs in memory.")


if __name__ == "__main__":
    main()
