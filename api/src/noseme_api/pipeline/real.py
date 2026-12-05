"""The real pipeline: a thin adapter over noseme_ml. noseme_ml is imported inside the methods only,
so building this class, the API start and the fake mode never load it or torch."""

import importlib
import logging
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from noseme_api.pipeline.base import Inputs, PhotoRejectedError, ReconstructionFailedError

LOG = logging.getLogger("noseme_api.pipeline")
DEMO_FILES = ("head.glb", "hero.png")  # docs/API.md section 3.7


def _ml():
    return importlib.import_module("noseme_ml")


class RealPipeline:
    name = "real"

    def warmup(self) -> None:
        _ml().warmup()

    def check_photos(self, inputs: Inputs) -> dict:
        ml = _ml()
        return ml.check_photos(ml.CaptureSet(**inputs)).model_dump()

    def reconstruct(self, inputs: Inputs, out_dir: Path, on_progress: Callable[[str, float], None]) -> None:
        ml = _ml()
        out_dir.mkdir(parents=True, exist_ok=True)
        try:  # CASE: whatever on_progress raises is not caught here, so a cancel passes through unchanged
            ml.reconstruct(ml.CaptureSet(**inputs), out_dir, on_progress=on_progress)
        except ml.PhotoRejected as error:
            raise PhotoRejectedError(error.qc_report.model_dump()) from error
        except ml.ReconstructionError as error:
            raise ReconstructionFailedError(error.stage, error.message) from error

    def fill_demo(self, demo_dir: Path) -> None:
        if all((demo_dir / name).is_file() for name in DEMO_FILES):
            return
        write = getattr(_ml(), "write_demo_head", None)  # DECISION: looked up, an older noseme_ml is no error
        if write is None:  # CASE: the writer of #158 part 1 has not landed: no head, the route answers 404
            LOG.info("demo head: noseme_ml has no write_demo_head, nothing written")
            return
        demo_dir.mkdir(parents=True, exist_ok=True)
        # DECISION: a temp folder inside the demo folder, so os.replace is atomic: no half file is served
        with tempfile.TemporaryDirectory(dir=demo_dir, prefix=".tmp-") as tmp:  # gone on a raise too
            write(Path(tmp))
            moved = [name for name in DEMO_FILES if (Path(tmp) / name).is_file()]  # only these two names
            for name in moved:
                os.replace(Path(tmp) / name, demo_dir / name)
        if moved:
            LOG.info("demo head written: %s", ", ".join(moved))
        else:  # CASE: the writer returned but wrote neither file
            LOG.warning("write_demo_head wrote no file")
