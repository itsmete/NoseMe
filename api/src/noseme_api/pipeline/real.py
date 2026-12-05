"""The real pipeline: a thin adapter over noseme_ml. noseme_ml is imported inside the methods only,
so building this class, the API start and the fake mode never load it or torch."""

import importlib
from collections.abc import Callable
from pathlib import Path

from noseme_api.pipeline.base import Inputs, PhotoRejectedError, ReconstructionFailedError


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
