"""The real pipeline. A placeholder until issue 58; building it imports no noseme_ml."""

from noseme_api.pipeline.base import Inputs

SOON = "Real pipeline comes with issue 58. Set NOSEME_PIPELINE=fake."


class RealPipeline:
    name = "real"

    def warmup(self) -> None:
        raise NotImplementedError(SOON)

    def check_photos(self, inputs: Inputs) -> dict:
        raise NotImplementedError(SOON)

    def reconstruct(self, inputs, out_dir, on_progress) -> None:
        raise NotImplementedError(SOON)
