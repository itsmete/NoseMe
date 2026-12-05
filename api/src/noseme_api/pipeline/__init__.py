"""The pipeline layer. Importing this package loads neither noseme_ml nor torch."""

from noseme_api.pipeline.base import Pipeline
from noseme_api.settings import Settings


def get_pipeline(settings: Settings) -> Pipeline:
    """The fake or the real pipeline, from NOSEME_PIPELINE. Building one is cheap and loads no models."""
    # DECISION: imports are lazy, so "real" never imports the fake and the start imports no noseme_ml.
    if settings.pipeline == "fake":
        from noseme_api.pipeline.fake import FakePipeline

        return FakePipeline(settings.data_dir / "fake_cache", settings.fake_seconds)
    from noseme_api.pipeline.real import RealPipeline

    return RealPipeline()
