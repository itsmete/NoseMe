"""Photo QC: landmarks, head pose, quality measurements and warnings (``check_photos``)."""

from noseme_ml.qc.check import CaptureAnalysis, analyze_capture, check_photos
from noseme_ml.qc.settings import SETTINGS, QCSettings

__all__ = ["SETTINGS", "CaptureAnalysis", "QCSettings", "analyze_capture", "check_photos"]
