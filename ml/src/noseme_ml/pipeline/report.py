"""report.json: times per stage, QC warnings, inputs used, fit numbers and versions (report.schema.json)."""

from __future__ import annotations

import json
from typing import Any

from noseme_ml import __version__
from noseme_ml.export.vertices import LANDMARK_RULES
from noseme_ml.pipeline.fit import FIT_VERSION, SHAPE_FROM_FIT
from noseme_ml.pipeline.messages import STAGES


def fit_metrics(job: Any) -> dict[str, Any]:
    """The numbers a fit measured, by the names of #7's ``FitResult``. A stub fit measured none."""
    fit, metrics = job.fit, {}
    if fit.rmse_px is not None:
        metrics["landmark_rmse_px"] = {
            v: round(float(e), 2) for v, e in zip(job.views, fit.rmse_px, strict=True)
        }
    if fit.iris is not None:
        metrics["iris"] = {"factor": fit.iris.factor, "n_eyes": fit.iris.n_eyes, "spread": fit.iris.spread}
    if fit.pitch_deg is not None:
        metrics["pitch_deg"] = fit.pitch_deg
    return metrics


def build_report(job: Any) -> dict[str, Any]:
    from noseme_ml.qc.messages import make_warning

    warnings = [w.model_dump() for w in job.analysis.report.warnings]
    if job.capture.video:  # the video is not used yet
        warnings.append(make_warning("video_unusable", "video").model_dump())
    report: dict[str, Any] = {
        "version": "1.0",
        "ok": True,
        "total_ms": round(sum(job.ms.values()), 1),
        "stages": [{"id": stage, "ms": round(job.ms[stage], 1)} for stage in STAGES],
        "warnings": warnings,
        "inputs": {"views_used": job.views, "video_frames_used": 0},
        "versions": {
            "noseme_ml": __version__,
            "head_model": "FLAME 2023 Open",
            "fit": FIT_VERSION,
            "shape": getattr(job, "shape_source", SHAPE_FROM_FIT),
            "landmark_rules": LANDMARK_RULES,
        },
    }
    if metrics := fit_metrics(job):
        report["metrics"] = metrics
    return report


def write_report(job: Any) -> None:
    text = json.dumps(build_report(job), ensure_ascii=False, indent=1) + "\n"
    (job.out_dir / "report.json").write_text(text, "utf-8")
