"""report.json: times per stage, QC warnings, inputs used, fit numbers and versions (report.schema.json)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from noseme_ml import __version__
from noseme_ml.export.vertices import LANDMARK_RULES
from noseme_ml.pipeline.fit import FIT_VERSION, SHAPE_FROM_FIT
from noseme_ml.pipeline.messages import STAGES


def fit_metrics(job: Any) -> dict[str, Any]:
    """The numbers a fit measured, by the names of #7's ``FitResult``. A stub fit measured none."""
    fit, metrics = job.fit, {}
    if fit.rmse_px is not None:
        # A view posed without landmarks (a photo from below) has no landmark error.
        errors = zip(job.views, fit.rmse_px, strict=True)
        metrics["landmark_rmse_px"] = {v: round(float(e), 2) for v, e in errors if np.isfinite(e)}
    if fit.iris is not None:
        metrics["iris"] = {"factor": fit.iris.factor, "n_eyes": fit.iris.n_eyes, "spread": fit.iris.spread}
    if fit.pitch_deg is not None:
        metrics["pitch_deg"] = fit.pitch_deg
    return metrics


def input_items(job: Any) -> list[dict[str, Any]]:
    """``inputs.items``: every photo looked at, its angle, and why it was left out if it was.

    A used photo's angles are read from its fitted camera. One that was not used keeps QC's quick estimate,
    with the pitch turned to the documented sign (positive from above).
    """
    from noseme_ml.landmarks.pose import camera_angles

    cameras = dict(zip(job.views, getattr(job.fit, "cameras", ()), strict=False))
    items = []
    for record in job.inputs:
        item = {key: record[key] for key in ("source", "extra_index", "frame", "time_s") if key in record}
        used = record["view"] in job.views
        angles = record["qc"] and (record["qc"][0], -record["qc"][1], record["qc"][2])
        if used and record["view"] in cameras:
            angles = camera_angles(cameras[record["view"]].rotation)
        if angles:
            yaw, pitch, roll = (round(float(angle), 1) + 0.0 for angle in angles)
            item |= {"yaw_deg": yaw, "pitch_deg": pitch, "roll_deg": roll}
        item["used"] = used
        if not used:  # a face that QC accepted and no pose explains has no known angle
            item["reason"] = record.get("reason") or ("angle_unknown" if record["qc"] else "no_face")
        items.append(item)
    return items


def build_report(job: Any) -> dict[str, Any]:
    from noseme_ml.qc.messages import make_warning

    warnings = [w.model_dump() for w in job.analysis.report.warnings]
    if job.capture.video and not any(view.startswith("video_") for view in job.views):  # no frame was usable
        warnings.append(make_warning("video_unusable", "video").model_dump())
    report: dict[str, Any] = {
        "version": "1.0",
        "ok": True,
        "total_ms": round(sum(job.ms.values()), 1),
        "stages": [{"id": stage, "ms": round(job.ms[stage], 1)} for stage in STAGES],
        "warnings": warnings,
        "inputs": {
            # A view is a slot's name, ``extra_<i>`` or ``video_<i>``: the report names the kind once.
            "views_used": list(dict.fromkeys(view.split("_")[0] for view in job.views)),
            "video_frames_used": sum(view.startswith("video_") for view in job.views),
            "items": input_items(job),
        },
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
