"""The nose stage of the pipeline: the fitted head in, the head with the person's own nose and lids out.

``refine_head`` is a generator: it yields its progress (0 to 1) between the photos and returns the vertices.
"""

from __future__ import annotations

import numpy as np

from noseme_ml.nose.contour import face_profile
from noseme_ml.nose.eyelids import eyelid_offsets
from noseme_ml.nose.profile import midline, profile_camera
from noseme_ml.nose.refine import region_offsets

PROFILE_DEG = 75.0  # a fitted view turned at least this far is a profile: its outline is the midline
MAX_LEFT_MM = 1.5  # a profile line that stays farther than this from the midline is not this head's profile
BROW_MM, CHIN_MM = 6.0, 2.0  # the midline is matched from this far above the glabella to below the pogonion


def _numpy(array) -> np.ndarray:
    return np.asarray(array.cpu() if hasattr(array, "cpu") else array)


def refine_head(fit, views: list, observations: list, images: dict, models):
    """``fit.vertices_mm`` with the nose and the eyelids moved to where the photos show them.

    ``views`` and ``observations`` belong to ``fit.cameras``, one each; ``images`` holds every photo by
    view, also those without a face (a head turned 90 degrees). ``models`` is ``pipeline.models.Models``.
    """
    from noseme_ml.export.vertices import LANDMARKS
    from noseme_ml.fit import Fitter

    vertices = fit.vertices_mm
    faces, template = _numpy(models.flame.faces), _numpy(models.flame.template)
    masks = {name: _numpy(mask) for name, mask in models.masks.items()}
    fitter = Fitter.load()
    numbers = np.asarray(fitter.landmark_ids)
    corners, weights = _numpy(fitter.model.layer.corners), _numpy(fitter.model.layer.bary).astype(np.float64)
    line_of = midline(template)
    front = int(np.argmin([abs(camera.azimuth_deg) for camera in fit.cameras]))

    # Profile photos: those without a fitted camera (no face found), and fitted views turned far enough.
    fitted = zip(views, fit.cameras, strict=True)
    oblique = {view for view, camera in fitted if abs(camera.azimuth_deg) < PROFILE_DEG}
    candidates = [view for view in images if view not in oblique] if models.segmenter is not None else []
    height = vertices[:, 1]
    top, bottom = height[LANDMARKS["glabella"][0]] + BROW_MM, height[LANDMARKS["pogonion"][0]] - CHIN_MM
    rows = line_of[(vertices[line_of, 2] > 0.4 * vertices[:, 2].max()) & (height[line_of] < top)]
    rows = rows[height[rows] > bottom]
    profiles = []
    for i, view in enumerate(candidates):
        line = face_profile(images[view], models.segmenter)
        yield (i + 0.5) / (len(candidates) + 2)
        if line is not None:
            camera, left = profile_camera(vertices, rows, line, fit.cameras[front])
            if left < MAX_LEFT_MM:
                profiles.append((camera, line))
        yield (i + 1) / (len(candidates) + 2)

    pixels = [seen.landmarks_px[numbers, :2].astype(np.float64) for seen in observations]
    seen = (corners, weights, list(zip(fit.cameras, pixels, strict=True)))
    offsets = region_offsets(vertices, faces, masks["nose"], line_of, profiles, seen)
    yield (len(candidates) + 1) / (len(candidates) + 2)
    balls = [np.flatnonzero(masks[name]) for name in ("left_eyeball", "right_eyeball")]
    offsets += eyelid_offsets(
        vertices,
        faces,
        masks["eye_region"],
        balls,
        (corners, weights, numbers),
        fit.cameras[front],
        observations[front].landmarks_px,
    )
    return vertices + offsets
