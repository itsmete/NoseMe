"""The nose stage of the pipeline: the fitted head in, the head with the person's own eye opening out.

``refine_head`` is a generator: it yields its progress (0 to 1) and returns the vertices. For now it fits
the eyelids only. The nose's own offsets (profile photos, wing width) wait for a measure of MediaPipe's
fixed error at the nose: on rendered heads with a known shape, following its wing landmarks made the nose
worse, while its lid points sit within 0.25 mm of the true lid margin.
"""

from __future__ import annotations

import numpy as np

from noseme_ml.nose.eyelids import eyelid_offsets


def _numpy(array) -> np.ndarray:
    return np.asarray(array.cpu() if hasattr(array, "cpu") else array)


def refine_head(fit, observations: list, models):
    """``fit.vertices_mm`` with the eyelids moved to where the front photo shows them.

    ``observations`` belong to ``fit.cameras``, one each. ``models`` is ``pipeline.models.Models``.
    """
    from noseme_ml.fit import Fitter

    vertices = fit.vertices_mm
    masks = {name: _numpy(mask) for name, mask in models.masks.items()}
    fitter = Fitter.load()
    layer = fitter.model.layer  # where each MediaPipe landmark sits on the mesh
    embedding = (
        _numpy(layer.corners),
        _numpy(layer.bary).astype(np.float64),
        np.asarray(fitter.landmark_ids),
    )
    front = int(np.argmin([abs(camera.azimuth_deg) for camera in fit.cameras]))
    yield 0.2
    balls = [np.flatnonzero(masks[name]) for name in ("left_eyeball", "right_eyeball")]
    return vertices + eyelid_offsets(
        vertices,
        _numpy(models.flame.faces),
        masks["eye_region"],
        balls,
        embedding,
        fit.cameras[front],
        observations[front].landmarks_px,
    )
