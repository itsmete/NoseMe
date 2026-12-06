"""The nose stage of the pipeline: the fitted head in, the head with the person's own nose and eyelids out.

``refine_head`` is a generator: it yields its progress (0 to 1) and returns the vertices. Three kinds of
offsets are added to the fit, each from what measures it best:

- the nose from side to side (its width at the wings and nostrils, and a lean to one side) from the front
  photo's MediaPipe points, with their fixed error taken out (``nose.lateral``);
- the nose's profile (dorsum, tip, columella) from the outline of each 90 degree photo, when there is one;
- the eyelids from the front photo's lid points (``nose.eyelids``).

The nose can also go onto its outline in the turned slot photos (``nose.oblique``), switched by
``OBLIQUE``: off, as on NoW and against real 90 degree profiles it moved the nose away from them, and with
a 90 degree photo it is left out (the profile leads). The crease under each wing goes onto the photos'
(``nose.alar``), and the nostrils' tubes become shallow dishes, so the app shows them dark
(``nose.nostrils``).
"""

from __future__ import annotations

import numpy as np

from noseme_ml.nose.alar import alar_base_offsets
from noseme_ml.nose.eyeballs import eyeball_offsets
from noseme_ml.nose.eyelids import eyelid_offsets
from noseme_ml.nose.lateral import lateral_targets
from noseme_ml.nose.nostrils import nostril_insides, nostril_offsets
from noseme_ml.nose.oblique import oblique_lines, oblique_offsets, oblique_shape_offsets
from noseme_ml.nose.profile import midline, profile_camera
from noseme_ml.nose.refine import OffsetConfig, region_offsets

# Side to side: every listed point counts (the wings' own surface faces sideways), the same trust everywhere.
LATERAL = OffsetConfig(lateral_mm=None, facing=-1.0)
# Profile lines alone: measured on real profiles and #223's heads. The profile's own line can bend (a hump)
# while the ridge moves as one piece across, and the region reaches the radix above the nose's mask.
PROFILE = OffsetConfig(smooth=30.0, along=0.1, grow_rings=6, fade_rings=3)
# A view fitted at least this far round is a profile candidate (a photo without a face always is): its
# outline is near the midline (20-25 degrees off moves it by about half a millimetre), and profile_camera's
# MAX_LEFT_MM drops a line that is not. A real 90 degree photo can be fitted at 72-75 degrees.
PROFILE_DEG = 65.0
MAX_LEFT_MM = 1.5  # a profile line that stays farther than this from the midline is not this head's profile
BROW_MM, CHIN_MM = 6.0, 2.0  # the midline is matched from this far above the glabella to below the pogonion
# The nose onto its outline in the turned photos (nose.oblique). Off: it matches those outlines, but on NoW's
# nose (1.131 -> 1.141 mm) and against the dev heads' 90 degree profiles it made the nose worse.
OBLIQUE = False
# Only the outline's shape (its bulge over its own nasion-tip chord), not its place. Off: NoW's nose 1.131 ->
# 1.142 mm, and against the dev heads' 90 degree profiles 0.47/0.97/0.35 -> 0.49/0.94/0.56 mm.
OBLIQUE_SHAPE = False


def _numpy(array) -> np.ndarray:
    return np.asarray(array.cpu() if hasattr(array, "cpu") else array)


def profile_lines(vertices: np.ndarray, line_of: np.ndarray, fit, views: list, images: dict, segmenter):
    """(camera, outline) of every photo that shows the head from the side. A generator, like the stage."""
    from noseme_ml.export.vertices import LANDMARKS
    from noseme_ml.nose.contour import face_profile

    fitted = zip(views, fit.cameras, strict=True)
    oblique = {view for view, camera in fitted if abs(camera.azimuth_deg) < PROFILE_DEG}
    candidates = [view for view in images if view not in oblique] if segmenter is not None else []
    if not candidates:
        return []
    height = vertices[:, 1]
    top, bottom = height[LANDMARKS["glabella"][0]] + BROW_MM, height[LANDMARKS["pogonion"][0]] - CHIN_MM
    rows = line_of[(vertices[line_of, 2] > 0.4 * vertices[:, 2].max()) & (height[line_of] < top)]
    rows = rows[height[rows] > bottom]
    found = []
    for i, view in enumerate(candidates):
        line = face_profile(images[view], segmenter)
        yield (i + 0.5) / len(candidates)
        if line is not None:
            camera, left = profile_camera(vertices, rows, line, fit.cameras[views.index("front")])
            if left < MAX_LEFT_MM:
                found.append((camera, line))
    return found


def refine_head(fit, observations: list, models, views: list, images: dict | None = None):
    """``fit.vertices_mm`` with the nose and the eyelids moved to where the photos show them.

    ``observations`` and ``views`` (their names) belong to ``fit.cameras``, one each; ``images`` holds every
    photo by view, also those without a face (a head turned 90 degrees). ``models`` is
    ``pipeline.models.Models``. The front photo is the one in the ``front`` slot, not the camera with the
    smallest azimuth: an extra photo from below can stand nearer to 0, and it shows the lids and the nose's
    width foreshortened. Without a front photo the head stays as the fit made it.
    """
    from noseme_ml.fit import Fitter

    vertices = fit.vertices_mm
    if "front" not in views:
        return vertices
    front = views.index("front")
    camera, seen = fit.cameras[front], observations[front].landmarks_px
    faces, masks = _numpy(models.flame.faces), {name: _numpy(mask) for name, mask in models.masks.items()}
    fitter = Fitter.load()
    layer = fitter.model.layer  # where each MediaPipe landmark sits on the mesh
    corners, bary = _numpy(layer.corners), _numpy(layer.bary).astype(np.float64)
    numbers = np.asarray(fitter.landmark_ids)
    line_of = midline(_numpy(models.flame.template))
    yield 0.1
    balls = [np.flatnonzero(masks[name]) for name in ("left_eyeball", "right_eyeball")]
    template = _numpy(models.flame.template).astype(np.float64)
    embedding = (corners, bary, numbers)
    # First the eyeballs: the lids then rest on them where they are.
    eyes = eyeball_offsets(vertices, faces, masks["eye_region"], balls, camera, seen)
    lids = eyelid_offsets(
        vertices + eyes, faces, masks["eye_region"], balls, embedding, camera, seen, template=template
    )
    yield 0.3
    pixels, each = lateral_targets(seen, numbers)
    across = (corners, bary, [(camera, pixels, each)])
    sideways = region_offsets(vertices, faces, masks["nose"], line_of, [], across, LATERAL)
    yield 0.5
    lines = profile_lines(vertices, line_of, fit, views, images or {}, models.segmenter)
    while True:
        try:
            yield 0.5 + 0.4 * next(lines)
        except StopIteration as done:
            profiles = done.value
            break
    outline = region_offsets(vertices, faces, masks["nose"], line_of, profiles, config=PROFILE)
    head = vertices + eyes + sideways + outline
    if (OBLIQUE or OBLIQUE_SHAPE) and not profiles:  # a 90 degree profile leads
        turned = oblique_lines(head, fit.cameras, views, images or {}, models.segmenter)
        if OBLIQUE:
            head = head + oblique_offsets(head, faces, masks["nose"], turned)
        else:
            head = head + oblique_shape_offsets(head, faces, masks["nose"], turned)
    photos = [
        (camera, images[view])
        for view, camera in zip(views, fit.cameras, strict=True)
        if view in (images or {})
    ]
    head = head + alar_base_offsets(head, faces, photos)
    inside = nostril_insides(template, faces, masks["nose"])
    return head + nostril_offsets(head, faces, inside) + lids
