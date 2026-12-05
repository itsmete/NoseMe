"""Every QC threshold in one place. Change a number here and nowhere else.

Status of the numbers: set from the MediaPipe behavior seen on FLAME test renders and from common
practice, not yet tuned on volunteer photos (``data/dev`` was empty when this was written). Run
``analyze_capture`` on real captures, look at the numbers in the report, then change the values here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from noseme_ml.types import REQUIRED_VIEWS, View, WarningCode


@dataclass(frozen=True)
class QCSettings:
    # Speed: MediaPipe sees at most this many pixels on the long side.
    max_side: int = 1024

    # Pose. Expected azimuth per slot, in degrees (sign rules in landmarks/pose.py).
    expected_yaw: tuple[tuple[View, float], ...] = (
        ("front", 0.0),
        ("right45", -45.0),
        ("left45", 45.0),
        ("right90", -90.0),
        ("left90", 90.0),
    )
    # A photo is "clearly wrong" when its yaw is farther than this from the expected value. MediaPipe
    # measures turned heads smaller than they are (about 39 for a 45 degree render, 60 for 70), so the
    # profile slots get more room.
    yaw_tolerance: tuple[tuple[View, float], ...] = (
        ("front", 25.0),
        ("right45", 25.0),
        ("left45", 25.0),
        ("right90", 40.0),
        ("left90", 40.0),
    )
    # Swapped sides: the two slots of a pair show the opposite sides, each at least this far from 0.
    swap_min_yaw: float = 15.0

    # Slots that must hold a photo. Errors in the other slots are reported as warnings: an optional
    # photo must never block the capture.
    required: tuple[View, ...] = REQUIRED_VIEWS
    optional_severity: Literal["error", "warning"] = "warning"
    optional_downgraded: tuple[WarningCode, ...] = ("no_face", "wrong_pose", "unsupported_file")
    # MediaPipe loses faces turned about 80 degrees or more: on a profile "no face" is expected (no warning).
    profile_views: tuple[View, ...] = ("right90", "left90")

    # Size. Face height over image height, and in pixels of the original photo.
    min_face_fraction: float = 0.25
    min_face_px: int = 400

    # Sharpness: variance of the Laplacian of the face crop, resized to this height first so the
    # number does not depend on the camera resolution. On smooth FLAME renders with grain a sharp
    # photo scores 15 to 30, a Gaussian blur of sigma 1, 2, 4 px (on the crop) gives 12, 5, 2. Real skin,
    # lashes and hair score higher, so 10 only catches clearly soft photos. Tune on real captures.
    crop_height: int = 256
    min_blur_score: float = 10.0

    # Exposure on the face (luma 0..1). Dark skin is dark in a good photo, so "too dark" looks at
    # the bright end (90th percentile) of the face, not at the mean.
    min_p90_brightness: float = 0.30
    max_mean_brightness: float = 0.85
    max_clipped_fraction: float = 0.10  # share of face pixels at 250 or more of 255

    # Side light: relative luma difference of the two cheeks, judged only when the head faces the camera.
    max_light_imbalance: float = 0.30
    light_max_yaw: float = 20.0

    # Expression: neutral_score = 1 - strongest of smile, jaw open, mouth pucker (blendshapes, 0..1).
    # Not judged on turned heads, where the blendshapes are noisy.
    min_neutral_score: float = 0.70
    expression_max_yaw: float = 60.0

    # Extra photos and video frames (DECISIONS row 25). They can only be left out, never block a capture.
    # Two inputs whose heads are turned less than this apart show the same view: the later one is a duplicate.
    duplicate_deg: float = 4.0
    max_blink: float = 0.5  # mean of the two eyeBlink blendshapes; above it the eyes are closed
    max_outside: float = 0.05  # share of the face landmarks that may lie outside the picture
    # Video: frames looked at per second, and how far apart two frames' heads must be turned to be two views.
    video_fps: float = 10.0
    video_step_deg: float = 6.0
    # At most this many frames are kept as candidates, so a long video cannot fill the memory with pictures.
    video_max_views: int = 48
    # One job uses at most this many extras and video frames together (DECISIONS row 29): each view costs
    # the texture bake about 0.2 s and 210 MB of GPU memory, and at about 30 views it ran out of memory.
    max_extra_views: int = 12
    close_view_deg: float = 10.0  # two views closer than this show the same thing: the sharper is used
    below_pitch_deg: float = 25.0  # a camera this far below the Frankfurt plane shows the nostrils


SETTINGS = QCSettings()
