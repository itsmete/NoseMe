"""Starting pose of every view: ``cv2.solvePnP`` of the mean head's landmarks, tried from several azimuths.

PnP alone cannot start from nothing at 90 degrees, and which landmarks are visible depend on the pose. So each
candidate azimuth gets a look-at pose, a PnP refinement on the landmarks that pose can see, and a score. The
best score wins. With an expected angle (the capture slot, or the measured head yaw) the search is a few
degrees wide first. If that finds nothing good, for example when the left and right photos are swapped, the
whole half circle is searched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from noseme_ml.fit.camera import look_at, project
from noseme_ml.fit.weights import visibility

PROBE_DISTANCE = 600.0  # mm, only used to measure how large the mean head looks
MAX_SCORE = 0.25  # a median miss of a quarter of the face size means no pose fits: not a face
HINT_MAX_SCORE = 0.08  # a hinted search that scores worse than this is a wrong hint: search everywhere


@dataclass(frozen=True)
class PoseGuess:
    rotation: np.ndarray  # (3, 3) head to camera
    translation: np.ndarray  # (3,) mm
    azimuth_deg: float
    score: float  # median landmark error as a fraction of the face size, lower is better


def candidate_azimuths(hint_deg: float | None) -> list[float]:
    if hint_deg is None:
        return list(np.arange(-105.0, 106.0, 15.0))
    return [hint_deg + d for d in (-20.0, -10.0, 0.0, 10.0, 20.0)]


def _project_np(points, rot, trans, focal, cx, cy) -> np.ndarray:
    cam = points @ rot.T + trans
    return project(torch.as_tensor(cam), focal, torch.tensor([cx, cy], dtype=torch.float64)).numpy()


def _spread(points: np.ndarray) -> float:
    return float(np.sqrt(((points - points.mean(0)) ** 2).sum(1).mean()))


def initial_pose(
    mean_points: np.ndarray,
    mean_normals: np.ndarray,
    observed: np.ndarray,
    static_weights: np.ndarray,
    focal: float,
    cx: float,
    cy: float,
    azimuth_hint: float | None = None,
    fallback_hint: float | None = None,
) -> PoseGuess | None:
    """Best pose of the mean head for the (N, 2) pixel landmarks, or None when no azimuth fits.

    ``azimuth_hint`` is tried first (the measured head yaw), then ``fallback_hint`` (the capture slot's
    angle), then the whole half circle: each only if the one before did not score well.
    """
    camera = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1.0]])
    face_size = np.median(np.linalg.norm(observed - np.median(observed, axis=0), axis=1)) + 1e-9

    def search(azimuths: list[float]) -> PoseGuess | None:
        guesses = (
            _try_azimuth(a, mean_points, mean_normals, observed, static_weights, camera, face_size)
            for a in azimuths
        )
        return min((g for g in guesses if g is not None), key=lambda g: g.score, default=None)

    best: PoseGuess | None = None
    for hint in [h for h in (azimuth_hint, fallback_hint) if h is not None] + [None]:  # None: all azimuths
        found = search(candidate_azimuths(hint))
        if found is not None and (best is None or found.score < best.score):
            best = found
        if best is not None and best.score <= HINT_MAX_SCORE:
            break
    return best if best is not None and best.score <= MAX_SCORE else None


def _try_azimuth(azimuth, mean_points, mean_normals, observed, static_weights, camera, face_size):
    focal, cx, cy = camera[0, 0], camera[0, 2], camera[1, 2]
    rot0, trans0 = (a.numpy().copy() for a in look_at(azimuth, PROBE_DISTANCE, torch.float64))
    seen = (
        visibility(
            torch.as_tensor(mean_points @ rot0.T + trans0), torch.as_tensor(mean_normals @ rot0.T), 0.3, 0.5
        ).numpy()
        > 0.99
    ) & (static_weights > 0.99)
    if seen.sum() < 25:
        return None
    # Distance from the apparent size, then slide the head sideways so the centroids agree.
    pred = _project_np(mean_points[seen], rot0, trans0, focal, cx, cy)
    trans0 = trans0 * (PROBE_DISTANCE * _spread(pred) / _spread(observed[seen])) / PROBE_DISTANCE
    pred = _project_np(mean_points[seen], rot0, trans0, focal, cx, cy)
    trans0[:2] += (observed[seen].mean(0) - pred.mean(0)) * trans0[2] / focal
    ok, rvec, tvec = cv2.solvePnP(
        mean_points[seen], observed[seen], camera, None, cv2.Rodrigues(rot0)[0], trans0.reshape(3, 1), True,
        cv2.SOLVEPNP_ITERATIVE,
    )  # fmt: skip
    rot, trans = cv2.Rodrigues(rvec)[0], tvec.reshape(3)
    if not ok or trans[2] <= 0:
        return None
    vis = visibility(
        torch.as_tensor(mean_points @ rot.T + trans), torch.as_tensor(mean_normals @ rot.T), 0.2, 0.5
    )
    use = vis.numpy() * static_weights > 0.5
    if use.sum() < 25:
        return None
    err = np.linalg.norm(_project_np(mean_points[use], rot, trans, focal, cx, cy) - observed[use], axis=1)
    return PoseGuess(rot, trans, float(azimuth), float(np.median(err) / face_size))


def azimuth_of(rotation: np.ndarray, translation: np.ndarray) -> float:
    """Where the camera stands around the head, in degrees (positive toward the person's left)."""
    center = -rotation.T @ translation
    return math.degrees(math.atan2(center[0], center[2]))
