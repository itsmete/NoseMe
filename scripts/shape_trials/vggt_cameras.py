"""VGGT's own cameras in place of our landmark fit (#438, MC's question); texture, tools, export run on them.

``own_fit`` turns a ``vggt_shape.ScanFit`` and VGGT's predicted cameras into our ``FitResult``: the posed head
in our head frame, one ``ViewCamera`` per photo. Nothing here reads or writes a photo.
"""

from __future__ import annotations

import numpy as np
import torch
from vggt_shape import ScanFit, landmark_ids

from noseme_ml.fit.frame import DEFAULT_ANCHORS, head_frame
from noseme_ml.fit.result import FitResult, ViewCamera


def own_fit(model, scan_fit: ScanFit, pred: dict, observations: list) -> FitResult:
    """Our ``FitResult`` for the posed head of ``scan_fit`` with VGGT's own cameras, no landmark fit.

    ``observations`` are the photos' ``ViewObservation`` in the order VGGT saw them. The head goes into our
    head frame (as ``fit.result.finish`` does), with no iris scale: the size is the fit's. Each camera is
    VGGT's, moved through the fit's similarity (projection does not see the scale) and from the 518 px crop
    back to the photo's pixels. ``rmse_px`` is the landmark reprojection error, as in our fit.
    """
    ids = landmark_ids(model)
    row = {int(m): i for i, m in enumerate(ids)}
    verts = scan_fit.posed
    with torch.no_grad():
        pts = model.layer(
            torch.as_tensor(verts, dtype=model.flame.template.dtype, device=model.mean.device)[None]
        )
    pts = pts[0].double().cpu().numpy()
    frame_rot, origin = head_frame(
        verts, pts[row[DEFAULT_ANCHORS.lid_left]], pts[row[DEFAULT_ANCHORS.lid_right]]
    )
    framed, framed_pts = (verts - origin) @ frame_rot.T, (pts - origin) @ frame_rot.T
    to_vggt = scan_fit.rotation.T  # flame -> vggt rotation (the scale cancels in the projection)
    cameras = []
    for k, seen in enumerate(observations):
        ext, intr, crop = pred["extrinsic"][k], pred["intrinsic"][k], pred["crop_matrix"][k]
        rot = ext[:, :3] @ to_vggt @ frame_rot.T
        trans = ext[:, :3] @ to_vggt @ (origin - scan_fit.translation) + scan_fit.scale * ext[:, 3]
        a = crop[0, 0]
        focal = float((intr[0, 0] + intr[1, 1]) / 2 / a)
        center = ((intr[0, 2] + 0.5 - crop[0, 2]) / a, (intr[1, 2] + 0.5 - crop[1, 2]) / a)
        cam = framed_pts @ rot.T + trans
        uv = cam[:, :2] / cam[:, 2:3] * focal + np.asarray(center)
        rmse = float(np.sqrt(((uv - seen.landmarks_px[ids, :2]) ** 2).sum(1).mean()))
        position = -rot.T @ trans
        cameras.append(
            ViewCamera(
                rotation=rot,
                translation=trans,
                focal_px=focal,
                center_px=(float(center[0]), float(center[1])),
                image_size=seen.image_size,
                azimuth_deg=float(np.degrees(np.arctan2(position[0], position[2]))),
                rmse_px=rmse,
            )
        )
    pitch = float(np.degrees(np.arcsin(np.clip(frame_rot[2, 1], -1, 1))))
    return FitResult(
        vertices_mm=framed,
        shape=np.zeros(0),
        expression=np.zeros(0),
        scale=1.0,
        iris=None,
        cameras=cameras,
        pitch_deg=pitch,
    )
