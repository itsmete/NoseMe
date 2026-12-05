"""The eyelid offsets on a toy (no faces): a plate floating in front of two balls, a lid ring over each."""

import numpy as np
import trimesh
from test_nose_refine import FRONT

from noseme_ml.nose.eyelids import BALL_GAP_MM, LID_RINGS, eyelid_offsets
from noseme_ml.nose.profile import project

RADIUS, EYE_X, PLATE_Z = 13.0, 32.0, 14.2  # the plate floats 1.2 mm in front of the balls


def toy():
    """Vertices, faces, the plate's mask, the two balls' vertex numbers and the plate's own faces."""
    side = np.arange(-52, 53, 2.0)
    x, y = np.meshgrid(side, np.arange(-20, 21, 2.0))
    n = x.shape[1]
    plate = np.stack([x.ravel(), y.ravel(), np.full(x.size, PLATE_Z)], 1)
    quad = np.array(
        [[j * n + i, j * n + i + 1, (j + 1) * n + i] for j in range(x.shape[0] - 1) for i in range(n - 1)]
    )
    faces = [quad, np.stack([quad[:, 1], quad[:, 1] + n, quad[:, 2]], 1)]
    vertices, balls = [plate], []
    for center in (EYE_X, -EYE_X):  # the person's left eye first, as in the pipeline
        ball = trimesh.creation.icosphere(subdivisions=2, radius=RADIUS)
        start = sum(len(v) for v in vertices)
        vertices.append(np.asarray(ball.vertices) + (center, 0.0, 0.0))
        faces.append(np.asarray(ball.faces) + start)
        balls.append(np.arange(start, start + len(ball.vertices)))
    mask = np.zeros(sum(len(v) for v in vertices), bool)
    mask[: len(plate)] = np.abs(np.abs(plate[:, 0]) - EYE_X) < 17
    return np.concatenate(vertices), np.concatenate(faces), mask, balls, np.concatenate(faces[:2])


def ring(center_x: float, half_height: float) -> np.ndarray:
    """16 points around an eye opening, in MediaPipe's ring order: corner, upper lid, corner, lower lid."""
    turn = np.pi - np.arange(16) * np.pi / 8  # from the -X corner over the top
    return np.stack([center_x + 9 * np.cos(turn), half_height * np.sin(turn)], 1)


def scene(photo_half_height: float):
    vertices, faces, mask, balls, plate_faces = toy()
    centers = vertices[plate_faces].mean(1)
    corners, pixels = [], np.zeros((478, 2))
    numbers = np.concatenate(LID_RINGS)
    for lid, center_x in zip(
        LID_RINGS, (-EYE_X, EYE_X), strict=True
    ):  # MediaPipe's first ring is the right eye
        for number, on_mesh, in_photo in zip(
            lid, ring(center_x, 5.5), ring(center_x, photo_half_height), strict=True
        ):
            corners.append(plate_faces[np.argmin(np.linalg.norm(centers[:, :2] - on_mesh, axis=1))])
            pixels[number] = project(FRONT, np.array([[*in_photo, PLATE_Z]]))[0][0]
    embedding = (np.array(corners), np.full((32, 3), 1 / 3), numbers)
    return vertices, faces, mask, balls, embedding, pixels


def test_the_lids_close_to_the_photo_and_come_to_rest_on_the_eyeballs():
    vertices, faces, mask, balls, embedding, pixels = scene(photo_half_height=3.5)
    offsets = eyelid_offsets(vertices, faces, mask, balls, embedding, FRONT, pixels)
    assert not offsets[np.concatenate(balls)].any()  # the eyeballs stay
    corners, weights, numbers = embedding
    moved = ((vertices + offsets)[corners] * weights[:, :, None]).sum(1)
    error = np.linalg.norm(project(FRONT, moved)[0] - pixels[numbers], axis=1) * 0.4  # mm at 400 mm, f 1000
    assert error.mean() < 0.3  # the lid points started up to 2 mm from the photo's
    for lid_middle in (4, 12, 20, 28):  # upper and lower lid of both eyes
        center = np.array([np.sign(moved[lid_middle, 0]) * EYE_X, 0.0, 0.0])
        assert abs(np.linalg.norm(moved[lid_middle] - center) - RADIUS - BALL_GAP_MM) < 0.2  # was 1.2 mm


def test_an_eye_that_is_closed_in_the_photo_is_left_alone():
    vertices, faces, mask, balls, embedding, pixels = scene(photo_half_height=0.8)
    assert not eyelid_offsets(vertices, faces, mask, balls, embedding, FRONT, pixels).any()


def test_a_lid_point_outside_the_eye_region_is_dropped_and_the_rest_still_fit():
    vertices, faces, mask, balls, embedding, pixels = scene(photo_half_height=3.5)
    corners, weights, numbers = embedding
    corners = corners.copy()
    corners[4] = between = (26, 27, 79)  # a triangle between the eyes (x = 0 to 2), outside the grown region
    offsets = eyelid_offsets(vertices, faces, mask, balls, (corners, weights, numbers), FRONT, pixels)
    assert offsets.any() and not offsets[list(between)].any()


def test_the_front_photo_is_the_front_slot_even_when_an_extra_stands_nearer_to_azimuth_zero(monkeypatch):
    from types import SimpleNamespace as Box

    from noseme_ml import fit as fit_package
    from noseme_ml.nose import stage

    layer = Box(corners=np.zeros((1, 3), int), bary=np.ones((1, 3)) / 3)
    fitter = Box(model=Box(layer=layer), landmark_ids=np.zeros(1, int))
    monkeypatch.setattr(fit_package.Fitter, "load", classmethod(lambda cls: fitter))
    monkeypatch.setattr(stage, "eyelid_offsets", lambda *args: args[5].azimuth_deg)  # the camera it was given
    asked = []  # what the nose's two solves were given: profile lines, then landmarks
    monkeypatch.setattr(stage, "region_offsets", lambda *args, **more: asked.append(args[4:]) or 0.0)
    names = ("eye_region", "left_eyeball", "right_eyeball", "nose")
    flame = Box(faces=np.zeros((1, 3), int), template=np.zeros((3, 3)))
    models = Box(masks={name: np.zeros(3, bool) for name in names}, flame=flame, segmenter=None)
    cameras = [Box(azimuth_deg=1.0), Box(azimuth_deg=-4.0)]  # an extra from below, then the front photo
    head = Box(vertices_mm=np.zeros((3, 3)), cameras=cameras)
    seen = [Box(landmarks_px=np.zeros((478, 2)))] * 2

    def run(views):
        steps = stage.refine_head(head, seen, models, views)
        try:
            while True:
                next(steps)
        except StopIteration as done:
            return done.value

    assert (run(["extra_0", "front"]) == -4.0).all()  # zeros plus the front camera's azimuth
    (lines, across, _), (profiles,) = asked[:2]
    assert (
        across[2][0][0].azimuth_deg == -4.0 and lines == profiles == []
    )  # the nose: front photo, no profile
    assert not run(["extra_0", "right45"]).any()  # no front photo: the head stays
