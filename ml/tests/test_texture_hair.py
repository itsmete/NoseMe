"""Hair volume on a ball: the grown head follows the photo's hair outline and stays round behind it."""

from types import SimpleNamespace

import numpy as np
import trimesh

from noseme_ml.texture.hair import grow_hair, hair_thickness
from noseme_ml.texture.segment import BACKGROUND, FACE_SKIN, HAIR

RADIUS, HAIR_MM, SIDE, DISTANCE = 90.0, 25.0, 300, 600.0


def ball_with_hair():
    """A 90 mm ball whose upper half is scalp, and one front photo that shows 25 mm of hair around it."""
    ball = trimesh.creation.icosphere(subdivisions=4, radius=RADIUS)
    vertices, faces = np.asarray(ball.vertices), np.asarray(ball.faces)
    scalp = vertices[:, 1] > 0
    row, col = np.mgrid[0:SIDE, 0:SIDE]
    far = np.hypot(col - SIDE / 2, row - SIDE / 2)  # 1 px is 1 mm at the ball's middle
    classes = np.full((SIDE, SIDE), BACKGROUND, np.uint8)
    classes[far < RADIUS] = FACE_SKIN
    classes[(far < RADIUS + HAIR_MM) & (row < SIDE / 2)] = HAIR  # on the scalp and 25 mm around it
    camera = SimpleNamespace(
        rotation=np.diag([1.0, -1.0, -1.0]),
        translation=np.array([0.0, 0.0, DISTANCE]),
        focal_px=DISTANCE,
        center_px=(SIDE / 2, SIDE / 2),
    )
    return vertices, faces, scalp, [(classes, camera)]


def test_hair_grows_to_the_photo_s_outline_and_runs_out_toward_the_nape():
    vertices, faces, scalp, views = ball_with_hair()
    thickness = hair_thickness(vertices, faces, scalp, views)
    assert thickness[~scalp].max() == 0  # the face and the neck never move
    high = vertices[:, 1] > 45  # clear of the soft edge of the scalp
    rim = high & (np.abs(vertices[:, 2]) < 8)  # on the outline of the front photo
    assert abs(np.median(thickness[rim]) - HAIR_MM) < 5, np.median(thickness[rim])
    crown_back = high & (vertices[:, 2] < -40)  # no photo sees it: round, never a cap or a hole
    assert 10 < thickness[crown_back].min() and thickness[crown_back].max() < HAIR_MM + 5
    nape = scalp & (vertices[:, 2] < -40) & (vertices[:, 1] < 25)
    assert thickness[nape].mean() < 0.6 * thickness[crown_back].mean()  # cut hair runs out at the nape


def test_a_head_without_hair_in_the_photos_stays_bald():
    vertices, faces, scalp, views = ball_with_hair()
    classes = np.where(views[0][0] == HAIR, BACKGROUND, views[0][0])
    assert hair_thickness(vertices, faces, scalp, [(classes, views[0][1])]).max() == 0


def test_a_piece_of_scalp_no_photo_faces_still_gets_a_number():
    vertices, faces, scalp, views = ball_with_hair()
    island = (vertices[:, 2] < -80) & (vertices[:, 1] < -20)  # low on the back, apart from the rest
    assert island.sum() > 5
    thickness = hair_thickness(vertices, faces, scalp | island, views)
    assert np.isfinite(thickness).all() and thickness[~(scalp | island)].max() == 0
    high = vertices[:, 1] > 45
    rim = high & (np.abs(vertices[:, 2]) < 8)
    assert abs(np.median(thickness[rim]) - HAIR_MM) < 5  # the seen piece is measured as before


def test_hair_hangs_at_its_lower_edge_and_stands_up_at_the_front_hairline():
    vertices, faces, scalp, views = ball_with_hair()
    thickness = hair_thickness(vertices, faces, scalp, views)
    plain, fallen = grow_hair(vertices, faces, thickness), grow_hair(vertices, faces, thickness, views)
    assert np.allclose(fallen[thickness == 0], vertices[thickness == 0])  # skin never moves
    low = (thickness > 3) & (vertices[:, 1] < 35)
    side, brow = low & (np.abs(vertices[:, 0]) > 70), low & (vertices[:, 2] > 80)
    assert (plain[side, 1] - fallen[side, 1]).mean() > 1.0  # the sides fall
    assert (fallen[brow, 1] - plain[brow, 1]).mean() > 1.5  # the fringe stands up
    high = vertices[:, 1] > 75
    assert np.abs(fallen[high] - plain[high]).max() < 0.5  # the top is left alone


def test_no_vertex_grows_past_the_person_in_any_photo():
    vertices, faces, scalp, views = ball_with_hair()
    thickness = hair_thickness(vertices, faces, scalp, views)
    # A second photo from the side shows only 5 mm of hair around the ball.
    row, col = np.mgrid[0:SIDE, 0:SIDE]
    far = np.hypot(col - SIDE / 2, row - SIDE / 2)
    classes = np.where(far < RADIUS + 5, HAIR, BACKGROUND).astype(np.uint8)
    side = SimpleNamespace(
        rotation=np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0]]),
        translation=np.array([0.0, 0.0, DISTANCE]),
        focal_px=DISTANCE,
        center_px=(SIDE / 2, SIDE / 2),
    )

    def widest(grown):  # mm from the ball's middle, as the side photo sees the head
        seen = grown @ side.rotation.T + side.translation
        return np.hypot(*(seen[:, :2] / seen[:, 2:] * DISTANCE).T).max()

    free, held = (
        grow_hair(vertices, faces, thickness, views),
        grow_hair(vertices, faces, thickness, [*views, (classes, side)]),
    )
    assert widest(free) > RADIUS + 15 > RADIUS + 8 > widest(held)  # the side photo holds the hair back
    assert np.allclose(held[thickness == 0], vertices[thickness == 0])  # skin never moves
    crown = vertices[:, 1] > 75
    assert np.linalg.norm(held[crown], axis=1).min() > RADIUS + 2  # and the crown is still hair, not a pit
