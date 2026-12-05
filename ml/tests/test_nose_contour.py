"""The profile line of a drawn head (no faces): a skin-colored shape with a nose bump on a light wall."""

import cv2
import numpy as np

from noseme_ml.nose.contour import face_profile
from noseme_ml.texture.segment import BACKGROUND, FACE_SKIN, HAIR


class CoarseSegmenter:
    """Knows the drawing, but answers like the real model: on a grid of a few pixels, so edges are off."""

    def __init__(self, classes: np.ndarray, rgb: np.ndarray):
        self.truth, self.rgb = classes, rgb

    def classes(self, rgb: np.ndarray) -> np.ndarray:
        found = cv2.matchTemplate(self.rgb, rgb, cv2.TM_SQDIFF)  # where this crop sits in the drawing
        y, x = np.unravel_index(found.argmin(), found.shape)
        crop = self.truth[y : y + rgb.shape[0], x : x + rgb.shape[1]]
        small = cv2.resize(crop, None, fx=1 / 6, fy=1 / 6, interpolation=cv2.INTER_NEAREST)
        return cv2.resize(small, crop.shape[::-1], interpolation=cv2.INTER_NEAREST)


def drawing(facing: int):
    classes = np.full((600, 800), BACKGROUND, np.uint8)
    cv2.ellipse(classes, (400 - facing * 60, 280), (100, 150), 0, 0, 360, int(HAIR), -1)
    face = np.array(
        [[400, 180], [470, 200], [485, 270], [540, 330], [490, 345], [495, 400], [450, 450], [400, 450]]
    )
    face[:, 0] = 400 + facing * (face[:, 0] - 400)
    cv2.fillPoly(classes, [face.astype(np.int32)], int(FACE_SKIN))
    rgb = np.full((600, 800, 3), 235, np.uint8)
    rgb[classes == HAIR] = (40, 30, 25)
    rgb[classes == FACE_SKIN] = (200, 150, 130)
    return classes, cv2.GaussianBlur(rgb, (0, 0), 1.0), face


def test_the_line_follows_the_face_edge_closer_than_the_segmenter_and_knows_which_way_it_looks():
    for facing in (1, -1):
        classes, rgb, face = drawing(facing)
        line = face_profile(rgb, CoarseSegmenter(classes, rgb))
        assert line is not None and line[0, 1] < line[-1, 1]  # top to bottom
        tip = line[np.argmax(line[:, 0] * facing)]
        assert np.linalg.norm(tip - face[3]) < 6  # the nose tip of the drawing
        edge = cv2.distanceTransform((classes != FACE_SKIN).astype(np.uint8), cv2.DIST_L2, 5)
        inner = line[5:-5].round().astype(int)
        assert np.median(edge[inner[:, 1], inner[:, 0]]) < 1.5  # px; the segmenter's grid is 6 px


def test_a_photo_without_face_skin_has_no_profile():
    classes, rgb, _ = drawing(1)
    classes[classes == FACE_SKIN] = HAIR
    assert face_profile(rgb, CoarseSegmenter(classes, rgb)) is None
