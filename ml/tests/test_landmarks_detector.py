"""The landmark detector: pixel scaling, face choice and the empty case use a stand-in for MediaPipe, so
they run without the model file. One test loads the real model (``assets``). No test image has a face."""

from types import SimpleNamespace

import numpy as np
import pytest

from noseme_ml.landmarks import N_BLENDSHAPES, N_LANDMARKS, LandmarkDetector, default_model_path


def fake_face(cx: float, cy: float, half: float, z: float = 0.0):
    """478 normalized points on a square ring of half-size ``half`` around (cx, cy)."""
    t = np.linspace(0, 1, N_LANDMARKS, endpoint=False)
    xs = cx + half * np.cos(2 * np.pi * t)
    ys = cy + half * np.sin(2 * np.pi * t)
    return [SimpleNamespace(x=float(x), y=float(y), z=z) for x, y in zip(xs, ys, strict=True)]


class FakeLandmarker:
    def __init__(self, faces=()):
        self.faces = list(faces)
        self.seen_shapes = []

    def detect(self, image):
        self.seen_shapes.append(image.shape)
        n = len(self.faces)
        names = [f"shape{i}" for i in range(N_BLENDSHAPES)]
        return SimpleNamespace(
            face_landmarks=self.faces,
            face_blendshapes=[
                [SimpleNamespace(category_name=nm, score=0.1 * (k + 1)) for nm in names] for k in range(n)
            ],
            facial_transformation_matrixes=[np.eye(4) * (k + 1) for k in range(n)],
        )


def test_image_without_a_face_gives_zero_faces_and_no_arrays():
    detector = LandmarkDetector(landmarker=FakeLandmarker())
    result = detector.detect(np.full((60, 80, 3), 128, np.uint8))
    assert result.num_faces == 0 and not result.found
    assert result.landmarks is None and result.transform is None and result.blendshapes is None


def test_landmarks_are_scaled_from_normalized_to_pixels_of_the_given_image():
    detector = LandmarkDetector(landmarker=FakeLandmarker([fake_face(0.5, 0.25, 0.1, z=-0.03)]))
    result = detector.detect(np.zeros((200, 400, 3), np.uint8))
    assert result.landmarks.shape == (N_LANDMARKS, 3)
    assert result.landmarks[:, 0].min() == pytest.approx(0.4 * 400, abs=0.5)
    assert result.landmarks[:, 0].max() == pytest.approx(0.6 * 400, abs=0.5)
    assert result.landmarks[:, 1].min() == pytest.approx(0.15 * 200, abs=0.5)
    assert result.landmarks[:, 1].max() == pytest.approx(0.35 * 200, abs=0.5)
    assert np.allclose(result.landmarks[:, 2], -0.03)  # z stays MediaPipe's relative value


def test_the_largest_face_wins_and_the_count_covers_all_faces():
    small, large = fake_face(0.2, 0.5, 0.05), fake_face(0.7, 0.5, 0.2)
    result = LandmarkDetector(landmarker=FakeLandmarker([small, large])).detect(
        np.zeros((100, 100, 3), np.uint8)
    )
    assert result.num_faces == 2
    assert result.landmarks[:, 0].mean() == pytest.approx(70, abs=2)
    assert result.transform[0, 0] == 2.0  # the transform of the second face
    assert result.blendshapes["shape0"] == pytest.approx(0.2)


def test_shrinking_for_mediapipe_keeps_landmarks_in_original_pixels():
    fake = FakeLandmarker([fake_face(0.5, 0.5, 0.25)])
    result = LandmarkDetector(landmarker=fake).detect(np.zeros((2000, 1000, 3), np.uint8), max_side=500)
    assert fake.seen_shapes == [(500, 250, 3)]
    assert result.landmarks[:, 0].max() == pytest.approx(0.75 * 1000, abs=1)
    assert result.landmarks[:, 1].max() == pytest.approx(0.75 * 2000, abs=1)


def test_small_images_are_not_resized_and_blendshapes_are_named():
    fake = FakeLandmarker([fake_face(0.5, 0.5, 0.25)])
    result = LandmarkDetector(landmarker=fake).detect(np.zeros((300, 200, 3), np.uint8), max_side=500)
    assert fake.seen_shapes == [(300, 200, 3)]
    assert len(result.blendshapes) == N_BLENDSHAPES
    assert result.transform.shape == (4, 4)


def test_input_must_be_rgb_uint8():
    detector = LandmarkDetector(landmarker=FakeLandmarker())
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((10, 10, 3), np.float32))


def test_missing_model_file_says_how_to_get_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_assets"):
        LandmarkDetector(tmp_path / "nope.task")


@pytest.mark.assets
def test_real_model_loads_once_and_finds_no_face_in_a_blank_image():
    assert default_model_path().is_file(), "run scripts/fetch_assets.sh"
    detector = LandmarkDetector()
    for image in (
        np.full((480, 640, 3), 128, np.uint8),
        np.random.default_rng(0).integers(0, 256, (300, 300, 3), dtype=np.uint8),
    ):
        result = detector.detect(image, max_side=1024)
        assert result.num_faces == 0 and result.landmarks is None
