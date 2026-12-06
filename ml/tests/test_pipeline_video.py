"""Picking video frames, with an invented video (noise frames) and a stand-in detector. No real faces."""

import dataclasses

import pytest
from test_qc_fakes import face, pose_matrix, textured

from noseme_ml.landmarks import FaceDetection
from noseme_ml.pipeline import video
from noseme_ml.qc.settings import SETTINGS

W, H = 400, 1000
BLINK = {"eyeBlinkLeft": 0.9, "eyeBlinkRight": 0.9}


class Clip:
    """Stands in for cv2.VideoCapture: 30 frames a second, each frame's number in its first pixel."""

    def __init__(self, frames):
        self.frames, self.at = frames, -1

    def get(self, what):
        return 30.0 if what == video.cv2.CAP_PROP_FPS else float(len(self.frames))

    def grab(self):
        self.at += 1
        return self.at < len(self.frames)

    def retrieve(self):
        return True, self.frames[self.at]

    def release(self):
        pass


class ByFrame:
    """A detector that knows each frame by its first pixel."""

    def __init__(self, found):
        self.found = found

    def detect(self, rgb, max_side=None):
        return self.found.get(int(rgb[0, 0, 0]), FaceDetection(num_faces=0))


def pick(monkeypatch, plan, shown=(), settings=SETTINGS):
    """``plan``: frame number -> (yaw, contrast, extra arguments of the invented face); 12 frames in all."""
    frames, found = [], {}
    for number in range(12):
        yaw, contrast, more = plan.get(number, (None, 60, {}))
        picture = textured(W, H, contrast=contrast, seed=number)
        picture[0, 0] = number
        frames.append(picture)
        if yaw is not None:
            found[number] = face(W, H, yaw, **more)
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda path: Clip(frames))
    steps = video.pick_frames("clip.mp4", ByFrame(found), list(shown), settings)
    progress = []
    while True:
        try:
            progress.append(next(steps))
        except StopIteration as done:
            return done.value, progress


def test_every_third_frame_of_a_30_fps_video_is_looked_at_and_each_gets_its_reason(monkeypatch):
    plan = {0: (0.0, 60, {}), 3: (20.0, 0, {}), 6: (40.0, 60, {"blendshapes": BLINK}), 9: (60.0, 60, {})}
    frames, progress = pick(monkeypatch, plan)
    assert [(f.index, round(f.time_s, 1), f.reason) for f in frames] == [
        (0, 0.0, None),
        (3, 0.1, "blurry"),
        (6, 0.2, "blink"),
        (9, 0.3, None),
    ]
    assert [f.rgb is not None for f in frames] == [True, False, False, True]  # only a view keeps its picture
    assert progress == sorted(progress) and 0 <= progress[0] and progress[-1] < 1
    assert pick(monkeypatch, {})[0][0].reason == "no_face"


def test_of_frames_that_show_the_same_view_the_sharpest_stays(monkeypatch):
    plan = {0: (10.0, 30, {}), 3: (12.0, 60, {}), 6: (13.0, 45, {}), 9: (30.0, 60, {})}
    frames, _ = pick(monkeypatch, plan)
    assert [f.reason for f in frames] == ["duplicate", None, "duplicate", None]
    assert frames[0].rgb is None  # the frame it replaced gave its picture back


def test_a_frame_that_shows_the_view_of_a_photo_is_a_duplicate(monkeypatch):
    plan = {0: (2.0, 60, {}), 3: (25.0, 60, {})}
    frames, _ = pick(monkeypatch, plan, shown=[pose_matrix(0.0)])
    assert [f.reason for f in frames[:2]] == ["duplicate", None]


def test_more_views_than_the_cap_are_thinned_evenly_from_side_to_side(monkeypatch):
    plan = {0: (-40.0, 60, {}), 3: (-20.0, 60, {}), 6: (0.0, 60, {}), 9: (20.0, 60, {})}
    capped = dataclasses.replace(SETTINGS, video_max_views=2)
    frames, _ = pick(monkeypatch, plan, settings=capped)
    assert [f.reason for f in frames] == [None, "duplicate", "duplicate", None]  # the two ends stay


def test_a_video_that_cannot_be_read_gives_no_frames(monkeypatch):
    monkeypatch.setattr(video.cv2, "VideoCapture", lambda path: Clip([]))
    steps = video.pick_frames("missing.mp4", ByFrame({}), [])
    with pytest.raises(StopIteration) as done:
        next(steps)
    assert done.value.value == []
