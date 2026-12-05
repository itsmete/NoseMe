"""Which warnings a photo earns from its measurements (rules.py), on hand-made Metrics."""

from dataclasses import replace

import pytest

from noseme_ml.landmarks import FaceDetection
from noseme_ml.qc.metrics import Metrics
from noseme_ml.qc.rules import photo_warnings, severity_for
from noseme_ml.qc.settings import SETTINGS

GOOD = Metrics(
    yaw_deg=0, pitch_deg=0, roll_deg=0, face_fraction=0.4, face_px=500, blur_score=100,
    brightness=0.5, p90_brightness=0.6, clipped_fraction=0, light_imbalance=0.05, neutral_score=0.95,
)  # fmt: skip
ONE_FACE = FaceDetection(num_faces=1)


def warnings(view="front", detection=ONE_FACE, **changes):
    return photo_warnings(view, True, detection, replace(GOOD, **changes))


def codes(found):
    return [(w.code, w.severity) for w in found]


def test_a_good_photo_has_no_warnings():
    assert warnings() == []


def test_unreadable_file_and_missing_face_are_errors_in_a_required_slot():
    assert codes(photo_warnings("front", False, None, None)) == [("unsupported_file", "error")]
    assert codes(photo_warnings("left45", True, FaceDetection(num_faces=0), None)) == [("no_face", "error")]


def test_the_same_problems_are_only_warnings_in_an_optional_slot():
    assert codes(photo_warnings("right90", False, None, None)) == [("unsupported_file", "warning")]
    assert codes(warnings("right90", yaw_deg=-20)) == [("wrong_pose", "warning")]
    assert severity_for("blurry", "front") == "warning"  # others keep the table severity
    assert severity_for("missing_photo", "right90") == "error"


@pytest.mark.parametrize("view", ["right90", "left90"])
def test_a_profile_photo_without_a_found_face_gets_no_warning_because_mediapipe_loses_profiles(view):
    assert photo_warnings(view, True, FaceDetection(num_faces=0), None) == []
    assert codes(photo_warnings("front", True, FaceDetection(num_faces=0), None)) == [("no_face", "error")]


def test_more_than_one_face_is_a_warning():
    assert codes(warnings(detection=FaceDetection(num_faces=2))) == [("multiple_faces", "warning")]


@pytest.mark.parametrize(("yaw", "wrong"), [(24.9, False), (-24.9, False), (25.1, True), (-40, True)])
def test_front_photo_is_wrong_pose_only_beyond_25_degrees(yaw, wrong):
    assert bool(warnings(yaw_deg=yaw)) is wrong


def test_wrong_pose_text_for_a_nearly_frontal_photo_in_the_left45_slot_matches_the_contract_fixture():
    (found,) = warnings("left45", yaw_deg=8)
    assert found.message == "Bu fotoğraftaki baş açısı 8°. Bu alan için yaklaşık 45° gerekli."
    assert found.params == {"measured": 8, "expected": 45}


def test_a_head_turned_to_the_wrong_side_shows_a_negative_measured_angle():
    (found,) = warnings("right45", yaw_deg=43)
    assert found.params == {"measured": -43, "expected": 45}


def test_45_degree_slots_accept_what_mediapipe_measures_for_a_real_45_degree_turn():
    assert warnings("right45", yaw_deg=-39) == [] and warnings("left45", yaw_deg=41) == []
    assert warnings("left90", yaw_deg=58) == []  # MediaPipe under-reads profiles
    assert codes(warnings("left90", yaw_deg=40)) == [("wrong_pose", "warning")]


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({"blur_score": 5}, "blurry"),
        ({"p90_brightness": 0.2}, "too_dark"),
        ({"brightness": 0.9}, "too_bright"),
        ({"clipped_fraction": 0.2}, "too_bright"),
        ({"light_imbalance": 0.5}, "uneven_light"),
        ({"face_fraction": 0.2}, "face_too_small"),
        ({"face_px": 300}, "low_resolution"),
        ({"neutral_score": 0.4}, "not_neutral"),
    ],
    ids=lambda v: next(iter(v)) if isinstance(v, dict) else v,
)
def test_each_measurement_beyond_its_threshold_gives_its_warning(change, code):
    assert codes(warnings(**change)) == [(code, "warning")]


def test_a_dark_skinned_face_in_good_light_is_not_too_dark():
    assert warnings(brightness=0.2, p90_brightness=0.35) == []


def test_side_light_and_expression_are_not_judged_on_turned_heads():
    assert warnings("right45", yaw_deg=-43, light_imbalance=0.8) == []
    assert warnings("left90", yaw_deg=80, neutral_score=0.1) == []


def test_every_threshold_comes_from_the_settings_object():
    strict = replace(SETTINGS, min_blur_score=200, min_face_fraction=0.5)
    found = photo_warnings("front", True, ONE_FACE, GOOD, strict)
    assert {w.code for w in found} == {"blurry", "face_too_small"}
