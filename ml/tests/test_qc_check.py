"""check_photos: slots, missing photos and swapped sides, with invented photos and a stand-in detector."""

import json
import subprocess
import sys
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from PIL import Image
from test_qc_fakes import FakeDetector, face, textured

from noseme_ml import CaptureSet, check_photos
from noseme_ml.qc import analyze_capture

SCHEMA = json.loads((Path(__file__).resolve().parents[2] / "shared/contracts/qc.schema.json").read_text())
H = 1000
WIDTH = {"front": 400, "right45": 402, "left45": 404, "right90": 406, "left90": 408}  # the detector's key
GOOD = {"front": 2.0, "right45": -43.0, "left45": 43.0}


def run(tmp_path, yaws: dict):
    """yaws: slot -> head yaw of the invented face, or None for a photo without a face."""
    paths, found = {}, {}
    for slot, yaw in yaws.items():
        Image.fromarray(textured(WIDTH[slot], H)).save(tmp_path / f"{slot}.png")
        paths[slot] = tmp_path / f"{slot}.png"
        if yaw is not None:
            found[WIDTH[slot]] = face(WIDTH[slot], H, yaw)
    return analyze_capture(CaptureSet(**paths), detector=FakeDetector(found))


def codes(report):
    return [(w.code, w.severity, w.view) for w in report.warnings]


def test_good_capture_is_ok_without_warnings_and_matches_the_schema(tmp_path):
    report = run(tmp_path, GOOD).report
    assert report.ok and report.warnings == []
    assert [p.view for p in report.photos] == ["front", "right45", "left45"]
    assert (report.photos[1].yaw_deg, report.photos[1].width, report.photos[1].height) == (-43.0, 402, H)
    jsonschema.Draft202012Validator(SCHEMA).validate(report.model_dump())


def test_empty_required_slots_are_missing_photo_errors_and_optional_ones_are_silent():
    report = check_photos(CaptureSet(), detector=FakeDetector({}))
    assert codes(report) == [("missing_photo", "error", v) for v in ("front", "right45", "left45")]
    assert report.ok is False and report.photos == []
    assert report.warnings[0].message == "Zorunlu fotoğraf eksik: ön."


def test_pose_warning_names_the_slot_it_belongs_to(tmp_path):
    report = run(tmp_path, {**GOOD, "left45": 8.0}).report
    assert codes(report) == [("wrong_pose", "error", "left45")] and not report.ok


def test_swapped_45_degree_photos_are_fixed_with_an_info_warning(tmp_path):
    analysis = run(tmp_path, {"front": 0.0, "right45": 44.0, "left45": -42.0})
    assert codes(analysis.report) == [("swapped_sides", "info", None)] and analysis.report.ok
    assert analysis.report.warnings[0].message == "Sağ ve sol çapraz fotoğraflar yer değiştirmiş. Düzelttik."
    assert {p.view: p.yaw_deg for p in analysis.report.photos} == {
        "front": 0.0,
        "right45": -42.0,
        "left45": 44.0,
    }
    assert analysis.capture.right45 == tmp_path / "left45.png"
    assert analysis.capture.left45 == tmp_path / "right45.png"
    assert set(analysis.metrics) == {"front", "right45", "left45"}


def test_two_photos_of_the_same_side_are_not_a_swap(tmp_path):
    report = run(tmp_path, {"front": 0.0, "right45": -43.0, "left45": -43.0}).report
    assert codes(report) == [("wrong_pose", "error", "left45")]


def test_one_wrong_side_photo_with_the_other_slot_empty_is_wrong_pose_not_a_swap(tmp_path):
    report = run(tmp_path, {"front": 0.0, "right45": 43.0}).report
    assert [c[:3] for c in codes(report)] == [
        ("wrong_pose", "error", "right45"),
        ("missing_photo", "error", "left45"),
    ]


def test_swapped_profiles_are_fixed_too(tmp_path):
    analysis = run(tmp_path, {**GOOD, "right90": 70.0, "left90": -70.0})
    assert codes(analysis.report) == [("swapped_sides", "info", None)]
    assert analysis.capture.right90 == tmp_path / "left90.png"


def test_no_face_is_an_error_in_a_required_slot_and_silent_in_a_profile_slot(tmp_path):
    report = run(tmp_path, {**GOOD, "front": None, "right90": None}).report
    assert codes(report) == [("no_face", "error", "front")]  # right90: face_found is false, no warning
    assert [p.face_found for p in report.photos] == [False, True, True, False] and not report.ok


def test_unreadable_files_are_unsupported_file_and_optional_ones_do_not_block(tmp_path):
    for name in ("front", "left90"):
        (tmp_path / f"{name}.png").write_bytes(b"not an image")
    capture = CaptureSet(front=tmp_path / "front.png", left90=tmp_path / "left90.png")
    report = check_photos(capture, detector=FakeDetector({}))
    assert ("unsupported_file", "error", "front") in codes(report)
    assert ("unsupported_file", "warning", "left90") in codes(report)
    assert [p.face_found for p in report.photos] == [False, False]


@pytest.mark.assets
def test_real_model_gives_no_face_errors_for_blank_photos(tmp_path):
    for slot in GOOD:
        Image.fromarray(np.full((480, 360, 3), 128, np.uint8)).save(tmp_path / f"{slot}.jpg")
    report = check_photos(CaptureSet(**{s: tmp_path / f"{s}.jpg" for s in GOOD}))
    assert [c[:2] for c in codes(report)] == [("no_face", "error")] * 3 and not report.ok
    jsonschema.Draft202012Validator(SCHEMA).validate(report.model_dump())


@pytest.mark.parametrize(
    "imports", ["noseme_ml", "noseme_ml, noseme_ml.types, noseme_ml.qc.messages"], ids=["package", "warnings"]
)
def test_importing_the_package_and_the_warning_table_loads_no_heavy_library(imports):
    code = f"import {imports}, sys; assert not {{'torch', 'mediapipe', 'cv2'}} & set(sys.modules)"
    subprocess.run([sys.executable, "-c", code], check=True)
    code = "import noseme_ml; assert noseme_ml.check_photos.__module__ == 'noseme_ml.qc.check'"
    subprocess.run([sys.executable, "-c", code], check=True)  # and check_photos loads on first use


EXTRA_W = (410, 412, 414)  # the detector's key for three extra photos


def with_extras(tmp_path, faces: dict, sharp=True):
    """A good capture plus one extra photo per entry of ``faces``: width -> its detection or None."""
    slots = {}
    for slot in GOOD:
        Image.fromarray(textured(WIDTH[slot], H)).save(tmp_path / f"{slot}.png")
        slots[slot] = tmp_path / f"{slot}.png"
    found = {WIDTH[slot]: face(WIDTH[slot], H, yaw) for slot, yaw in GOOD.items()}
    extras = []
    for width, detection in faces.items():
        Image.fromarray(textured(width, H, contrast=60 if sharp else 0)).save(tmp_path / f"x{width}.png")
        extras.append(tmp_path / f"x{width}.png")
        if detection is not None:
            found[width] = detection
    return analyze_capture(CaptureSet(extras=extras, **slots), detector=FakeDetector(found))


def test_extras_are_measured_and_listed_after_the_slots_by_their_place_in_the_list(tmp_path):
    analysis = with_extras(tmp_path, {410: face(410, H, 20.0), 412: face(412, H, -70.0)})
    report = analysis.report
    assert report.ok and report.warnings == []
    assert [(p.view, p.extra_index, p.yaw_deg) for p in report.photos[3:]] == [
        ("extra", 0, 20.0),
        ("extra", 1, -70.0),
    ]
    assert [e.reason for e in analysis.extras] == [None, None]
    assert analysis.capture.extras == [tmp_path / "x410.png", tmp_path / "x412.png"]
    jsonschema.Draft202012Validator(SCHEMA).validate(report.model_dump())


def test_an_extra_without_a_face_or_that_cannot_be_read_is_a_warning_and_never_blocks(tmp_path):
    analysis = with_extras(tmp_path, {410: None, 412: None})
    assert analysis.report.ok
    (tmp_path / "x412.png").write_bytes(b"not an image")
    analysis = analyze_capture(analysis.capture, detector=FakeDetector({}))  # now no slot has a face either
    extra = [(w.code, w.severity, w.extra_index) for w in analysis.report.warnings if w.view == "extra"]
    assert extra == [("extra_no_face", "warning", 0), ("extra_no_face", "warning", 1)]
    assert [e.reason for e in analysis.extras] == ["no_face", "no_face"]
    assert [p.face_found for p in analysis.report.photos[3:]] == [False, False]


def test_an_extra_that_shows_the_view_of_an_earlier_photo_is_a_duplicate(tmp_path):
    faces = {410: face(410, H, 3.0), 412: face(412, H, 20.0), 414: face(414, H, 22.0)}  # front is at 2
    analysis = with_extras(tmp_path, faces)
    assert [e.reason for e in analysis.extras] == ["duplicate", None, "duplicate"]
    assert [(w.code, w.extra_index) for w in analysis.report.warnings] == [
        ("extra_duplicate", 0),
        ("extra_duplicate", 2),
    ]
    text = "Bu ek fotoğraf başka bir fotoğrafla neredeyse aynı. Kullanılmadı."
    assert analysis.report.warnings[0].message == text and analysis.report.ok


def test_an_extra_that_is_blurred_closed_eyed_or_crowded_is_left_out_without_a_warning(tmp_path):
    blink = {"eyeBlinkLeft": 0.8, "eyeBlinkRight": 0.7}
    faces = {410: face(410, H, 20.0, blendshapes=blink), 412: face(412, H, -20.0, num_faces=2)}
    analysis = with_extras(tmp_path, faces)
    assert [e.reason for e in analysis.extras] == ["blink", "multiple_faces"]
    assert analysis.report.warnings == []
    assert with_extras(tmp_path, {414: face(414, H, 30.0)}, sharp=False).extras[0].reason == "blurry"


def test_an_extra_whose_face_leaves_the_picture_is_out_of_frame(tmp_path):
    analysis = with_extras(tmp_path, {410: face(410, H, 20.0, size=1.2)})
    assert analysis.extras[0].reason == "out_of_frame"
