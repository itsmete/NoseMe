"""inspect_photo's cache: an unchanged file is inspected once, a changed or replaced one again."""

import os

import pytest
from PIL import Image
from test_qc_fakes import FakeDetector, face, textured

from noseme_ml.qc import check
from noseme_ml.qc.check import inspect_photo

W, H = 400, 1000


class Counting(FakeDetector):
    calls = 0

    def detect(self, rgb, max_side=None):
        self.calls += 1
        return super().detect(rgb, max_side)


def save(path, seed=0, width=W):
    Image.fromarray(textured(width, H, seed=seed)).save(path, compress_level=0)  # the size follows the shape
    return path


@pytest.fixture
def detector():
    return Counting({W: face(W, H, 12.0), W + 2: face(W + 2, H, -30.0)})


def test_an_unchanged_file_is_inspected_once_also_under_another_name_for_its_path(tmp_path, detector):
    path = save(tmp_path / "a.png")
    first = inspect_photo(path, detector)
    again = inspect_photo(tmp_path / "." / "a.png", detector)
    assert detector.calls == 1 and again is first
    assert (first.size, round(first.metrics.yaw_deg)) == ((W, H), 12)


def test_a_changed_file_is_inspected_again(tmp_path, detector):
    path = save(tmp_path / "a.png")
    inspect_photo(path, detector)
    save(path, width=W + 2)  # another photo under the same name
    changed = inspect_photo(path, detector)
    assert detector.calls == 2 and (changed.size, round(changed.metrics.yaw_deg)) == ((W + 2, H), -30)


def test_a_replaced_file_of_the_same_size_and_time_is_inspected_again(tmp_path, detector):
    path, other = save(tmp_path / "a.png"), save(tmp_path / "b.png", seed=1)
    before = os.stat(path)
    inspect_photo(path, detector)
    os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(other, path)  # how the API puts a new upload into a slot
    after = os.stat(path)
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert after.st_ino != before.st_ino
    inspect_photo(path, detector)
    assert detector.calls == 2


def test_other_settings_or_another_detector_do_not_share_a_result(tmp_path, detector):
    path = save(tmp_path / "a.png")
    inspect_photo(path, detector)
    inspect_photo(path, detector, check.QCSettings(max_side=512))
    inspect_photo(path, Counting({}))
    assert detector.calls == 2


def test_a_cached_result_cannot_be_changed(tmp_path, detector):
    found = inspect_photo(save(tmp_path / "a.png"), detector).detection
    with pytest.raises(ValueError):
        found.landmarks[0, 0] = 1.0
    with pytest.raises(ValueError):
        found.transform[0, 0] = 1.0
    with pytest.raises(TypeError):
        found.blendshapes["jawOpen"] = 1.0


def test_the_cache_keeps_only_the_newest_files_and_an_unreadable_file_is_not_kept(
    tmp_path, detector, monkeypatch
):
    monkeypatch.setattr(check, "CACHE_SIZE", 2)
    paths = [save(tmp_path / f"{i}.png", seed=i) for i in range(3)]
    for path in paths:
        inspect_photo(path, detector)
    inspect_photo(paths[2], detector)  # still there
    inspect_photo(paths[0], detector)  # pushed out by the two newer ones
    assert detector.calls == 4
    (tmp_path / "bad.png").write_bytes(b"not an image")
    assert inspect_photo(tmp_path / "bad.png", detector).size is None
    assert all("bad.png" not in key[0] for key in check._CACHE)
