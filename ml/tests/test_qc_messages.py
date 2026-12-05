"""The warning table must be the table of docs/ML_INTERFACE.md section 8, word for word."""

import re
from pathlib import Path

import pytest

from noseme_ml.qc.messages import TABLE, make_warning

DOC = Path(__file__).resolve().parents[2] / "docs" / "ML_INTERFACE.md"


def documented_table() -> dict[str, tuple[str, str]]:
    section = DOC.read_text(encoding="utf-8").split("## 8. QC warning codes")[1]
    rows = re.findall(r"^\| `(\w+)` \| (\w+) \| (.+?) \|$", section, flags=re.M)
    return {code: (severity, text) for code, severity, text in rows}


def test_codes_severities_and_turkish_texts_match_the_interface_document():
    assert TABLE == documented_table()


def test_every_code_of_the_schema_has_a_text():
    assert len(TABLE) == 16


def test_text_is_filled_from_params_and_params_stay_in_the_warning():
    warning = make_warning("wrong_pose", "left45", measured=8, expected=45)
    assert warning.message == "Bu fotoğraftaki baş açısı 8°. Bu alan için yaklaşık 45° gerekli."
    assert warning.params == {"measured": 8, "expected": 45}
    assert (warning.severity, warning.view) == ("error", "left45")


def test_missing_photo_names_the_slot_in_turkish():
    warning = make_warning("missing_photo", "right45")
    assert warning.message == "Zorunlu fotoğraf eksik: sağ çapraz (45°)."
    assert warning.severity == "error"


@pytest.mark.parametrize("severity", ["error", "warning", "info"])
def test_severity_can_be_overridden(severity):
    assert make_warning("no_face", "right90", severity).severity == severity
