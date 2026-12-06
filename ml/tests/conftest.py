"""Every test runs with ``NOSEME_SHAPE=fit``, the landmark fit's shape, unless it sets the variable itself.

Unset, the pipeline takes SMIRK's and VGGT's shape whenever their files are in the assets folder
(``doctor.shape_mode``), so a unit test would load the real models on a machine that has them.
"""

import pytest


@pytest.fixture(autouse=True)
def landmark_fit_shape(monkeypatch):
    monkeypatch.setenv("NOSEME_SHAPE", "fit")
