"""The fit package must not import torch just by being imported: the export and the metrics read fit.frame."""

import subprocess
import sys

import pytest


def run(code: str) -> str:
    return subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    ).stdout.strip()


def test_importing_the_package_and_its_frame_module_loads_no_torch():
    assert run("import sys, noseme_ml.fit, noseme_ml.fit.frame; print('torch' in sys.modules)") == "False"


def test_numpy_only_names_load_without_torch_and_torch_names_load_on_first_use():
    assert (
        run("import sys; from noseme_ml.fit import ViewObservation; print('torch' in sys.modules)") == "False"
    )
    assert run("import sys; from noseme_ml.fit import LandmarkFlame; print('torch' in sys.modules)") == "True"


def test_an_unknown_name_is_an_attribute_error():
    import noseme_ml.fit as fit

    with pytest.raises(AttributeError, match="no attribute 'Nope'"):
        fit.Nope  # noqa: B018
    assert {"Fitter", "FitError", "LandmarkFlame", "ViewObservation", "fit_views", "finish"} <= set(
        fit.__all__
    )
