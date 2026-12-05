"""What one photo tells the fitter: a face mesh in pixels, refused at once when it is not one."""

import numpy as np
import pytest

from noseme_ml.fit.observation import FitError, ViewObservation


def test_a_478_point_mesh_with_z_is_accepted_and_keeps_its_hints():
    view = ViewObservation(
        np.zeros((478, 3)), (1000, 1333), 26.0, azimuth_deg=-43.0, azimuth_fallback_deg=-45.0
    )
    assert (view.azimuth_deg, view.azimuth_fallback_deg) == (-43.0, -45.0)


def test_a_468_point_mesh_with_x_and_y_only_is_accepted():
    ViewObservation(np.zeros((468, 2)), (1000, 1333))


@pytest.mark.parametrize("bad", [np.zeros((100, 3)), np.zeros((478, 4)), np.zeros(478)])
def test_a_landmark_array_that_is_not_a_face_mesh_is_refused_at_once(bad):
    with pytest.raises(ValueError, match="landmarks_px"):
        ViewObservation(bad, (1000, 1333))


@pytest.mark.parametrize("size", [(0, 1333), (1000, -5), (1000,)])
def test_an_image_size_that_is_not_width_and_height_in_pixels_is_refused(size):
    with pytest.raises(ValueError, match="image_size"):
        ViewObservation(np.zeros((478, 3)), size)


def test_a_fit_error_names_the_view():
    error = FitError(2, "no camera azimuth explains the landmarks")
    assert error.view == 2 and "view 2" in str(error)
