# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

import unittest

import numpy as np

from easyreflectometry.model.resolution_functions import DEFAULT_RESOLUTION_FWHM_PERCENTAGE
from easyreflectometry.model.resolution_functions import SIGMA_TO_FWHM
from easyreflectometry.model.resolution_functions import LinearSpline
from easyreflectometry.model.resolution_functions import PercentageFwhm
from easyreflectometry.model.resolution_functions import Pointwise
from easyreflectometry.model.resolution_functions import ResolutionFunction


class TestPercentageFwhm(unittest.TestCase):
    def test_constructor(self):
        # When
        resolution_function = PercentageFwhm(1.0)

        # Then Expect: smearing() returns sigma = (constant / 100) * q / SIGMA_TO_FWHM
        # Negative q is not asserted: sigma scales with q here, so q < 0 yields a
        # negative width, which is meaningless. Leaving it unpinned keeps the door
        # open to guarding with abs(q) without failing this test.
        expected = (1.0 / 100.0) * np.array([0.0, 2.5]) / SIGMA_TO_FWHM
        assert np.allclose(resolution_function.smearing([0, 2.5]), expected)
        assert np.allclose(resolution_function.smearing([100]), (1.0 / 100.0) * 100.0 / SIGMA_TO_FWHM)

    def test_constructor_none(self):
        # When
        resolution_function = PercentageFwhm()

        # Then Expect: defaults to DEFAULT_RESOLUTION_FWHM_PERCENTAGE, returned as sigma
        # Negative q is not asserted -- see test_constructor.
        c = DEFAULT_RESOLUTION_FWHM_PERCENTAGE
        expected = (c / 100.0) * np.array([0.0, 2.5]) / SIGMA_TO_FWHM
        assert np.allclose(resolution_function.smearing([0, 2.5]), expected)
        assert np.allclose(resolution_function.smearing([100]), (c / 100.0) * 100.0 / SIGMA_TO_FWHM)

    def test_as_dict(self):
        # When
        resolution_function = PercentageFwhm(1.0)

        # Then Expect
        resolution_function.as_dict() == {'smearing': 'PercentageFwhm', 'constant': 1.0}

    def test_dict_round_trip(self):
        # When
        expected_resolution_function = PercentageFwhm(1.0)
        res_dict = expected_resolution_function.as_dict()

        # Then
        resolution_function = ResolutionFunction.from_dict(res_dict)

        # Expect
        assert all(resolution_function.smearing([0, 2.5]) == expected_resolution_function.smearing([0, 2.5]))


class TestLinearSpline(unittest.TestCase):
    def test_constructor(self):
        # When
        resolution_function = LinearSpline(q_data_points=[0, 10], fwhm_values=[5, 10])

        # Then Expect: smearing() returns sigma (FWHM knots converted to sigma)
        # Unlike PercentageFwhm, q outside the knot range is meaningful here:
        # np.interp clamps to the end knots, so the width stays positive.
        assert np.allclose(resolution_function.smearing([0, 2.5]), np.array([5, 6.25]) / SIGMA_TO_FWHM)
        assert np.allclose(resolution_function.smearing([-100]), np.array([5.0]) / SIGMA_TO_FWHM)
        assert np.allclose(resolution_function.smearing([100]), np.array([10.0]) / SIGMA_TO_FWHM)

    def test_as_dict(self):
        # When
        resolution_function = LinearSpline(q_data_points=[0, 10], fwhm_values=[5, 10])

        # Then Expect
        resolution_function.as_dict() == {
            'smearing': 'LinearSpline',
            'q_data_points': [0, 10],
            'fwhm_values': [5, 10],
        }

    def test_dict_round_trip(self):
        # When
        expected_resolution_function = LinearSpline(q_data_points=[0, 10], fwhm_values=[5, 10])
        res_dict = expected_resolution_function.as_dict()

        # Then
        resolution_function = ResolutionFunction.from_dict(res_dict)

        # Expect
        assert all(resolution_function.smearing([0, 2.5]) == expected_resolution_function.smearing([0, 2.5]))


class TestPointwise(unittest.TestCase):
    data_points = []
    data_points.append([0.1, 0.2, 0.3, 0.4, 0.5])  # Qz
    data_points.append([1.1, 2.2, 3.3, 4.4, 5.5])  # R
    data_points.append([0.03, 0.04, 0.05, 0.06, 0.07])  # sQz

    def test_constructor(self):
        # When
        resolution_function = Pointwise(q_data_points=self.data_points)

        # Then Expect: smearing returns the resolution width sqrt(sQz) at the data
        # points, since sQz holds the variance of Qz (consistent with LinearSpline).
        expected_widths = np.sqrt(self.data_points[2])
        assert np.allclose(
            np.array(resolution_function.smearing()),
            expected_widths,
        )

    def test_smearing_interpolates_onto_q(self):
        # When
        resolution_function = Pointwise(q_data_points=self.data_points)

        # Then Expect: requesting points between data points linearly interpolates the width.
        widths = np.sqrt(self.data_points[2])
        expected = np.interp([0.15, 0.25], self.data_points[0], widths)
        assert np.allclose(resolution_function.smearing([0.15, 0.25]), expected)

    def test_smearing_returns_a_copy(self):
        resolution_function = Pointwise(q_data_points=self.data_points)
        for q in (None, self.data_points[0], [0.15, 0.25]):
            expected = resolution_function.smearing(q).copy()
            resolution_function.smearing(q)[:] = -1.0
            np.testing.assert_array_equal(resolution_function.smearing(q), expected)

    def test_widths_are_computed_once(self):
        resolution_function = Pointwise(q_data_points=self.data_points)
        resolution_function.smearing()
        widths = resolution_function._widths()[1]
        resolution_function.smearing([0.15, 0.25])
        assert resolution_function._widths()[1] is widths

    def test_new_data_points_are_seen(self):
        resolution_function = Pointwise(q_data_points=self.data_points)
        resolution_function.smearing()
        resolution_function.q_data_points = [[0.1, 0.2], [1.0, 1.0], [0.04, 0.09]]
        np.testing.assert_allclose(resolution_function.smearing(), [0.2, 0.3])

    def test_as_dict(self):
        # When
        resolution_function = Pointwise(q_data_points=self.data_points)

        # Then Expect
        assert resolution_function.as_dict(), {'smearing': 'Pointwise', 'q_data_points': [0, 10]}

    def test_dict_round_trip(self):
        # When
        expected_resolution_function = Pointwise(q_data_points=self.data_points)
        res_dict = expected_resolution_function.as_dict()

        # Then
        resolution_function = ResolutionFunction.from_dict(res_dict)

        # Expect
        assert all(resolution_function.smearing() == expected_resolution_function.smearing())
