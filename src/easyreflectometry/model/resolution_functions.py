# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Resolution functions for the resolution of the experiment.
When a percentage is provided we assume that the resolution is a
Gaussian distribution with a FWHM of the percentage of the q value.
To convert from a sigma value to a FWHM value we use the formula
FWHM = 2.35 * sigma [2 * np.sqrt(2 * np.log(2)) * sigma].

The :meth:`ResolutionFunction.smearing` contract returns **sigma**
(the standard deviation of the Gaussian resolution) for every resolution
type.  This matches the ``sQz`` convention used by data reduction and the
natural output of :class:`Pointwise`.  Each calculation engine wrapper is
responsible for converting sigma to the width convention of its backend
(FWHM for refnx, sigma for refl1d), so that vector resolutions are
interpreted consistently across engines (see GitHub issue #367).
"""

from __future__ import annotations

from abc import abstractmethod
from typing import List
from typing import Optional
from typing import Union

import numpy as np
from easyscience.variable import Parameter

DEFAULT_RESOLUTION_FWHM_PERCENTAGE = 5.0

#: Upper bound of a new resolution parameter's fit window, in % FWHM. A larger
#: saved value widens it rather than failing to load.
RESOLUTION_PERCENTAGE_MAX = 100.0

# Conversion factor between sigma and FWHM for a Gaussian: FWHM = SIGMA_TO_FWHM * sigma.
SIGMA_TO_FWHM = 2 * np.sqrt(2 * np.log(2))


class ResolutionFunction:
    @abstractmethod
    def smearing(self, q: Union[np.array, float]) -> np.array:
        """Return the resolution as sigma (standard deviation) at each ``q``."""
        ...

    @abstractmethod
    def as_dict(self, skip: Optional[List[str]] = None) -> dict: ...

    @classmethod
    def from_dict(cls, data: dict) -> ResolutionFunction:
        """Smearing function."""
        if data['smearing'] == 'PercentageFwhm':
            resolution = PercentageFwhm(data['constant'])
            if 'fixed' in data:
                resolution._restore_fit_state(data)
            return resolution
        if data['smearing'] == 'LinearSpline':
            return LinearSpline(data['q_data_points'], data['fwhm_values'])
        if data['smearing'] == 'Pointwise':
            return Pointwise([
                data['q_data_points'],
                data['R_data_points'],
                data['sQz_data_points'],
            ])
        raise ValueError('Unknown resolution function type')


class PercentageFwhm(ResolutionFunction):
    """A constant resolution: a Gaussian whose FWHM is ``constant`` percent of q.

    The percentage is also available as a fit parameter, :attr:`parameter`,
    created the first time it is read. Until then :attr:`constant` is a plain
    float, so the many throwaway instances (``PercentageFwhm(0)`` for
    unsmeared curves) register nothing in the global object map.
    """

    def __init__(self, constant: Union[None, float] = None):
        """Init function."""
        if constant is None:
            constant = DEFAULT_RESOLUTION_FWHM_PERCENTAGE
        self._constant = constant
        self._parameter: Optional[Parameter] = None

    @property
    def parameter(self) -> Parameter:
        """The percentage as a fit parameter (% FWHM of q), created on first use.

        Fixed by default, with a fit window of 0 to 100 % that is widened to
        hold a larger value.
        """
        if self._parameter is None:
            self._parameter = Parameter(
                display_name='resolution',
                value=self._constant,
                min=min(0.0, self._constant),
                max=max(RESOLUTION_PERCENTAGE_MAX, self._constant),
                fixed=True,
                description='Constant q-resolution dq/q: the FWHM of the Gaussian resolution in percent of q.',
            )
        return self._parameter

    @property
    def constant(self) -> float:
        """The percentage (% FWHM of q)."""
        return self._constant if self._parameter is None else self._parameter.value

    @constant.setter
    def constant(self, value: float) -> None:
        """Set the percentage; a value past the parameter's fit window widens it, as before it had one."""
        if self._parameter is None:
            self._constant = value
            return
        if value < self._parameter.min:
            self._parameter.min = value
        elif value > self._parameter.max:
            self._parameter.max = value
        self._parameter.value = value

    def smearing(self, q: Union[np.array, float]) -> np.array:
        """Return per-point sigma values from the constant FWHM percentage.

        ``constant`` is a FWHM percentage of ``q``; it is converted to an
        absolute sigma so the smearing() contract is sigma for all types.
        """
        q_array = np.asarray(q, dtype=float)
        fwhm = (self.constant / 100.0) * q_array
        return fwhm / SIGMA_TO_FWHM

    def as_dict(self, skip: Optional[List[str]] = None) -> dict:  # skip is kept for consistency of the as_dict signature
        """As dict; with the fit state (``fixed``, ``min``, ``max``, ``variance``) once :attr:`parameter` exists."""
        this_dict = {'smearing': 'PercentageFwhm', 'constant': self.constant}
        if self._parameter is not None:
            this_dict.update(
                fixed=bool(self._parameter.fixed),
                min=float(self._parameter.min),
                max=float(self._parameter.max),
                variance=None if self._parameter.variance is None else float(self._parameter.variance),
            )
        return this_dict

    def _restore_fit_state(self, data: dict) -> None:
        """Apply the fit state written by :meth:`as_dict` to :attr:`parameter`."""
        parameter = self.parameter
        value = float(data['constant'])
        parameter.min, parameter.max = -np.inf, np.inf
        parameter.value = value
        parameter.min = min(float(data['min']), value)
        parameter.max = max(float(data['max']), value)
        parameter.fixed = bool(data['fixed'])
        if data.get('variance') is not None:
            parameter.variance = float(data['variance'])


class LinearSpline(ResolutionFunction):
    def __init__(self, q_data_points: np.array, fwhm_values: np.array):
        """Init function."""
        self.q_data_points = q_data_points
        self.fwhm_values = fwhm_values

    def smearing(self, q: Union[np.array, float]) -> np.array:
        """Return per-point sigma values from the FWHM knots.

        The stored ``fwhm_values`` are FWHM widths; they are interpolated
        onto ``q`` and converted to sigma to satisfy the smearing() contract.
        """
        fwhm = np.interp(np.asarray(q, dtype=float), self.q_data_points, self.fwhm_values)
        return fwhm / SIGMA_TO_FWHM

    def as_dict(
        self, skip: Optional[List[str]] = None
    ) -> dict[str, str]:  # skip is kept for consistency of the as_dict signature
        """As dict."""
        return {
            'smearing': 'LinearSpline',
            'q_data_points': list(self.q_data_points),
            'fwhm_values': list(self.fwhm_values),
        }


class Pointwise(ResolutionFunction):
    """Pointwise resolution defined by a per-point resolution provided with the data.

    The resolution is supplied as the variance of the Qz values (``sQz``) at the
    measured Qz data points, which is the form produced by data reduction (e.g.
    ``Qz_0.variances``).  The resolution width at each point is ``sqrt(sQz)``.
    For a requested ``q`` the width is obtained by linearly interpolating onto
    ``q``, exactly as :class:`LinearSpline` does for explicitly provided widths.

    This is a convenience wrapper around :class:`LinearSpline` that derives the
    widths from the ``[Qz, R, sQz]`` triple loaded from a data file; the returned
    widths are consumed by the calculators (refnx ``x_err`` / refl1d ``dq``),
    which perform the actual convolution against the model.

    Serialization contract: ``as_dict``/``from_dict`` store ``sQz_data_points``
    as **variances** (sigma squared). This is deliberately unchanged by the
    ORSO ``value_is: FWHM`` support — FWHM columns are converted to sigma at
    load time, so stored values are always sigma squared and saved projects
    round-trip without migration.

    The widths are computed on the first :meth:`smearing` call and kept.
    Assign a new list to :attr:`q_data_points` to change the data; arrays
    edited in place after that call are not seen.
    """

    def __init__(self, q_data_points: List[np.ndarray]):
        """Init function.

        Parameters
        ----------
        q_data_points : List[np.ndarray]
            ``[Qz, R, sQz]`` where ``Qz`` are the measured Qz values, ``R`` the
            measured reflectivity (kept only for serialization round-trips) and
            ``sQz`` the variance of ``Qz`` at each point.
        """
        self.q_data_points = q_data_points

    @property
    def q_data_points(self) -> List[np.ndarray]:
        """The ``[Qz, R, sQz]`` data the widths come from."""
        return self._q_data_points

    @q_data_points.setter
    def q_data_points(self, q_data_points: List[np.ndarray]) -> None:
        self._q_data_points = q_data_points
        self._widths_cache = None

    def _widths(self) -> tuple[np.ndarray, np.ndarray]:
        """``Qz`` and the sigma at each point, computed once for the stored data."""
        if self._widths_cache is None:
            Qz = np.asarray(self.q_data_points[0], dtype=float)
            sQz = np.asarray(self.q_data_points[2], dtype=float)
            self._widths_cache = (Qz, np.sqrt(sQz))
        return self._widths_cache

    def smearing(self, q: Optional[Union[np.ndarray, float]] = None) -> np.ndarray:
        """Return the resolution sigma interpolated onto ``q``.

        ``sQz`` is the variance of ``Qz``, so the sigma at each data point is
        ``sqrt(sQz)``; values are linearly interpolated onto the requested
        ``q``.  This already satisfies the sigma smearing() contract, so no
        FWHM conversion is applied.  When ``q`` is ``None``, or ``q`` is
        exactly the stored data points, the per-point sigma values are
        returned as they are: a dataset merged from several measurements can
        hold the same ``Qz`` twice with different widths (overlapping angles),
        which no function of ``q`` can represent but a per-point lookup can.
        """
        Qz, widths = self._widths()
        if q is None:
            return widths.copy()
        q_eval = np.asarray(q, dtype=float)
        if q_eval.shape == Qz.shape and np.array_equal(q_eval, Qz):
            return widths.copy()
        # np.interp needs increasing abscissae; merged datasets are sorted, but
        # a Pointwise built directly from arrays need not be.
        order = np.argsort(Qz, kind='stable')
        return np.asarray(np.interp(q_eval, Qz[order], widths[order]))

    def as_dict(
        self, skip: Optional[List[str]] = None
    ) -> dict[str, str]:  # skip is kept for consistency of the as_dict signature
        """As dict."""
        return {
            'smearing': 'Pointwise',
            'q_data_points': list(self.q_data_points[0]),
            'R_data_points': list(self.q_data_points[1]),
            'sQz_data_points': list(self.q_data_points[2]),
        }
