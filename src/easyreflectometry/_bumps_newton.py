# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""BUMPS' Newton method in variables scaled by the parameter ranges.

``bumps.fitters.BFGSFit`` minimizes in raw parameter units. In a
reflectivity fit a background near 1e-7 sits next to a thickness near 250,
and it stops after a step or two far from the minimum.
:class:`ScaledBFGSFit` runs the same optimizer in scaled variables.
``_bumps_constraints`` substitutes it through :func:`fitclass_for` in the
fits this library runs, which are those inside an :func:`applied` block.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Iterator

import numpy as np
from bumps.fitters import BFGSFit
from bumps.quasinewton import quasinewton

#: Relative noise of the cost, as upstream passes it to ``quasinewton``.
_ETA = 1e-8

#: A parameter without a range is scaled so that a step of one scale changes
#: the cost by at least this fraction.
_COST_CHANGE = 0.01

_active: contextvars.ContextVar[bool] = contextvars.ContextVar('easyreflectometry_scaled_newton', default=False)


def _reflect(x: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Mirror each value at the finite bounds it has."""
    has_low, has_high = np.isfinite(low), np.isfinite(high)
    both, only_low, only_high = has_low & has_high, has_low & ~has_high, has_high & ~has_low
    result = x.copy()
    width = high[both] - low[both]
    folded = np.mod(x[both] - low[both], 2 * width)
    result[both] = low[both] + np.minimum(folded, 2 * width - folded)
    result[only_low] = low[only_low] + np.abs(x[only_low] - low[only_low])
    result[only_high] = high[only_high] - np.abs(high[only_high] - x[only_high])
    return np.clip(result, low, high)  # against rounding only


def _scales(cost, start: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """The scale of each parameter: its range, or a step that matters to the cost.

    Without a finite range the scale is the size of the start value, or 1
    for a start of 0. A start far smaller than the optimum would make every
    step negligible, so the scale then grows, up to 1, until a step of that
    size changes the cost.
    """
    span = high - low
    ranged = np.isfinite(span) & (span > 0)
    scale = np.where(ranged, span, np.where(start != 0, np.abs(start), 1.0))
    small = np.flatnonzero(~ranged & (scale < 1))
    if small.size == 0:
        return scale
    at_start = float(cost(start))
    for i in small:
        inward = -1.0 if np.isfinite(high[i]) else 1.0
        while scale[i] < 1:
            point = start.copy()
            point[i] += inward * scale[i]
            change = abs(float(cost(_reflect(point, low, high))) - at_start)
            if not change < _COST_CHANGE * max(abs(at_start), 1.0):  # also stops on a cost that is not finite
                break
            scale[i] = min(10 * scale[i], 1.0)
    return scale


class ScaledBFGSFit(BFGSFit):
    """``BFGSFit`` with each parameter scaled by its range and mirrored at its bounds.

    Mirroring keeps a slope on both sides of a bound, so a parameter that
    starts on one, or passes one during the search, can still move. Clipping
    would leave it a zero gradient there. Gradient steps are taken on the
    side that does not cross a bound: across one, the mirrored cost can equal
    the cost at the point itself and hide the slope.

    ``result['H']`` and ``result['L']`` stay in the scaled variables.
    """

    def solve(self, monitors, mapper=None, **options):
        """Minimize from the problem's current point; returns the best point and its value."""
        options = {**dict(self.settings), **options}
        problem = self.problem
        start = np.asarray(problem.getp(), dtype=float)
        low, high = (np.asarray(bound, dtype=float) for bound in problem.bounds())
        scale = _scales(problem.nllf, start, low, high)

        def to_parameters(u):
            return _reflect(start + u * scale, low, high)

        def cost(u):
            return problem.nllf(to_parameters(u))

        def gradient(u):
            here, value = to_parameters(u), cost(u)
            steps = np.sqrt(_ETA) * np.maximum(np.abs(u), 1.0) * np.where(u >= 0, 1.0, -1.0)
            moved = np.abs(to_parameters(u + steps) - here)
            steps = np.where(moved < (1 - 1e-6) * np.abs(steps) * scale, -steps, steps)
            return np.array([(cost(u + step) - value) / step.sum() for step in np.diag(steps)])

        def update(step, x, fx):  # quasinewton passes these by name
            point = to_parameters(x)
            monitors(step=step, point=point, value=fx, population_points=[point], population_values=[fx])
            return not monitors.stopping()

        # The same call as upstream's, apart from the variables and the gradient.
        # Given a gradient, quasinewton uses eta only as the tolerance that is
        # sqrt(eta) for its own finite differences.
        result = quasinewton(
            fn=cost,
            x0=np.zeros_like(start),
            grad=gradient,
            monitor=update,
            itnlimit=options['steps'],
            gradtol=options['ftol'],
            steptol=1e-12,
            macheps=1e-8,
            eta=np.sqrt(_ETA),
        )
        result['x'] = to_parameters(result['x'])
        self.result = result
        return result['x'], result['fx']


@contextlib.contextmanager
def applied() -> Iterator[None]:
    """Use :class:`ScaledBFGSFit` for the BUMPS Newton fits run inside the block."""
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)


def fitclass_for(fitclass):
    """The BUMPS fit class to run for ``fitclass``: the scaled one for ``BFGSFit`` inside :func:`applied`."""
    return ScaledBFGSFit if _active.get() and fitclass is BFGSFit else fitclass
