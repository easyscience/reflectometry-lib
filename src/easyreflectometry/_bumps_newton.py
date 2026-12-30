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


class ScaledBFGSFit(BFGSFit):
    """``BFGSFit`` with each parameter scaled by its range and mirrored at its bounds.

    Mirroring keeps a slope on both sides of a bound, so a parameter that
    starts on one, or passes one during the search, can still move. Clipping
    would leave it a zero gradient there.

    ``result['H']`` and ``result['L']`` stay in the scaled variables.
    """

    def solve(self, monitors, mapper=None, **options):
        """Minimize from the problem's current point; returns the best point and its value."""
        options = {**dict(self.settings), **options}
        problem = self.problem
        start = np.asarray(problem.getp(), dtype=float)
        low, high = (np.asarray(bound, dtype=float) for bound in problem.bounds())
        span = high - low
        scale = np.where(np.isfinite(span) & (span > 0), span, np.where(start != 0, np.abs(start), 1.0))

        def to_parameters(u):
            return _reflect(start + u * scale, low, high)

        def update(step, x, fx):  # quasinewton passes these by name
            point = to_parameters(x)
            monitors(step=step, point=point, value=fx, population_points=[point], population_values=[fx])
            return not monitors.stopping()

        # The same call as upstream's, apart from the variables.
        result = quasinewton(
            fn=lambda u: problem.nllf(to_parameters(u)),
            x0=np.zeros_like(start),
            monitor=update,
            itnlimit=options['steps'],
            gradtol=options['ftol'],
            steptol=1e-12,
            macheps=1e-8,
            eta=1e-8,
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
