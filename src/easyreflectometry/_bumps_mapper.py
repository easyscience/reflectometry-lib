# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""A BUMPS mapper that calculates the curves of a whole population together.

BUMPS evaluates a DREAM generation, one point per chain, through a *mapper*, by
default point after point. The points are independent, so their reflectivity is
calculated together on several threads here (see :mod:`easyreflectometry.calculators.batch`).
BUMPS still computes every likelihood itself, including bounds and penalties.
"""

from __future__ import annotations

from functools import partial
from typing import Callable

from easyreflectometry.calculators.batch import Batch


def population_mapper(problem) -> Callable[..., list[float]]:
    """A mapper returning ``[problem.nllf(point) for point in points]``."""
    # The most calculations that were not worth running together: no smaller population is tried again.
    too_few = 1

    def mapper(points) -> list[float]:
        nonlocal too_few
        calls = [partial(problem.nllf, point) for point in points]
        if len(calls) <= too_few:
            return [call() for call in calls]
        batch = Batch()
        values = batch.evaluate(calls)
        too_few = max(too_few, batch.declined)
        return values

    return mapper
