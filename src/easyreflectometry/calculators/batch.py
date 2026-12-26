# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Several evaluations whose reflectivity calculations run together.

An evaluation writes parameter values into a model and calculates from it, so two
evaluations of one model cannot run at the same time. The calculation itself only
needs plain numbers (a :class:`Job`), and those can. :class:`Batch` therefore runs
every call twice, serially, around one parallel step:

1. *record*: the calculators note their jobs and return placeholder curves;
2. the recorded jobs are calculated together on several threads;
3. *replay*: the calculators return the calculated curves.

A curve is looked up by every number it was calculated from. A call that asks for
something else in the replay, or whose calculation failed, is calculated on the spot,
so the results, and the errors, are those of the plain calls.
"""

from __future__ import annotations

import contextvars
import os
import threading
from collections.abc import Callable
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from functools import lru_cache
from typing import Any

import numpy as np

#: The batch that evaluations in the current context take part in. Context variables
#: are per thread, so a GUI thread keeps calculating normally while a fit runs.
_ACTIVE: contextvars.ContextVar[Batch | None] = contextvars.ContextVar('easyreflectometry_batch', default=None)


@dataclass(frozen=True, eq=False)
class Job:
    """Every number that one calculation consumes.

    ``inputs`` holds the calculator's own description of the model: arrays, and
    otherwise hashable values. A polarized job results in four curves, any other in one.
    """

    q: np.ndarray
    dq: np.ndarray | float
    inputs: tuple
    polarized: bool = False

    @cached_property
    def key(self) -> tuple:
        """Equal for two jobs exactly when all their numbers are."""
        return (self.polarized, *(_identity(value) for value in (self.q, self.dq, *self.inputs)))

    def placeholder(self) -> np.ndarray | list[np.ndarray]:
        """Something shaped like the result."""
        if self.polarized:
            return [np.ones(len(self.q)) for _ in range(4)]
        return np.ones(len(self.q))


def _identity(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.shape, value.dtype.str, value.tobytes()
    return value


class Batch:
    """One group of evaluations; see the module docstring.

    Attributes
    ----------
    ran_together : bool
        Whether :meth:`evaluate` found calculations worth running together. When it
        did not, the calls were only made slower.
    declined : int
        The number of calculations found not worth running together, 0 if any ran.
    """

    def __init__(self) -> None:
        self.ran_together = False
        self.declined = 0
        self._recording = False
        self._jobs: dict[tuple, tuple[Any, Job]] = {}
        self._results: dict[tuple, Any] = {}

    def evaluate(self, calls: Sequence[Callable[[], Any]]) -> list:
        """``[call() for call in calls]``, with the calculations of all calls running together.

        Each call must set every parameter it depends on, and is made twice.
        """
        if _ACTIVE.get() is not None:  # already part of a larger batch
            return [call() for call in calls]
        token = _ACTIVE.set(self)
        try:
            outputs = self._record(calls)
            if not self._jobs:
                return outputs  # nothing was replaced by a placeholder
            self._calculate()
            return [call() for call in calls]
        finally:
            _ACTIVE.reset(token)

    def _record(self, calls: Sequence[Callable[[], Any]]) -> list:
        outputs = []
        self._recording = True
        try:
            for call in calls:
                outputs.append(call())
        except Exception:
            # The plain loop would end here too. Once there are placeholders the
            # replay decides: it raises the error again unless one of them caused it.
            if not self._jobs:
                raise
        finally:
            self._recording = False
        return outputs

    def _calculate(self) -> None:
        by_wrapper: dict[int, list[tuple]] = {}
        for key in self._jobs:
            by_wrapper.setdefault(key[0], []).append(key)
        for keys in by_wrapper.values():
            wrapper = self._jobs[keys[0]][0]
            jobs = [self._jobs[key][1] for key in keys]
            if not wrapper._worth_batching(jobs):
                continue
            self.ran_together = True
            for key, result in zip(keys, wrapper._run_batch(jobs)):
                if result is not None:
                    self._results[key] = result
        if not self.ran_together:
            self.declined = len(self._jobs)

    def curve(self, wrapper: Any, job: Job) -> np.ndarray | list[np.ndarray] | None:
        """The placeholder or calculated result of *job*; None if it has to be calculated now."""
        key = (id(wrapper), job.key)
        if self._recording:
            self._jobs.setdefault(key, (wrapper, job))
            return job.placeholder()
        result = self._results.get(key)
        if result is None:
            return None
        # Copies: calls with the same numbers share one result.
        return [curve.copy() for curve in result] if job.polarized else result.copy()


def batched_curve(wrapper: Any, job: Job) -> np.ndarray | list[np.ndarray] | None:
    """What the active batch has for *job*; None without a batch, or if it has nothing."""
    batch = _ACTIVE.get()
    return None if batch is None else batch.curve(wrapper, job)


def evaluate_together(calls: Sequence[Callable[[], Any]]) -> list:
    """``[call() for call in calls]``, with their calculations on several threads; see :class:`Batch`."""
    return Batch().evaluate(calls)


def run_on_threads(function: Callable[[Any], Any], items: Sequence, threads: int) -> list:
    """``function(item)`` for every item, None where it raised.

    The calling thread is one of the *threads*; each takes the next item when it is free.
    """
    results = [None] * len(items)
    pending = iter(enumerate(items))
    lock = threading.Lock()

    def work() -> None:
        while True:
            with lock:
                index, item = next(pending, (None, None))
            if index is None:
                return
            try:
                results[index] = function(item)
            except Exception:  # noqa: S112 - the replay runs into it again and raises it
                continue

    futures = []
    try:
        for _ in range(threads - 1):
            futures.append(pool(os.getpid()).submit(work))
        work()
    finally:
        for future in futures:
            future.exception()
    return results


@lru_cache(maxsize=1)
def pool(pid: int) -> ThreadPoolExecutor:
    """The calculation threads of this process; a forked child has none of its parent's, hence the key."""
    return ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix='reflectivity')
