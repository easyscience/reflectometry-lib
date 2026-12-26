# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from refnx import reflect
from refnx.reflect import reflect_model

from easyreflectometry.model import PercentageFwhm
from easyreflectometry.model import ResolutionFunction
from easyreflectometry.model.resolution_functions import SIGMA_TO_FWHM

from ..batch import Job
from ..batch import run_on_threads
from ..stateless_wrapper_base import StatelessWrapperBase
from ..stateless_wrapper_base import repeats_of
from ..stateless_wrapper_base import value_of

if TYPE_CHECKING:
    from easyreflectometry.model import Model
    from easyreflectometry.sample import Layer

#: Slab-points (kernel q points x slabs) of serial kernel work that cost as much as
#: starting and joining one more kernel thread. With t(n) = a*W/n + b*n the fastest
#: thread count is sqrt(W * a / b); this is b / a. Measured at about 2,500 to 3,250 on
#: 20 logical cores under Windows and rounded up, which errs towards fewer threads.
THREAD_COST_IN_SLAB_POINTS = 4_000
#: Kernel q points that refnx evaluates per data point to smear with a pointwise resolution.
QUADRATURE_POINTS = 17
#: What calculating in a batch costs per calculation, in the same unit: everything around
#: the kernel runs twice. DREAM runs of a 4-slab model break even at about 70 points.
SECOND_PASS_IN_SLAB_POINTS = 4_000


class RefnxWrapper(StatelessWrapperBase):
    """Calculates from a slab array built from the model on every evaluation.

    Assemblies in sample order, layers in assembly order; a repeated assembly
    is tiled ``round(|repetitions|)`` times. The refnx structure is built for
    the SLD profile only: there an assembly that is not repeated (no
    ``repetitions``, or exactly one) is flattened into its slabs and a
    repeated one becomes a ``Stack``.
    """

    def calculate(
        self, q_array: np.ndarray, model_id: str | None = None, resolution_function: ResolutionFunction | None = None
    ) -> np.ndarray:
        """Reflectivity of the model at *q_array*; see :meth:`StatelessWrapperBase.calculate`."""
        model = self._get_model(model_id)
        resolution_function = self._resolution_for(model.unique_name, resolution_function)
        inputs = (_slab_array(model), model.scale.value, model.background.value)
        return self._evaluate(Job(q_array, _x_err(resolution_function, q_array), inputs))

    def _run(self, job: Job, max_threads: int | None = None) -> np.ndarray:
        slabs, scale, background = job.inputs
        return reflect_model.reflectivity(
            job.q,
            slabs,
            scale=scale,
            bkg=background,
            dq=job.dq,
            fkernel=_sized_kernel(reflect_model.kernel, slabs.shape[0], max_threads),
        )

    def _run_batch(self, jobs: list[Job]) -> list:
        threads, kernel_threads = _shared_threads([_slab_points(job) for job in jobs])
        return run_on_threads(lambda job: self._run(job, kernel_threads), jobs, threads)

    def _worth_batching(self, jobs: list[Job]) -> bool:
        if len(jobs) < 2:
            return False
        work = [_slab_points(job) for job in jobs]
        threads, kernel_threads = _shared_threads(work)
        alone = sum(each / _threads_for(each) for each in work)
        together = sum(each / min(_threads_for(each), kernel_threads) for each in work) / threads
        return alone - together > SECOND_PASS_IN_SLAB_POINTS * len(jobs)

    def sld_profile(self, model_id: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """z and sld(z) of the model."""
        return self._build_structure(self._get_model(model_id)).sld_profile()

    @staticmethod
    def _build_structure(model: Model) -> reflect.Structure:
        components = []
        for assembly in model.sample:
            slabs = [_slab(layer) for layer in assembly.layers]
            repeats = repeats_of(assembly)
            if repeats == 1:
                components.extend(slabs)
            else:
                components.append(reflect.Stack(slabs, name=assembly.unique_name, repeats=repeats))
        return reflect.Structure(components)


def _threads_for(slab_points: int) -> int:
    """The number of kernel threads that is fastest for *slab_points* of work."""
    return max(1, min(os.cpu_count() or 1, math.isqrt(slab_points // THREAD_COST_IN_SLAB_POINTS)))


def _shared_threads(work: list[int]) -> tuple[int, int]:
    """How many jobs of *work* slab-points run at a time, and the most kernel threads each may use.

    The jobs share the cores, instead of each taking what it would take alone.
    """
    threads = min(len(work), _threads_for(sum(work)))
    return threads, max(1, (os.cpu_count() or 1) // threads)


def _slab_points(job: Job) -> int:
    """The kernel work of *job*, about."""
    # A constant dq/q is smeared on one shared grid, about as fine as the data.
    return np.size(job.q) * (QUADRATURE_POINTS if np.ndim(job.dq) else 1) * job.inputs[0].shape[0]


def _sized_kernel(base_kernel: Callable, slab_count: int, max_threads: int | None = None) -> Callable:
    """*base_kernel*, run on a thread count that follows the array refnx hands it."""

    def kernel(q, slabs, *args, **kwargs):
        threads = _threads_for(np.size(q) * slab_count)
        kwargs['threads'] = threads if max_threads is None else min(threads, max_threads)
        return base_kernel(q, slabs, *args, **kwargs)

    return kernel


def _slab_array(model: Model) -> np.ndarray:
    """The model as refnx's ``(M, 4)`` slab array, fronting medium first.

    Columns: thickness, real and imaginary SLD, roughness towards the previous slab.

    Raises
    ------
    ValueError
        If the first or last assembly is repeated.
    """
    rows = []
    repeated = []  # per component of the refnx structure
    for assembly in model.sample:
        layers = [
            (
                value_of(layer, 'thickness'),
                value_of(layer.material, 'sld'),
                value_of(layer.material, 'isld'),
                value_of(layer, 'roughness'),
            )
            for layer in assembly.layers
        ]
        repeats = repeats_of(assembly)
        if repeats == 1:
            rows.extend(layers)
            repeated.extend([False] * len(layers))
        else:
            rows.extend(layers * max(1, int(round(abs(repeats)))))
            repeated.append(True)
    if repeated and (repeated[0] or repeated[-1]):
        raise ValueError('The first and last assemblies of a sample cannot be repeated.')
    return np.array(rows, dtype=float).reshape(-1, 4)


def _slab(layer: Layer) -> reflect.Slab:
    material = layer.material
    sld = reflect.SLD(complex(value_of(material, 'sld'), value_of(material, 'isld')), name=material.unique_name)
    return reflect.Slab(value_of(layer, 'thickness'), sld, value_of(layer, 'roughness'), name=layer.unique_name)


def _x_err(resolution_function: ResolutionFunction, q_array: np.ndarray) -> np.ndarray | float:
    """The resolution in refnx's convention.

    refnx reads a scalar ``x_err`` as a constant dq/q FWHM percentage, and a
    per-point one as the FWHM at each q; ``smearing`` returns sigma.
    """
    if isinstance(resolution_function, PercentageFwhm):
        return resolution_function.constant
    return resolution_function.smearing(q_array) * SIGMA_TO_FWHM
