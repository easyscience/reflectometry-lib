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
        slabs = _slab_array(model)
        resolution_function = self._resolution_for(model.unique_name, resolution_function)
        return reflect_model.reflectivity(
            q_array,
            slabs,
            scale=model.scale.value,
            bkg=model.background.value,
            dq=_x_err(resolution_function, q_array),
            fkernel=_sized_kernel(reflect_model.kernel, slabs.shape[0]),
        )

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


def _sized_kernel(base_kernel: Callable, slab_count: int) -> Callable:
    """*base_kernel*, run on a thread count that follows the array refnx hands it."""

    def kernel(q, slabs, *args, **kwargs):
        kwargs['threads'] = _threads_for(np.size(q) * slab_count)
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
