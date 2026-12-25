# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""refl1d's experiment and probe with their numeric kernels spread over threads.

refl1d evaluates the reflectivity and the resolution smearing point by point on
one core. The points are independent, so they are split into chunks here and each
chunk runs refl1d's own kernel; the results are the same to the last bit.

The threads are a plain Python pool rather than numba's: numba's `workqueue`
threading layer aborts the process when two Python threads use it at once.
"""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import numpy as np
from refl1d import backends
from refl1d import names
from refl1d.sample import reflectivity as refl1d_kernels

#: Cost of one unit of kernel work, in nanoseconds on one core: a slab at a kernel
#: point (plain and magnetic), and a kernel point inside a data point's smearing window.
#: Measured on 20 logical cores under Windows, like the cost of a thread below.
SLAB_POINT_NS = 50
MAGNETIC_SLAB_POINT_NS = 350
WINDOW_POINT_NS = 15
#: Cost of using one more thread. With t(n) = work/n + cost*n the fastest thread
#: count is sqrt(work / cost). Chosen on whole fits: in a tight loop of kernel calls
#: a thread costs about 30_000, but with that value fits of small datasets got slower.
THREAD_NS = 150_000

# refl1d smears over the range where the Gaussian exceeds 1e-3 of its peak.
_WINDOW_HALF_WIDTH = math.sqrt(2.0 * math.log(1e3))


class ThreadedExperiment(names.Experiment):
    """An experiment that evaluates the reflectivity amplitude on several threads."""

    def _reflamp(self):
        if 'calc_r' in self._cache or backends.backend.__name__ != 'refl1d.lib.numba':
            return super()._reflamp()
        slabs = self._render_slabs()
        calc_q = self.probe.calc_Q
        if slabs.ismagnetic:
            kernel = _nogil_kernel('magnetic_amplitude')
            amplitude = _magnetic_amplitude(kernel, -calc_q / 2, slabs, self.probe)
        else:
            kernel = _nogil_kernel('reflectivity_amplitude')
            amplitude = _amplitude(kernel, -calc_q / 2, slabs, self.probe)
        self._cache['calc_r'] = calc_q, amplitude
        return self._cache['calc_r']


class ThreadedQProbe(names.QProbe):
    """A probe that smears the reflectivity on several threads."""

    def _apply_resolution(self, Qin, Rin, interpolation):
        kernel = _nogil_kernel('convolve_gaussian')
        if kernel is None or interpolation or self.resolution != 'normal' or np.iscomplexobj(Rin):
            return super()._apply_resolution(Qin, Rin, interpolation)
        q_in, r_in, q, dq = (np.ascontiguousarray(values, 'd') for values in (Qin, Rin, self.Q, self.dQ))
        smeared = np.empty_like(q)

        def smear(chunk: slice) -> None:
            kernel(q_in, r_in, q[chunk], dq[chunk], smeared[chunk])

        # The window of a point holds more kernel points the wider its resolution.
        half_width = _WINDOW_HALF_WIDTH * np.maximum(dq, 0.0)
        window = np.searchsorted(q_in, q + half_width) - np.searchsorted(q_in, q - half_width)
        _run_in_chunks(smear, (window + 1.0) * WINDOW_POINT_NS)
        return self.Q, smeared


def _amplitude(kernel: Callable, kz: np.ndarray, slabs, probe) -> np.ndarray:
    """What `refl1d.sample.reflectivity.reflectivity_amplitude` returns for *slabs*."""
    depth, sigma, rho, irho, kz = (np.ascontiguousarray(v, 'd') for v in (slabs.w, slabs.sigma, slabs.rho, slabs.irho, kz))
    irho = abs(irho) + 1e-30
    rho_index = np.zeros(kz.shape, 'i')
    amplitude = np.empty(kz.shape, 'D')

    def evaluate(chunk: slice) -> None:
        kernel(depth, sigma, rho, irho, kz[chunk], rho_index[chunk], amplitude[chunk])

    _run_in_chunks(evaluate, np.full(len(kz), float(len(depth) * SLAB_POINT_NS)))
    return amplitude


def _magnetic_amplitude(kernel: Callable, kz: np.ndarray, slabs, probe) -> tuple[np.ndarray, ...]:
    """What `refl1d.sample.reflectivity.magnetic_amplitude` returns for *slabs*: (mm, mp, pm, pp)."""
    depth, sigma, rho, irho, kz = (
        np.ascontiguousarray(v, 'd') for v in (slabs.w, slabs.sigma, slabs.rho[0], slabs.irho[0], kz)
    )
    sld_b, u1, u3 = refl1d_kernels.calculate_u1_u3(probe.H.value, slabs.rhoM, slabs.thetaM, -probe.Aguide.value)
    rho_index = np.zeros(kz.shape, 'i')
    pp, pm, mp, mm = (np.empty(kz.shape, 'D') for _ in range(4))

    def evaluate(chunk: slice) -> None:
        kernel(depth, sigma, rho, irho, sld_b, u1, u3, kz[chunk], rho_index[chunk], pp[chunk], pm[chunk], mp[chunk], mm[chunk])

    _run_in_chunks(evaluate, np.full(len(kz), float(len(depth) * MAGNETIC_SLAB_POINT_NS)))
    return mm, mp, pm, pp


_COMPILE_LOCK = threading.Lock()
_COMPILED: tuple[object, dict[str, Callable]] = (None, {})


def _wrap_reflectivity(target: Callable) -> Callable:
    def amplitude(depth, sigma, rho, irho, kz, rho_index, r):  # pragma: no cover - compiled by numba
        target(depth, sigma, rho, irho, kz, rho_index, r)

    return amplitude


def _wrap_magnetic(target: Callable) -> Callable:
    def magnetic(depth, sigma, rho, irho, sld_b, u1, u3, kz, rho_index, pp, pm, mp, mm):  # pragma: no cover - compiled by numba
        target(depth, sigma, rho, irho, sld_b, u1, u3, kz, rho_index, pp, pm, mp, mm)

    return magnetic


def _wrap_convolve(target: Callable) -> Callable:
    def convolve(q_in, r_in, q, dq, smeared):  # pragma: no cover - compiled by numba
        target(q_in, r_in, q, dq, smeared)

    return convolve


_KERNEL_WRAPPERS = {
    'reflectivity_amplitude': _wrap_reflectivity,
    'magnetic_amplitude': _wrap_magnetic,
    'convolve_gaussian': _wrap_convolve,
}


def _nogil_kernel(name: str) -> Callable | None:
    """One kernel of refl1d's numba backend, eagerly compiled without the GIL; None for another backend."""
    global _COMPILED
    backend = backends.backend
    if backend.__name__ != 'refl1d.lib.numba':
        return None
    cached_backend, kernels = _COMPILED
    if cached_backend is backend and name in kernels:
        return kernels[name]
    with _COMPILE_LOCK:
        cached_backend, kernels = _COMPILED
        if cached_backend is not backend:
            kernels = {}
        if name not in kernels:
            kernels = {**kernels, name: _compile_nogil(backend, name)}
            _COMPILED = (backend, kernels)
        return kernels[name]


def _compile_nogil(backend, name: str) -> Callable:
    # Not `cache=True`: numba would keep serving the compiled code of an older
    # refl1d after an upgrade, because only this file is checked for changes.
    import numba

    target = getattr(backend, name)
    wrapper = _KERNEL_WRAPPERS[name](target)
    signatures = getattr(target, 'nopython_signatures', ())
    if signatures:
        return numba.njit(signatures[0], nogil=True)(wrapper)
    return numba.njit(nogil=True)(wrapper)  # pragma: no cover - untyped numba backend


def _threads_for(work_ns: float) -> int:
    """The number of threads that is fastest for *work_ns* of kernel work."""
    return max(1, min(os.cpu_count() or 1, int(math.sqrt(max(0.0, work_ns) / THREAD_NS))))


def _run_in_chunks(kernel: Callable[[slice], None], work_ns: np.ndarray) -> None:
    """Call *kernel* on slices that cover every point, on as many threads as the work is worth.

    *work_ns* is the estimated work of each point; every slice gets an equal share.
    """
    done = np.cumsum(work_ns)
    threads = min(_threads_for(done[-1]), len(work_ns)) if len(work_ns) else 1
    if threads == 1:
        kernel(slice(0, len(work_ns)))
        return
    # A point goes to the chunk that the middle of its work falls in.
    inner = np.searchsorted(done - 0.5 * work_ns, done[-1] * np.arange(1, threads) / threads)
    edges = [0, *inner.tolist(), len(work_ns)]
    first, *others = [slice(start, stop) for start, stop in zip(edges, edges[1:]) if stop > start]
    pool = _pool(os.getpid())
    futures = []
    try:
        for chunk in others:
            futures.append(pool.submit(kernel, chunk))
        kernel(first)
    finally:
        # Workers write into the caller's arrays. Wait even if a later submission failed.
        errors = [future.exception() for future in futures]
    for error in errors:
        if error is not None:
            raise error


@lru_cache(maxsize=1)
def _pool(pid: int) -> ThreadPoolExecutor:
    """The threads of this process; a forked child has none of its parent's, hence the key."""
    return ThreadPoolExecutor(max_workers=os.cpu_count() or 1, thread_name_prefix='refl1d-kernel')
