# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""The threaded kernels give exactly what refl1d gives on one thread."""

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from refl1d import backends
from refl1d import names
from refl1d.sample.layers import Repeat

from easyreflectometry.calculators.refl1d import threaded_kernels
from easyreflectometry.calculators.refl1d.threaded_kernels import ThreadedExperiment
from easyreflectometry.calculators.refl1d.threaded_kernels import ThreadedQProbe

Q = np.linspace(0.005, 0.3, 60)


def slab(rho, thickness=0.0, sigma=3.0, irho=0.0, magnetism=None):
    return names.Slab(names.SLD(rho=rho, irho=irho), thickness=thickness, interface=sigma, magnetism=magnetism)


def plain_sample():
    return slab(2.07) | slab(4.0, 80.0, irho=0.2) | slab(-0.5, 40.0) | slab(0.0)


def repeated_sample():
    return slab(2.07) | Repeat(slab(9.4, 70.0) | slab(-1.9, 70.0), repeat=8) | slab(0.0)


def magnetic_sample():
    film = slab(4.0, 100.0, irho=0.1, magnetism=names.Magnetism(rhoM=2.0, thetaM=200.0))
    return slab(2.07) | film | slab(1.0, 30.0) | slab(0.0)


def probe_of(kind, q, dq, polarized=False):
    regions = [names.OversampledRegion(np.min(q - 3.5 * dq), np.max(q + 3.5 * dq), 21 * len(q))]
    if not polarized:
        return kind(Q=q, dQ=dq, intensity=0.9, background=1e-7, oversampled_regions=regions)
    probes = [kind(Q=q, dQ=dq, intensity=0.9, background=1e-7) for _ in range(4)]
    for probe in probes:
        probe.theta_offset = names.Parameter.default(0, name='theta_offset')
    return names.PolarizedQProbe(xs=probes, name='polarized', Aguide=250.0, H=0.5, oversampled_regions=regions)


@pytest.fixture
def seven_threads(monkeypatch):
    """Split every kernel call in seven, and record the size of each split."""
    calls = []

    def threads_for(work_ns):
        calls.append(work_ns)
        return 7

    monkeypatch.setattr(threaded_kernels, '_threads_for', threads_for)
    return calls


GRIDS = {
    'even': (Q, 0.02 * Q),
    'unsmeared': (Q, np.zeros_like(Q)),
    'jumps': (Q, np.where(np.arange(len(Q)) % 5, 1e-4, 1e-2)),
    'merged': (np.repeat(Q, 2), np.tile([1e-5, 5e-3], len(Q))),
    'unsorted': (Q[::-1], 0.02 * Q[::-1]),
    'fewer points than threads': (Q[:3], 0.02 * Q[:3]),
    'one point': (Q[:1], 0.02 * Q[:1]),
}


class TestAgainstRefl1d:
    @pytest.mark.parametrize('grid', GRIDS)
    @pytest.mark.parametrize('sample', [plain_sample, repeated_sample])
    def test_reflectivity_is_identical(self, seven_threads, sample, grid):
        expected = names.Experiment(probe=probe_of(names.QProbe, *GRIDS[grid]), sample=sample()).reflectivity()
        threaded = ThreadedExperiment(probe=probe_of(ThreadedQProbe, *GRIDS[grid]), sample=sample()).reflectivity()
        assert_array_equal(threaded, expected)
        assert np.all(np.isfinite(threaded[1]))
        assert len(seven_threads) == 2  # the reflectivity and the smearing

    @pytest.mark.parametrize('grid', ['even', 'merged'])
    @pytest.mark.parametrize('sample', [magnetic_sample, plain_sample])
    def test_polarized_reflectivity_is_identical(self, seven_threads, sample, grid):
        expected = names.Experiment(probe=probe_of(names.QProbe, *GRIDS[grid], polarized=True), sample=sample())
        threaded = ThreadedExperiment(probe=probe_of(ThreadedQProbe, *GRIDS[grid], polarized=True), sample=sample())
        channels = threaded.reflectivity()
        assert len(channels) == 4
        for channel, reference in zip(channels, expected.reflectivity()):
            assert_array_equal(channel, reference)
        assert len(seven_threads) == 5  # the reflectivity and four smearings

    def test_uniform_resolution_is_left_to_refl1d(self, seven_threads):
        results = []
        for kind in (names.QProbe, ThreadedQProbe):
            probe = kind(Q=Q, dQ=0.02 * Q, resolution='uniform')
            results.append(probe._apply_resolution(Q, np.exp(-Q), 0)[1])
        assert_array_equal(*results)
        assert not seven_threads

    def test_another_backend_is_left_to_refl1d(self, monkeypatch, seven_threads):
        backend = SimpleNamespace(**{name: getattr(backends.backend, name) for name in dir(backends.backend)})
        backend.__name__ = 'refl1d.lib.python'
        monkeypatch.setattr(backends, 'backend', backend)
        expected = names.Experiment(probe=probe_of(names.QProbe, *GRIDS['even']), sample=plain_sample()).reflectivity()
        threaded = ThreadedExperiment(probe=probe_of(ThreadedQProbe, *GRIDS['even']), sample=plain_sample()).reflectivity()
        assert_array_equal(threaded, expected)
        assert not seven_threads

    def test_evaluations_from_several_python_threads(self, seven_threads):
        def evaluate(_):
            return ThreadedExperiment(probe=probe_of(ThreadedQProbe, *GRIDS['even']), sample=plain_sample()).reflectivity()[1]

        expected = evaluate(0)
        with ThreadPoolExecutor(8) as pool:
            for result in pool.map(evaluate, range(40)):
                assert_array_equal(result, expected)

    @pytest.mark.parametrize('polarized', [False, True])
    def test_float32_q_without_oversampling_matches_refl1d(self, seven_threads, polarized):
        q = Q.astype(np.float32)
        dq = (0.02 * Q).astype(np.float32)
        sample = magnetic_sample if polarized else plain_sample

        def make_probe(kind):
            if not polarized:
                return kind(Q=q, dQ=dq, intensity=0.9, background=1e-7)
            probes = [kind(Q=q, dQ=dq, intensity=0.9, background=1e-7) for _ in range(4)]
            for probe in probes:
                probe.theta_offset = names.Parameter.default(0, name='theta_offset')
            return names.PolarizedQProbe(xs=probes, name='polarized', Aguide=250.0, H=0.5)

        expected = names.Experiment(probe=make_probe(names.QProbe), sample=sample()).reflectivity()
        threaded = ThreadedExperiment(probe=make_probe(ThreadedQProbe), sample=sample()).reflectivity()
        if polarized:
            for channel, reference in zip(threaded, expected):
                assert_array_equal(channel, reference)
        else:
            assert_array_equal(threaded, expected)

    def test_negative_dq_matches_refl1d(self):
        dq = -0.02 * Q
        expected = names.Experiment(probe=names.QProbe(Q=Q, dQ=dq), sample=plain_sample()).reflectivity()
        threaded = ThreadedExperiment(probe=ThreadedQProbe(Q=Q, dQ=dq), sample=plain_sample()).reflectivity()
        assert_array_equal(threaded, expected)


class TestKernelCompilation:
    def test_kernels_compile_eagerly_and_independently(self, monkeypatch):
        monkeypatch.setattr(threaded_kernels, '_COMPILED', (None, {}))
        compiled = []
        real_compile = threaded_kernels._compile_nogil

        def spy(backend, name):
            compiled.append(name)
            return real_compile(backend, name)

        monkeypatch.setattr(threaded_kernels, '_compile_nogil', spy)

        amp = threaded_kernels._nogil_kernel('reflectivity_amplitude')
        assert compiled == ['reflectivity_amplitude']
        assert len(amp.overloads) == 1
        assert amp.targetoptions['nogil'] is True

        # Concurrent lookups for the same uncompiled kernel compile it only once.
        barrier = threading.Barrier(4)

        def fetch(_):
            barrier.wait()
            return threaded_kernels._nogil_kernel('convolve_gaussian')

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(fetch, range(4)))
        assert compiled == ['reflectivity_amplitude', 'convolve_gaussian']
        assert all(result is results[0] for result in results)
        assert len(results[0].overloads) == 1


class TestChunks:
    @staticmethod
    def _chunks(work, monkeypatch, threads):
        monkeypatch.setattr(threaded_kernels, '_threads_for', lambda _: threads)
        chunks = []
        threaded_kernels._run_in_chunks(chunks.append, np.asarray(work, dtype=float))
        return sorted((chunk.start, chunk.stop) for chunk in chunks)

    def test_chunks_share_the_work_not_the_points(self, monkeypatch):
        work = np.arange(1.0, 101.0)
        chunks = self._chunks(work, monkeypatch, 4)
        assert len(chunks) == 4
        for start, stop in chunks:
            assert work[start:stop].sum() == pytest.approx(work.sum() / 4, rel=0.1)

    @pytest.mark.parametrize('work', [[1.0], [1.0, 1.0], [1e6, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1e6], np.ones(50)])
    @pytest.mark.parametrize('threads', [1, 3, 20])
    def test_every_point_is_covered_once(self, monkeypatch, work, threads):
        chunks = self._chunks(work, monkeypatch, threads)
        assert np.concatenate([np.arange(*chunk) for chunk in chunks]).tolist() == list(range(len(work)))

    def test_an_error_is_raised_after_every_chunk_finished(self, monkeypatch):
        monkeypatch.setattr(threaded_kernels, '_threads_for', lambda _: 3)
        finished = []

        def kernel(chunk):
            if chunk.start == 1:
                raise RuntimeError('kernel failed')
            finished.append(chunk.start)

        with pytest.raises(RuntimeError, match='kernel failed'):
            threaded_kernels._run_in_chunks(kernel, np.ones(3))
        assert sorted(finished) == [0, 2]

    def test_submission_failure_waits_for_all_accepted_chunks(self, monkeypatch):
        monkeypatch.setattr(threaded_kernels, '_threads_for', lambda _: 4)
        first, second = Mock(), Mock()
        first.exception.return_value = ValueError('kernel failed')
        second.exception.return_value = None
        pool = Mock(spec=ThreadPoolExecutor)
        pool.submit.side_effect = [first, second, RuntimeError('submission failed')]
        monkeypatch.setattr(threaded_kernels, '_pool', lambda _: pool)

        with pytest.raises(RuntimeError, match='submission failed'):
            threaded_kernels._run_in_chunks(Mock(), np.ones(4))
        first.exception.assert_called_once_with()
        second.exception.assert_called_once_with()

    def test_small_work_stays_on_the_calling_thread(self):
        callers = []
        threaded_kernels._run_in_chunks(lambda chunk: callers.append(threading.current_thread()), np.ones(100))
        assert callers == [threading.current_thread()]

    @pytest.mark.parametrize(
        'work_us, cores, threads',
        [(-100, 20, 1), (0, 20, 1), (599, 20, 1), (600, 20, 2), (15_000, 20, 10), (1e6, 20, 20), (1e6, 4, 4), (1e6, None, 1)],
    )
    def test_thread_count_follows_the_work(self, monkeypatch, work_us, cores, threads):
        monkeypatch.setattr(os, 'cpu_count', lambda: cores)
        assert threaded_kernels._threads_for(1e3 * work_us) == threads

    def test_a_forked_process_gets_its_own_pool(self):
        own = threaded_kernels._pool(os.getpid())
        assert threaded_kernels._pool(os.getpid()) is own
        other = threaded_kernels._pool(-1)
        try:
            assert other is not own
        finally:
            other.shutdown(wait=True)
            threaded_kernels._pool.cache_clear()
