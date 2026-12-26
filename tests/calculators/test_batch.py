# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluations made together give exactly what they give one after another."""

import os
import threading
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from easyscience import global_object
from numpy.testing import assert_array_equal
from refl1d import backends

from easyreflectometry.analysis.bayesian import posterior_predictive_reflectivity
from easyreflectometry.calculators import CalculatorFactory
from easyreflectometry.calculators import batch as batch_module
from easyreflectometry.calculators.batch import Batch
from easyreflectometry.calculators.batch import Job
from easyreflectometry.calculators.batch import evaluate_together
from easyreflectometry.calculators.batch import run_on_threads
from easyreflectometry.calculators.refl1d import threaded_kernels
from easyreflectometry.calculators.refl1d import wrapper as refl1d_wrapper
from easyreflectometry.calculators.refl1d.wrapper import Refl1dWrapper
from easyreflectometry.calculators.refnx import wrapper as refnx_wrapper
from easyreflectometry.calculators.refnx.wrapper import RefnxWrapper
from easyreflectometry.model import Model
from easyreflectometry.model import PercentageFwhm
from easyreflectometry.model import Pointwise
from easyreflectometry.sample import Layer
from easyreflectometry.sample import LayerMagnetism
from easyreflectometry.sample import Material
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import RepeatingMultilayer
from easyreflectometry.sample import Sample

Q = np.linspace(0.008, 0.25, 90)
WRAPPERS = {'refnx': RefnxWrapper, 'refl1d': Refl1dWrapper}


@pytest.fixture(autouse=True)
def clear_global_map():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


def layer(sld, thickness=0.0, roughness=3.0, **kwargs):
    return Layer(Material(sld, 0.0), thickness, roughness, **kwargs)


def make_model(calculator, repeated=False, magnetic=False):
    if repeated:
        film = RepeatingMultilayer([layer(9.4, 70), layer(-1.9, 70)], 6)
    else:
        magnetism = {'magnetism': LayerMagnetism(rho_m=2.0, theta_m=200.0)} if magnetic else {}
        film = Multilayer([layer(3.5, 60, **magnetism), layer(6.0, 90)])
    model = Model(Sample(Multilayer(layer(0.0)), film, Multilayer(layer(2.07))), 1.0, 1e-7)
    factory = CalculatorFactory()
    factory.switch(calculator)
    model.interface = factory
    if magnetic:
        factory().include_magnetism = True
    return model


def evaluation(model, thickness, function=None, q=Q):
    function = function or model.interface.fit_func
    model.sample[1].layers[0].thickness.value = thickness
    return function(q, model.unique_name)


def calls_of(model, count=12, **kwargs):
    return [partial(evaluation, model, 50.0 + 1.7 * i, **kwargs) for i in range(count)]


@pytest.fixture
def cheap_threads(monkeypatch):
    """Batch calculations that are small enough for a quick test."""
    monkeypatch.setattr(refnx_wrapper, 'THREAD_COST_IN_SLAB_POINTS', 50)
    monkeypatch.setattr(refnx_wrapper, 'SECOND_PASS_IN_SLAB_POINTS', -1e9)
    monkeypatch.setattr(threaded_kernels, 'SECOND_PASS_NS', -1e9)


@pytest.fixture
def spy_batches(monkeypatch):
    """How many jobs each batch calculated together."""
    sizes = []
    for wrapper in WRAPPERS.values():
        original = wrapper._run_batch

        def run_batch(self, jobs, original=original):
            sizes.append(len(jobs))
            return original(self, jobs)

        monkeypatch.setattr(wrapper, '_run_batch', run_batch)
    return sizes


@pytest.mark.usefixtures('cheap_threads')
@pytest.mark.parametrize('calculator', WRAPPERS)
class TestSameCurves:
    @pytest.mark.parametrize('repeated', [False, True])
    @pytest.mark.parametrize('resolution', ['percentage', 'pointwise', 'unsmeared'])
    def test_curves_are_identical(self, spy_batches, calculator, repeated, resolution):
        model = make_model(calculator, repeated)
        model.resolution_function = {
            'percentage': PercentageFwhm(4.0),
            'pointwise': Pointwise([Q, np.ones_like(Q), (0.02 * Q) ** 2]),
            'unsmeared': PercentageFwhm(0.0),
        }[resolution]
        calls = calls_of(model)
        expected = [call() for call in calls]
        assert not spy_batches
        assert_array_equal(evaluate_together(calls), expected)
        assert spy_batches == [12]
        assert not np.array_equal(expected[0], expected[1])

    def test_equal_calculations_run_once_and_share_no_memory(self, spy_batches, calculator):
        model = make_model(calculator)
        first, second, *others = evaluate_together([partial(evaluation, model, t) for t in (60.0, 60.0, *range(61, 70))])
        assert spy_batches == [10]
        assert_array_equal(first, second)
        first[:] = 0
        assert np.all(second > 0) and np.all(np.array(others) > 0)

    def test_a_single_calculation_is_not_batched(self, spy_batches, calculator):
        model = make_model(calculator)
        batch = Batch()
        assert_array_equal(batch.evaluate(calls_of(model, 1))[0], evaluation(model, 50.0))
        assert not batch.ran_together and not spy_batches

    def test_a_call_that_changes_between_the_passes_is_calculated_again(self, calculator):
        """A stored curve is never handed to a different calculation."""
        model = make_model(calculator)
        thicknesses = iter([50.0, 60.0, 70.0, 80.0])
        got = evaluate_together([lambda: evaluation(model, next(thicknesses))] * 2)
        assert_array_equal(got, [evaluation(model, 70.0), evaluation(model, 80.0)])

    def test_an_error_reaches_the_caller(self, calculator):
        model = make_model(calculator)

        def fails():
            raise ValueError('no such model')

        with pytest.raises(ValueError, match='no such model'):
            evaluate_together([*calls_of(model, 2), fails])
        # and leaves nothing active behind
        assert batch_module._ACTIVE.get() is None
        assert np.all(evaluation(model, 50.0) < 1.1)

    def test_nothing_is_called_after_an_error(self, calculator):
        model = make_model(calculator)
        made = []

        def fails():
            raise ValueError('stop here')

        with pytest.raises(ValueError, match='stop here'):
            evaluate_together([partial(evaluation, model, 50.0), fails, lambda: made.append(1)])
        assert not made

    def test_a_failed_calculation_is_repeated_alone(self, monkeypatch, calculator):
        model = make_model(calculator)
        calls = calls_of(model, 4)
        expected = [call() for call in calls]
        wrapper = WRAPPERS[calculator]
        original = wrapper._run_batch
        monkeypatch.setattr(wrapper, '_run_batch', lambda self, jobs: [None, *original(self, jobs)[1:]])
        assert_array_equal(evaluate_together(calls), expected)

    def test_another_thread_calculates_normally_meanwhile(self, calculator):
        model, bystander = make_model(calculator), make_model(calculator)
        expected = evaluation(bystander, 75.0)
        seen = []

        def call():
            thread = threading.Thread(target=lambda: seen.append(evaluation(bystander, 75.0)))
            thread.start()
            thread.join()
            return evaluation(model, 50.0)

        evaluate_together([call, partial(evaluation, model, 51.0)])
        assert len(seen) == 2
        for curve in seen:
            assert_array_equal(curve, expected)

    def test_batches_do_not_nest(self, spy_batches, calculator):
        model = make_model(calculator)
        inner = [partial(evaluate_together, calls_of(model, 3)), *calls_of(model, 5)]
        expected = [call() for call in calls_of(model, 5)]
        nested, *rest = evaluate_together(inner)
        assert spy_batches == [5]
        assert_array_equal(nested, expected[:3])
        assert_array_equal(rest, expected)

    def test_posterior_predictive_uses_one_batch(self, spy_batches, calculator):
        model = make_model(calculator)
        parameter = model.sample[1].layers[0].thickness
        before = parameter.value
        draws = np.linspace(55.0, 65.0, 20)[:, None]
        median, lower, upper = posterior_predictive_reflectivity(draws, [parameter.unique_name], model, Q)
        assert spy_batches == [20]
        assert parameter.value == before
        curves = [evaluation(model, value) for value in draws[:, 0]]
        assert_array_equal(median, np.median(curves, axis=0))
        assert_array_equal(lower, np.percentile(curves, 2.5, axis=0))
        assert_array_equal(upper, np.percentile(curves, 97.5, axis=0))


@pytest.mark.usefixtures('cheap_threads')
class TestRefl1d:
    @pytest.mark.parametrize('channel', [None, 'pp', 'pm', 'mm'])
    def test_polarized_curves_are_identical(self, spy_batches, channel):
        model = make_model('refl1d', magnetic=True)
        function = model.interface.fit_func_for(channel=channel) if channel else None
        calls = calls_of(model, 6, function=function)
        expected = [call() for call in calls]
        assert_array_equal(evaluate_together(calls), expected)
        assert spy_batches == [6]

    def test_channels_of_one_model_are_one_calculation(self, spy_batches):
        model = make_model('refl1d', magnetic=True)
        calls = [partial(evaluation, model, 60.0, model.interface.fit_func_for(channel=c)) for c in ('pp', 'mm')]
        batch = Batch()
        curves = batch.evaluate(calls)
        assert not batch.ran_together and not spy_batches
        assert_array_equal(curves, [call() for call in calls])

    def test_large_batches_are_split(self, monkeypatch):
        model = make_model('refl1d')
        calls = calls_of(model, 7)
        expected = [call() for call in calls]
        monkeypatch.setattr(refl1d_wrapper, 'MAX_BATCH_POINTS', 2 * len(Q))
        with patch.object(refl1d_wrapper, 'reflectivities_of', wraps=refl1d_wrapper.reflectivities_of) as spy:
            assert_array_equal(evaluate_together(calls), expected)
        assert [len(call.args[0]) for call in spy.call_args_list] == [2, 2, 2, 1]

    @pytest.mark.parametrize('step', ['_experiment', '_curves', 'reflectivities_of'])
    def test_a_failure_leaves_the_other_jobs_alone(self, monkeypatch, step):
        model = make_model('refl1d')
        calls = calls_of(model, 3)
        expected = [call() for call in calls]
        original, counter = getattr(refl1d_wrapper, step), []

        def fails_once(*args):
            counter.append(args)
            if len(counter) == 1:
                raise RuntimeError('refl1d failed')
            return original(*args)

        monkeypatch.setattr(refl1d_wrapper, step, fails_once)
        assert_array_equal(evaluate_together(calls), expected)
        # once per job and again for the failed one; the whole group fails with its kernels
        assert len(counter) == {'_experiment': 4, '_curves': 4, 'reflectivities_of': 1}[step]

    def test_another_backend_is_not_batched(self, monkeypatch, spy_batches):
        model = make_model('refl1d')
        backend = SimpleNamespace(**{name: getattr(backends.backend, name) for name in dir(backends.backend)})
        backend.__name__ = 'refl1d.lib.python'
        monkeypatch.setattr(backends, 'backend', backend)
        calls = calls_of(model, 2)
        assert_array_equal(evaluate_together(calls), [call() for call in calls])
        assert not spy_batches

    @pytest.mark.parametrize('threads', [1, 3, 20])
    def test_shared_kernel_calls_cover_every_point_once(self, monkeypatch, threads):
        monkeypatch.setattr(threaded_kernels, '_threads_for', lambda _: threads)
        sizes = [1, 40, 3, 25]
        seen = [[] for _ in sizes]
        calls = [(partial(lambda n, points: seen[n].append(points), n), np.ones(size)) for n, size in enumerate(sizes)]
        threaded_kernels._run_calls(calls)
        for size, slices in zip(sizes, seen):
            points = np.concatenate([np.arange(s.start, s.stop) for s in sorted(slices, key=lambda s: s.start)])
            assert points.tolist() == list(range(size))


class TestRefnx:
    def test_jobs_share_the_cores(self, monkeypatch):
        """Together the jobs never ask for more kernel threads than there are cores."""
        monkeypatch.setattr(os, 'cpu_count', lambda: 8)
        model = make_model('refnx', repeated=True)
        q = np.linspace(0.008, 0.25, 600)
        model.resolution_function = Pointwise([q, np.ones_like(q), (0.02 * q) ** 2])
        used = []

        def kernel(q, slabs, *args, threads=-1, **kwargs):
            used.append(threads)
            return np.ones_like(q)

        monkeypatch.setattr(refnx_wrapper.reflect_model, 'kernel', kernel)
        evaluation(model, 50.0, q=q)
        assert used == [5]
        used.clear()
        evaluate_together(calls_of(model, 2, q=q))
        assert used == [4, 4]
        used.clear()
        evaluate_together(calls_of(model, 16, q=q))
        assert used == [1] * 16

    def test_jobs_that_use_every_core_alone_are_not_batched(self, monkeypatch, spy_batches):
        monkeypatch.setattr(os, 'cpu_count', lambda: 2)
        model = make_model('refnx', repeated=True)
        q = np.linspace(0.008, 0.25, 600)
        model.resolution_function = Pointwise([q, np.ones_like(q), (0.02 * q) ** 2])
        evaluate_together(calls_of(model, 2, q=q))
        assert not spy_batches

    def test_tiny_calculations_are_not_batched(self, spy_batches):
        model = make_model('refnx')
        evaluate_together(calls_of(model, 2, q=Q[:5]))
        assert not spy_batches


@pytest.mark.parametrize('calculator', WRAPPERS)
def test_only_calculations_that_gain_from_it_run_together(spy_batches, calculator):
    model = make_model(calculator)
    for points, together in ((25, False), (400, True)):
        q = np.linspace(0.008, 0.25, points)
        model.resolution_function = Pointwise([q, np.ones_like(q), (0.02 * q) ** 2])
        batch = Batch()
        batch.evaluate(calls_of(model, 30, q=q))
        assert batch.ran_together is together
        assert batch.declined == (0 if together else 30)
        assert spy_batches == ([30] if together else [])


class TestJobKey:
    BASE = (np.array([0.1, 0.2]), np.array([0.01, 0.02]), (np.array([[1.0, 2.0]]), 1.0, 1e-7))

    def test_equal_numbers_give_equal_keys(self):
        q, dq, inputs = self.BASE
        assert Job(q, dq, inputs).key == Job(q.copy(), dq.copy(), (inputs[0].copy(), 1.0, 1e-7)).key

    @pytest.mark.parametrize(
        'other',
        [
            Job(np.array([0.1, 0.3]), *BASE[1:]),
            Job(BASE[0], 5.0, BASE[2]),
            Job(*BASE[:2], (BASE[2][0], 1.0, 2e-7)),
            Job(*BASE[:2], (np.array([[1.0], [2.0]]), 1.0, 1e-7)),
            Job(*BASE, polarized=True),
        ],
    )
    def test_any_other_number_gives_another_key(self, other):
        assert Job(*self.BASE).key != other.key


class TestRunOnThreads:
    def test_results_keep_their_order_and_failures_are_none(self):
        def function(item):
            if item == 3:
                raise ValueError
            return item * 10

        assert run_on_threads(function, range(6), 4) == [0, 10, 20, None, 40, 50]

    def test_the_caller_is_one_of_the_threads(self):
        assert run_on_threads(lambda _: threading.current_thread(), [0], 1) == [threading.current_thread()]


def test_calls_without_calculations_are_made_once():
    made = []
    assert evaluate_together([lambda: made.append(1) or 'result']) == ['result']
    assert made == [1]
