# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""DREAM populations and simultaneous fits calculated together give the serial results.

Two DREAM runs with one seed differ on their own, so likelihoods are compared, not draws.
"""

import numpy as np
import pytest
import scipp as sc
from easyscience import Minimizers
from easyscience import global_object
from easyscience.fitting.samplers import sampler_bumps

from easyreflectometry.calculators import CalculatorFactory
from easyreflectometry.calculators.refl1d import threaded_kernels
from easyreflectometry.calculators.refl1d.wrapper import Refl1dWrapper
from easyreflectometry.calculators.refnx import wrapper as refnx_wrapper
from easyreflectometry.calculators.refnx.wrapper import RefnxWrapper
from easyreflectometry.data import DataSet1D
from easyreflectometry.fitting import MultiFitter
from easyreflectometry.model import Model
from easyreflectometry.model import Pointwise
from easyreflectometry.sample import Layer
from easyreflectometry.sample import Material
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import Sample

WRAPPERS = {'refnx': RefnxWrapper, 'refl1d': Refl1dWrapper}


@pytest.fixture(autouse=True)
def clear_global_map():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


@pytest.fixture(autouse=True)
def cheap_threads(monkeypatch):
    """Batch calculations that are small enough for a quick test."""
    monkeypatch.setattr(refnx_wrapper, 'THREAD_COST_IN_SLAB_POINTS', 50)
    monkeypatch.setattr(refnx_wrapper, 'SECOND_PASS_IN_SLAB_POINTS', -1e9)
    monkeypatch.setattr(threaded_kernels, 'SECOND_PASS_NS', -1e9)


@pytest.fixture
def batch_sizes(monkeypatch):
    sizes = []
    for wrapper in WRAPPERS.values():
        original = wrapper._run_batch

        def run_batch(self, jobs, original=original):
            sizes.append(len(jobs))
            return original(self, jobs)

        monkeypatch.setattr(wrapper, '_run_batch', run_batch)
    return sizes


@pytest.fixture
def drivers(monkeypatch):
    """The BUMPS drivers that sampling creates, with their problems and mappers."""
    seen = []
    original = sampler_bumps.FitDriver
    while getattr(original, '_easyreflectometry_shim', False):
        original = original.__wrapped__

    def driver(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]

    monkeypatch.setattr(sampler_bumps, 'FitDriver', driver)
    return seen


def make_fitter(calculator, minimizer=Minimizers.Bumps_lm, datasets=2, points=80):
    layers = [Layer(Material(sld, 0.0), t, r) for sld, t, r in ((0.0, 0, 0), (3.5, 60, 3), (6.0, 90, 3), (2.07, 0, 3))]
    model = Model(Sample(*(Multilayer(layer) for layer in layers)), 1.0, 1e-7)
    factory = CalculatorFactory()
    factory.switch(calculator)
    model.interface = factory
    experiments = []
    for index in range(datasets):
        q = np.linspace(0.01, 0.2 + 0.02 * index, points)
        resolution = Pointwise([q, np.ones_like(q), ((0.02 + 0.01 * index) * q) ** 2])
        y = factory.fit_func_for(resolution_function=resolution)(q, model.unique_name)
        y = y * (1 + 0.02 * np.random.default_rng(index).normal(size=points))
        dataset = DataSet1D(name=f'd{index}', x=q, y=y, ye=(0.02 * y) ** 2, model=model)
        dataset.resolution_function = resolution
        experiments.append(dataset)
    pars = [layers[1].thickness, layers[2].thickness]
    for parameter, factor in zip(pars, (1.03, 0.98)):
        parameter.min, parameter.max = 0.5 * parameter.value, 1.5 * parameter.value
        parameter.value = parameter.value * factor
        parameter.fixed = False
    fitter = MultiFitter.for_experiments(experiments)
    fitter.switch_minimizer(minimizer)
    return fitter, pars


@pytest.mark.parametrize('calculator', WRAPPERS)
class TestSampling:
    def test_the_mapper_gives_the_likelihoods_of_bumps(self, calculator, drivers, batch_sizes):
        fitter, _ = make_fitter(calculator)

        class ThickerThanTwoHundred:
            """An inequality constraint: penalises a total thickness above 200."""

            def __init__(self, pars):
                self.pars = list(pars.values())

            def __float__(self):
                return max(0.0, float(sum(p.value for p in self.pars)) - 200.0)

        fitter.mcmc_sample(
            samples=20, burn=1, thin=1, population=5, constraints_factory=lambda pars: [ThickerThanTwoHundred(pars)]
        )
        problem, mapper = drivers[0].problem, drivers[0].mapper
        rng = np.random.default_rng(3)
        points = np.array([60.0, 90.0]) * (1 + 0.03 * rng.normal(size=(10, 2)))
        points[2] = [1e4, 90.0]  # out of bounds
        points[5] = [80.0, 130.0]  # violates the constraint
        batch_sizes.clear()
        serial = [problem.nllf(point) for point in points]
        assert not batch_sizes
        assert mapper(points) == serial
        assert batch_sizes == [16]  # 8 points that are calculated at all, 2 datasets
        assert np.isinf(serial[2]) and serial[5] > 1e11

    def test_a_point_that_fails_is_nan_as_without_a_mapper(self, calculator, drivers, monkeypatch):
        fitter, _ = make_fitter(calculator, datasets=1)
        fitter.mcmc_sample(samples=20, burn=1, thin=1, population=5)
        problem, mapper = drivers[0].problem, drivers[0].mapper
        wrapper = WRAPPERS[calculator]
        original = wrapper.calculate

        def calculate(self, q_array, model_id=None, resolution_function=None):
            if self._get_model(model_id).sample[1].layers[0].thickness.value > 65:
                raise RuntimeError('cannot calculate this')
            return original(self, q_array, model_id, resolution_function)

        monkeypatch.setattr(wrapper, 'calculate', calculate)
        points = [[60.0, 90.0], [70.0, 90.0], [61.0, 90.0]]
        np.testing.assert_array_equal(mapper(points), [problem.nllf(point) for point in points])

    def test_every_generation_is_calculated_together(self, calculator, batch_sizes):
        fitter, _ = make_fitter(calculator, datasets=1)
        result = fitter.mcmc_sample(samples=60, burn=2, thin=1, population=5)
        assert result['draws'].shape[1] == 2
        assert max(batch_sizes) == 10  # 5 chains for each of 2 parameters
        batch_sizes.clear()
        fitter.sampler.extend(additional_samples=20, thin=1)
        assert batch_sizes

    def test_populations_that_proved_too_small_are_not_tried_again(self, calculator, monkeypatch):
        fitter, _ = make_fitter(calculator, datasets=1)
        asked = []
        monkeypatch.setattr(WRAPPERS[calculator], '_worth_batching', lambda self, jobs: bool(asked.append(len(jobs))))
        fitter.mcmc_sample(samples=40, burn=2, thin=1, population=5)
        assert asked == [10]

    def test_it_can_be_switched_off(self, calculator, batch_sizes):
        fitter, _ = make_fitter(calculator)
        fitter.mcmc_sample(samples=20, burn=1, thin=1, population=5, parallel=False)
        fitter.sampler.extend(additional_samples=10, thin=1)
        assert not batch_sizes


@pytest.mark.parametrize('minimizer', [Minimizers.Bumps_lm, Minimizers.LMFit_leastsq])
@pytest.mark.parametrize('calculator', WRAPPERS)
class TestSimultaneousFit:
    def run(self, calculator, minimizer, **kwargs):
        fitter, pars = make_fitter(calculator, minimizer, **kwargs)
        prepared = fitter.prepare()
        results = prepared.execute()
        return [p.value for p in pars], [p.error for p in pars], results

    def test_same_result_as_one_dataset_after_another(self, calculator, minimizer, batch_sizes, monkeypatch):
        values, errors, results = self.run(calculator, minimizer)
        assert batch_sizes and set(batch_sizes) == {2}
        batch_sizes.clear()
        for wrapper in WRAPPERS.values():
            monkeypatch.setattr(wrapper, '_worth_batching', lambda self, jobs: False)
        expected_values, expected_errors, expected = self.run(calculator, minimizer)
        assert not batch_sizes
        assert values == expected_values and errors == expected_errors
        for result, reference in zip(results, expected):
            np.testing.assert_array_equal(result.y_calc, reference.y_calc)
            assert result.n_evaluations == reference.n_evaluations

    def test_a_fit_that_gains_nothing_stops_trying(self, calculator, minimizer, monkeypatch):
        asked = []
        for wrapper in WRAPPERS.values():
            monkeypatch.setattr(wrapper, '_worth_batching', lambda self, jobs: bool(asked.append(len(jobs))))
        self.run(calculator, minimizer)
        assert asked == [2]


def test_datagroup_sampling_is_batched_too(batch_sizes):
    fitter, _ = make_fitter('refnx', datasets=1)
    data = fitter.fit_datasets[0]
    group = sc.DataGroup(
        coords={'Qz_0': sc.array(dims=['Qz_0'], values=data.x)},
        data={'R_0': sc.array(dims=['Qz_0'], values=data.y, variances=data.ye)},
    )
    fitter.mcmc_sample(group, samples=20, burn=1, thin=1, population=5)
    assert batch_sizes
