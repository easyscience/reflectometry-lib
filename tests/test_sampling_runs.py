# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Sampling runs through the real BUMPS DREAM: seeds, extensions, stops and what they leave behind."""

import math
import threading
from unittest.mock import patch

import numpy as np
import pytest
from bumps.dream.state import MCMCDraw
from easyscience import Minimizers
from easyscience import global_object

from easyreflectometry import constrain_equal
from easyreflectometry import fitting
from easyreflectometry import unconstrain
from easyreflectometry.analysis.chain import ChainSelection
from easyreflectometry.calculators import CalculatorFactory
from easyreflectometry.data import DataSet1D
from easyreflectometry.data import PolarizedDataSet
from easyreflectometry.fitting import MultiFitter
from easyreflectometry.model import Model
from easyreflectometry.model import PercentageFwhm
from easyreflectometry.model import Pointwise
from easyreflectometry.project import Project
from easyreflectometry.sample import Layer
from easyreflectometry.sample import Material
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import Sample

Q = np.linspace(0.01, 0.3, 40)
N_CHAINS = 10


@pytest.fixture(autouse=True)
def clear_registry():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


def _fitter(n_models=1):
    """A fitter with one dataset per model; thickness and scale of the first model are free."""
    interface = CalculatorFactory()
    datasets = []
    for index in range(n_models):
        model = Model(
            Sample(
                Multilayer(Layer(Material(0.0, 0.0, 'Air'), 0.0, 0.0, 'Air')),
                Multilayer(Layer(Material(4.0, 0.0, 'Film'), 100.0, 3.0, 'Film')),
                Multilayer(Layer(Material(3.0, 0.0, 'Under'), 30.0, 3.0, 'Under')),
                Multilayer(Layer(Material(2.07, 0.0, 'Si'), 0.0, 3.0, 'Si')),
            ),
            resolution_function=PercentageFwhm(5),
            name=f'model {index}',
            interface=interface,
        )
        for parameter in model.get_all_parameters():
            if parameter.independent:
                parameter.fixed = True
        curve = interface.fit_func(Q, model.unique_name)
        y = curve * (1 + 0.05 * np.random.default_rng(index).normal(size=len(Q)))
        datasets.append(DataSet1D(name=f'data {index}', x=Q, y=y, ye=(0.05 * curve) ** 2, model=model))
    first = datasets[0].model
    for parameter, low, high in ((_film(first).thickness, 50, 200), (first.scale, 0.5, 1.5)):
        parameter.fixed = False
        parameter.min, parameter.max = low, high
    fitter = MultiFitter.for_experiments(datasets)
    fitter.switch_minimizer(Minimizers.Bumps)
    return fitter


def _film(model):
    return model.sample[1].layers[0]


def _run(fitter, **kwargs):
    return fitter.mcmc_sample(**{'samples': 500, 'burn': 20, 'population': 5, 'seed': 1, **kwargs})


def _after(n_calls):
    """An abort test that asks to stop at its call number ``n_calls``."""
    calls = iter(range(n_calls - 1))
    return lambda: next(calls, None) is None


class TestSeed:
    def test_same_seed_same_draws(self):
        first, second, other = (_run(_fitter(), seed=seed)['draws'] for seed in (7, 7, 8))
        np.testing.assert_array_equal(first, second)
        assert first.shape != other.shape or not np.allclose(first, other)

    def test_same_seed_same_draws_in_a_thread(self):
        results = {}
        thread = threading.Thread(target=lambda fitter: results.update(_run(fitter)), args=(_fitter(),))
        thread.start()
        thread.join()
        np.testing.assert_array_equal(results['draws'], _run(_fitter())['draws'])

    def test_a_generated_seed_reproduces_the_run(self):
        first = _run(_fitter(), seed=None)
        assert isinstance(first['seed'], int) and 0 <= first['seed'] < 2**31
        np.testing.assert_array_equal(first['draws'], _run(_fitter(), seed=first['seed'])['draws'])


def test_numpy_state_is_restored_when_seeding_fails():
    before = np.random.get_state()

    def broken():
        raise RuntimeError('no numba')

    with patch.object(fitting, '_numba_seeder', broken), pytest.raises(RuntimeError, match='no numba'):
        with fitting._seeded(5):
            pass
    after = np.random.get_state()
    np.testing.assert_array_equal(after[1], before[1])
    assert after[2:] == before[2:]


def test_values_and_numpy_state_are_restored():
    fitter = _fitter()
    model = fitter.fit_datasets[0].model
    model.scale.error = 0.25

    def observed():
        return _film(model).thickness.value, model.scale.value, model.scale.error, tuple(np.random.get_state()[1])

    before = observed()
    _run(fitter)
    assert observed() == before
    fitter.mcmc_extend(100)
    assert observed() == before
    _run(fitter, abort_test=_after(5))
    assert observed() == before

    seen = []

    def failing(payload):
        seen.append(model.scale.value)
        if len(seen) == 10:
            raise RuntimeError('broken callback')

    with pytest.raises(RuntimeError, match='broken callback'):
        _run(fitter, progress_callback=failing)
    assert len(set(seen)) > 1  # the run had moved the parameters
    assert observed() == before

    fitter.mcmc_extend(100, abort_test=_after(2))
    assert observed() == before
    seen.clear()
    with pytest.raises(RuntimeError, match='broken callback'):
        fitter.mcmc_extend(300, progress_callback=failing)
    assert len(set(seen)) > 1
    assert observed() == before


def test_progress_totals():
    fitter = _fitter()
    seen = []
    _run(fitter, progress_callback=lambda payload: seen.append((payload['iteration'], payload['total_steps'])))
    assert seen[-1][1] == 20 + 500 // N_CHAINS
    assert abs(seen[-1][0] - seen[-1][1]) <= 10

    for samples, stop in ((300, None), (300, _after(4)), (75, None)):
        seen.clear()
        fitter.mcmc_extend(
            samples,
            abort_test=stop,
            progress_callback=lambda payload: seen.append((payload['iteration'], payload['total_steps'])),
        )
        steps = math.ceil(samples / N_CHAINS)
        assert [iteration for iteration, _ in seen] == list(range(1, 1 + (4 if stop else steps)))
        assert {total for _, total in seen} == {steps}


@pytest.mark.parametrize('thin', [1, 2, 3, 50])
def test_extend_keeps_prefix_thinning_and_discard(thin):
    """Rows, log probabilities and generation numbers, against a recording of every generation run."""
    recorded = []
    original = MCMCDraw._generation

    def record(self, *args, **kwargs):
        points, logp = (kwargs[name] if name in kwargs else args[i] for i, name in ((1, 'x'), (2, 'logp')))
        recorded.append((np.array(points), np.array(logp)))
        return original(self, *args, **kwargs)

    with patch.object(MCMCDraw, '_generation', record):
        fitter = _fitter()
        _run(fitter, thin=thin)
        n_stored = len(fitter.stored_chain().generations)
        fitter.select_posterior(ChainSelection(discard=n_stored // 3))
        # 500 samples stopped after 9 generations, then 10 samples, lost 9 rows with the core's own arithmetic.
        for samples, stop in ((500, 9), (10, None), (70, 1), (250, None), (30, 2), (130, None)):
            before = fitter.stored_chain()
            generations_run = len(recorded)
            fitter.mcmc_extend(samples, seed=3, abort_test=_after(stop) if stop else None)
            after = fitter.stored_chain()

            expected = math.ceil(samples / N_CHAINS)
            assert len(recorded) - generations_run == (min(stop, expected) if stop else expected)
            n_before = len(before.generations)
            np.testing.assert_array_equal(after.chains[:, :n_before], before.chains)
            np.testing.assert_array_equal(after.generations[:n_before], before.generations)
            logp = after.logp.reshape(len(after.generations), N_CHAINS)
            for row, generation in enumerate(after.generations):
                np.testing.assert_array_equal(after.chains[:, row], recorded[generation - 1][0])
                np.testing.assert_array_equal(logp[row], recorded[generation - 1][1])
            assert fitter.select_posterior().selection.discard == n_stored // 3
            assert int(fitter.sampler.state.thinning) == thin


def test_an_automatic_discard_is_read_again():
    fitter = _fitter()
    _run(fitter)
    fitter.mcmc_extend(1000)
    posterior = fitter.select_posterior()
    state = fitter.sampler.state
    assert posterior.selection.discard == posterior.auto_discard == int((1 - state.portion) * len(state.chains()[1]))
    np.testing.assert_array_equal(posterior.draws, state.draw().points)


def _cheap_curve(item, resolution_function=None):
    """A stand-in for the calculators, quick and the same on every platform."""

    def evaluate(q):
        change = _film(item.model).thickness.value - 100
        return item.model.scale.value * item.y * (1 + 0.001 * change * np.sin(q * 50))

    return evaluate


@pytest.mark.parametrize('samples, burn, thin', [(10, 30, 1), (200, 50, 3), (500, 20, 1)])
def test_an_automatic_discard_covers_the_burn_in(samples, burn, thin):
    with patch.object(MultiFitter, '_bind', staticmethod(_cheap_curve)):
        fitter = _fitter()
        posterior = _run(fitter, samples=samples, burn=burn, thin=thin)['posterior']
        assert posterior.generations[0] > burn
        assert posterior.selection.discard == posterior.auto_discard
        assert fitter.mcmc_extend(100)['posterior'].generations[0] > burn
        # The stored burn-in can still be looked at.
        assert fitter.select_posterior(ChainSelection(discard=0)).generations[0] == fitter.stored_chain().generations[0]


@pytest.mark.parametrize('settings', [{'thin': 100}, {'samples': 500, 'burn': 0, 'thin': 100}])
def test_a_thinning_that_stores_nothing_after_the_burn_in_is_refused(settings):
    fitter = _fitter()
    with pytest.raises(ValueError, match='Reduce Thinning or increase Samples'):
        _run(fitter, **settings)
    assert fitter.sampler is None


def test_a_run_stopped_during_burn_in():
    with patch.object(MultiFitter, '_bind', staticmethod(_cheap_curve)):
        fitter = _fitter()
        result = _run(fitter, burn=200, abort_test=_after(15))
        assert result['stopped'] and len(result['draws'])
        assert 'stopped during burn-in' in fitter.sample_run().diagnostics['messages'][0]

        burn_in = fitter.stored_chain().generations[-1]
        assert fitter.mcmc_extend(300)['posterior'].generations[0] > burn_in
        assert not any('stopped during burn-in' in text for text in fitter.sample_run().diagnostics['messages'])


def test_the_trim_does_not_depend_on_the_requested_length():
    """The same draws give the same posterior, however many more had been asked for."""
    results = []
    with patch.object(MultiFitter, '_bind', staticmethod(_cheap_curve)):
        for requested in (100, 20_000):
            fitter = _fitter()
            _run(fitter, samples=5000, burn=500, seed=3)
            posterior = fitter.mcmc_extend(requested, seed=5, abort_test=_after(5))['posterior']
            results.append((fitter.stored_chain(), posterior))
    (stored, first), (other_stored, second) = results
    np.testing.assert_array_equal(stored.chains, other_stored.chains)
    np.testing.assert_array_equal(first.draws, second.draws)
    assert (first.auto_discard, first.burn_detected, first.dropped_chains) == (
        second.auto_discard,
        second.burn_detected,
        second.dropped_chains,
    )


@pytest.mark.parametrize('thin', [10, 3])
def test_outliers_replaced_during_a_thinned_run(thin):
    """BUMPS 1.1.0 indexes its thinned history with the unthinned index: an IndexError, or a wrong row."""
    recorded, replaced = [], []
    generation, replace = MCMCDraw._generation, MCMCDraw.remove_outliers

    def record(self, *args, **kwargs):
        points = kwargs['x'] if 'x' in kwargs else args[1]
        recorded.append(np.array(points))
        return generation(self, *args, **kwargs)

    def outlier(self, x, logp, test='IQR'):
        with patch('bumps.dream.state.identify_outliers', lambda *_: np.array([2])):
            replaced.append(replace(self, x, logp, test))
        return replaced[-1]

    with (
        patch.object(MultiFitter, '_bind', staticmethod(_cheap_curve)),
        patch.object(MCMCDraw, '_generation', record),
        patch.object(MCMCDraw, 'remove_outliers', outlier),
    ):
        fitter = _fitter()
        _run(fitter, samples=100, burn=60, thin=thin)
    assert replaced
    stored = fitter.stored_chain()
    for row, number in enumerate(stored.generations):
        np.testing.assert_array_equal(stored.chains[:, row], recorded[number - 1])


@pytest.mark.parametrize(
    'samples, seed, message',
    [
        (0, None, 'additional_samples'),
        (1.5, None, 'additional_samples'),
        (True, None, 'additional_samples'),
        (10, 2**31, 'seed'),
        (10, True, 'seed'),
        (10, -1, 'seed'),
    ],
)
def test_invalid_extensions_are_refused(samples, seed, message):
    fitter = _fitter()
    with patch.object(MultiFitter, '_bind', staticmethod(_cheap_curve)):
        _run(fitter, samples=100)
        n_stored = len(fitter.stored_chain().generations)
        with pytest.raises(ValueError, match=message):
            fitter.mcmc_extend(samples, seed=seed)
    assert len(fitter.stored_chain().generations) == n_stored
    assert fitter.sample_run().extensions == ()


def test_an_invalid_selection_leaves_the_current_one():
    fitter = _fitter()
    with pytest.raises(RuntimeError, match='run mcmc_sample'):
        fitter.select_posterior()
    _run(fitter)
    fitter.select_posterior(ChainSelection(discard=7))
    with pytest.raises(ValueError):
        fitter.select_posterior(ChainSelection(discard=10**6))
    assert fitter.select_posterior().selection.discard == 7


def _swap_layers(fitter):
    fitter.fit_datasets[0].model.sample.move_down(1)


def _add_layer(fitter):
    fitter.fit_datasets[0].model.add_assemblies(Multilayer(Layer(Material(1.0, 0.0, 'New'), 5.0, 1.0, 'New')))


def _set(path, value):
    def edit(fitter):
        model = fitter.fit_datasets[0].model
        parameter = {'thickness': _film(model).thickness, 'roughness': _film(model).roughness}[path[0]]
        setattr(parameter, path[1], value)

    return edit


def _tie(fitter):
    model = fitter.fit_datasets[0].model
    model.sample[2].layers[0].roughness.make_dependent_on('other', {'other': _film(model).roughness})


@pytest.mark.parametrize(
    'edit, message',
    [
        (_set(('roughness', 'fixed'), False), 'The free parameters changed'),
        (_set(('thickness', 'fixed'), True), 'The free parameters changed'),
        (_set(('thickness', 'max'), 150), 'hickness.* changed'),
        (_set(('roughness', 'value'), 5.0), 'oughness.* changed'),
        (_add_layer, 'structure or a constraint'),
        (_swap_layers, 'structure or a constraint'),
        (_tie, 'structure or a constraint'),
        (lambda fitter: fitter.fit_datasets[0].model.interface.switch('refl1d'), 'calculation engine'),
        (lambda fitter: setattr(fitter.fit_datasets[0], 'model', fitter.fit_datasets[1].model), "dataset's model"),
        (lambda fitter: setattr(fitter.fit_datasets[0], 'resolution_function', PercentageFwhm(1)), 'resolution'),
    ],
)
def test_extend_is_refused_after_a_model_edit(edit, message):
    fitter = _fitter(n_models=2)
    assert fitter.extend_blocker() == 'No chain to extend.'
    _run(fitter, samples=100)
    assert fitter.extend_blocker() == ''
    _film(fitter.fit_datasets[0].model).thickness.value = 111  # a sampled value may change
    assert fitter.extend_blocker() == ''

    edit(fitter)
    assert fitter.extend_blocker().endswith('since the chain was sampled.')
    with pytest.raises(ValueError, match=message):
        fitter.mcmc_extend(100)


def test_a_constraint_tied_to_another_parameter_counts():
    """`constrain_equal` writes the same expression whatever the parameter follows."""
    fitter = _fitter()
    model = fitter.fit_datasets[0].model
    dependent, other = model.sample[2].layers[0].roughness, model.sample[3].layers[0].roughness
    other.value = 9.0
    constrain_equal(dependent, _film(model).roughness)
    _run(fitter, samples=100)
    assert fitter.extend_blocker() == ''
    unconstrain(dependent)
    constrain_equal(dependent, other)
    assert 'structure or a constraint' in fitter.extend_blocker()


def test_a_sampled_parameter_others_follow_may_move():
    fitter = _fitter()
    model = fitter.fit_datasets[0].model
    constrain_equal(model.sample[2].layers[0].thickness, _film(model).thickness)
    _run(fitter, samples=100)
    _film(model).thickness.value = 111
    assert fitter.extend_blocker() == ''


def _pointwise(width):
    return [Q, np.ones_like(Q), (Q * width) ** 2]


@pytest.mark.parametrize('of_the_model', [False, True])
def test_a_resolution_edited_in_place_counts(of_the_model):
    fitter = _fitter()
    dataset = fitter.fit_datasets[0]
    owner = dataset.model if of_the_model else dataset
    owner.resolution_function = Pointwise(_pointwise(0.003))
    _run(fitter, samples=100)
    assert fitter.extend_blocker() == ''
    owner.resolution_function.q_data_points = _pointwise(0.05)
    assert 'resolution changed' in fitter.extend_blocker()


def test_data_edited_in_place_counts_and_leaves_the_bands():
    fitter = _fitter()
    dataset = fitter.fit_datasets[0]
    dataset.x, dataset.y = Q.copy(), np.array(dataset.y)
    _run(fitter, samples=100)
    (before,) = fitter.predictive_reflectivity(n_draws=4)
    dataset.x[0] = 0.008
    (after,) = fitter.predictive_reflectivity(n_draws=4)
    np.testing.assert_array_equal(after.x, Q)
    np.testing.assert_array_equal(after.samples, before.samples)
    assert "dataset's data changed" in fitter.extend_blocker()

    after.x[:] = 0  # the caller's own copy
    np.testing.assert_array_equal(fitter.predictive_reflectivity(n_draws=4)[0].x, Q)


def test_a_fixed_parameter_outside_the_sampled_models_counts():
    fitter = _fitter(n_models=2)
    first, second = (dataset.model for dataset in fitter.fit_datasets)
    _film(first).roughness.make_dependent_on('other', {'other': _film(second).roughness})
    alone = MultiFitter.for_experiments(fitter.fit_datasets[:1])
    alone.switch_minimizer(Minimizers.Bumps)
    _run(alone, samples=100)
    assert alone.extend_blocker() == ''
    _film(second).roughness.value = 6.0
    assert 'oughness' in alone.extend_blocker()


def test_constraints_apply_on_extend():
    fitter = _fitter()
    thickness = _film(fitter.fit_datasets[0].model).thickness
    evaluated = []

    class BelowHundred:
        def __float__(self):
            evaluated.append(thickness.value)
            return 0.0

    _run(fitter, samples=100, constraints_factory=lambda parameters: [BelowHundred()])
    evaluated.clear()
    fitter.mcmc_extend(100)
    assert evaluated


def test_stopped_runs_are_flagged():
    fitter = _fitter()
    assert _run(fitter)['stopped'] is False
    n_stored = len(fitter.stored_chain().generations)
    assert fitter.mcmc_extend(300, abort_test=_after(5))['stopped'] is True
    assert len(fitter.stored_chain().generations) == n_stored + 5
    assert fitter.mcmc_extend(20)['stopped'] is False
    assert _run(_fitter(), abort_test=_after(5))['stopped'] is True


def test_sample_run_describes_the_current_view():
    fitter = _fitter()
    result = _run(fitter, samples=2000)
    first = fitter.sample_run(0.5)
    assert first.status == 'completed' and first.discard_is_automatic
    assert first.settings['seed'] == 1 and first.settings['samples'] == 2000
    assert (first.n_parameters, first.n_chains, first.n_draws) == (2, N_CHAINS, len(result['draws']))
    for column, entry in zip(result['draws'].T, first.parameters):
        assert entry['median'] == pytest.approx(np.median(column))
        assert (entry['lower'], entry['upper']) == pytest.approx(tuple(np.percentile(column, [25, 75])))
    assert [entry['name'] for entry in first.diagnostics['parameters']] == result['param_names']

    fitter.mcmc_extend(100, seed=4)
    fitter.mcmc_extend(300, seed=5, abort_test=_after(3))
    fitter.select_posterior(ChainSelection(discard=30, thin=2, outliers='none'))
    second = fitter.sample_run()
    assert second.status == 'cancelled'
    assert second.extensions == (
        {'requested': 100, 'generations': 10, 'seed': 4, 'stopped': False},
        {'requested': 300, 'generations': 3, 'seed': 5, 'stopped': True},
    )
    assert second.generations_run == first.generations_run + 13
    assert (second.discard, second.discard_is_automatic, second.view_thin, second.outliers) == (30, False, 2, 'none')
    assert second.settings == first.settings
    assert fitter.sample_run().completed_at == second.completed_at


def test_record_sample_and_its_lifecycle():
    """What the project keeps of a sampling run: names, keys, and when it is forgotten."""
    project = Project()
    project.default_model()
    model = project.models[0]
    for parameter in model.get_all_parameters():
        if parameter.independent:
            parameter.fixed = True
    model.scale.fixed = False
    model.scale.min, model.scale.max = 0.5, 1.5
    curve = project.model_data_for_model_at_index(0, q_range=Q).y

    def dataset(name):
        return DataSet1D(name=name, x=Q, y=curve, ye=(0.05 * curve) ** 2, model=model, auto_background=False)

    polarized = PolarizedDataSet(name='polarized', channels={'pp': dataset('up'), 'mm': dataset('down')}, model=model)
    project.experiments = {0: dataset('left out'), 1: dataset('plain'), 2: polarized}
    project.minimizer = Minimizers.Bumps_simplex
    fitter = project.prepare_sample([project.experiments[1], polarized])
    with patch.object(MultiFitter, '_bind', staticmethod(lambda item, resolution=None: lambda x: curve * model.scale.value)):
        fitter.mcmc_sample(samples=100, burn=10, seed=1)
    assert project.last_sample is None

    project.fit_settings.credible_level = 0.5
    run = project.record_sample(fitter)
    assert project.last_sample is run
    assert run.credible_level == 0.5
    assert run.inputs == ((1, 'plain', None), (2, 'polarized', 'pp'), (2, 'polarized', 'mm'))

    project.remove_experiment(1)
    assert project.last_sample.inputs == ((None, 'plain', None), (1, 'polarized', 'pp'), (1, 'polarized', 'mm'))
    assert project.record_sample(fitter).inputs[0] == (None, 'plain', None)

    content = project.as_dict()
    assert 'last_sample' not in content
    project.clear_last_sample()
    assert project.last_sample is None
    project.record_sample(fitter)
    global_object.registry.clear()
    project.from_dict(content)
    assert project.last_sample is None
