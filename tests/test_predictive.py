# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the posterior predictive curves and their bands."""

import warnings

import numpy as np
import pytest
from easyscience import Minimizers
from easyscience import global_object

from easyreflectometry.analysis.bayesian import PredictiveSamples
from easyreflectometry.analysis.bayesian import predictive_curves
from easyreflectometry.analysis.bayesian import predictive_magnetic_sld
from easyreflectometry.analysis.bayesian import predictive_reflectivity
from easyreflectometry.analysis.bayesian import predictive_sld
from easyreflectometry.analysis.bayesian import predictive_volume_fraction
from easyreflectometry.calculators import CalculatorFactory
from easyreflectometry.data import DataSet1D
from easyreflectometry.data import PolarizedDataSet
from easyreflectometry.fitting import MultiFitter
from easyreflectometry.model import Model
from easyreflectometry.model import PercentageFwhm
from easyreflectometry.sample import Layer
from easyreflectometry.sample import LayerMagnetism
from easyreflectometry.sample import Material
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import Sample
from easyreflectometry.sample import volume_fraction_profile

Q = np.linspace(0.01, 0.3, 40)


@pytest.fixture(autouse=True)
def clear_registry():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


def _model(interface=None, calculator='refnx', layers=None, name='model'):
    if interface is None:
        interface = CalculatorFactory()
        interface.switch(calculator)
    layers = layers or [Layer(Material(4.0, 0.0, 'Film'), 100.0, 3.0, 'Film')]
    model = Model(
        Sample(
            Multilayer(Layer(Material(0.0, 0.0, 'Air'), 0.0, 0.0, 'Air')),
            Multilayer(layers),
            Multilayer(Layer(Material(2.07, 0.0, 'Si'), 0.0, 3.0, 'Si')),
        ),
        resolution_function=PercentageFwhm(5),
        name=name,
        interface=interface,
    )
    for parameter in model.get_all_parameters():
        if parameter.independent:
            parameter.fixed = True
    return model


def _film(model):
    return model.sample[1].layers[0]


def test_subsample_and_restore():
    model = _model()
    parameters = [_film(model).thickness, model.scale]
    draws = np.column_stack([np.linspace(60, 160, 1000), np.linspace(0.8, 1.2, 1000)])
    state = np.random.get_state()[1].copy()

    def used(**kwargs):
        (thickness, both) = predictive_curves(
            draws, parameters, [lambda: parameters[0].value, lambda: tuple(p.value for p in parameters)], **kwargs
        )
        assert [pair[0] for pair in both] == thickness
        return thickness

    first = used(n_draws=50)
    assert len(set(first)) == 50
    assert first[0] < 80 and first[-1] > 140  # spread over the chain, not its end
    assert used(n_draws=50) == first and used(n_draws=50, seed=1) != first
    assert len(used(n_draws=5000)) == 1000
    np.testing.assert_array_equal(np.random.get_state()[1], state)
    assert (parameters[0].value, parameters[1].value) == (100.0, 1.0)

    def fail():
        raise RuntimeError('broken')

    with pytest.raises(RuntimeError, match='broken'):
        predictive_curves(draws, parameters, [fail])
    assert (parameters[0].value, parameters[1].value) == (100.0, 1.0)
    for kwargs, message in (
        ({'n_draws': 0}, 'n_draws'),
        ({'draws': draws[:0]}, 'no posterior'),
        ({'draws': draws[:, :1]}, '1 col'),
        ({'draws': draws[np.newaxis]}, 'shape'),
    ):
        with pytest.raises(ValueError, match=message):
            predictive_curves(**{'draws': draws, 'parameters': parameters, 'evaluators': [], **kwargs})


@pytest.mark.parametrize('calculator', ['refnx', 'refl1d'])
def test_sld_common_grid(calculator):
    model = _model(calculator=calculator)
    thickness = _film(model).thickness
    values = [70.0, 100.0, 150.0]
    own = []
    for value in values:
        thickness.value = value
        own.append([np.asarray(part) for part in model.interface.sld_profile(model.unique_name)])
    thickness.value = 100.0

    result = predictive_sld(np.array(values)[:, None], [thickness], model)

    assert result.x[0] == min(z[0] for z, _ in own) and result.x[-1] == max(z[-1] for z, _ in own)
    for samples, (z, sld) in zip(result.samples, own):
        np.testing.assert_allclose(samples, np.interp(result.x, z, sld))
    # Beyond the thinnest film's profile there is only substrate.
    np.testing.assert_allclose(result.samples[0][result.x > 120], 2.07, atol=1e-3)


def test_band_levels():
    samples = PredictiveSamples(x=np.arange(3), samples=np.random.default_rng(0).normal(size=(500, 3)))
    median, lower, upper = samples.band(0.95)
    _, inner_lower, inner_upper = samples.band(0.68)
    assert np.all((lower < inner_lower) & (inner_lower < median) & (median < inner_upper) & (inner_upper < upper))
    np.testing.assert_allclose([lower, upper], np.percentile(samples.samples, [2.5, 97.5], axis=0))
    for level in (0, 1.0, 95):
        with pytest.raises(ValueError, match='credible level'):
            samples.band(level)


def _sampled(datasets):
    fitter = MultiFitter.for_experiments(datasets)
    fitter.switch_minimizer(Minimizers.Bumps)
    fitter.mcmc_sample(samples=300, burn=10, population=10, seed=1)
    return fitter


def _dataset(name, model, resolution=None, curve=None):
    curve = model.interface.fit_func(Q, model.unique_name) if curve is None else curve
    return DataSet1D(name=name, x=Q, y=curve, ye=(0.05 * curve) ** 2, model=model, resolution_function=resolution)


def _free(parameter, low, high):
    parameter.fixed = False
    parameter.min, parameter.max = low, high


def test_fitter_bands_per_dataset_and_channel(monkeypatch):
    model = _model(
        calculator='refl1d',
        layers=[Layer(Material(4.0, 0.0, 'Film'), 100.0, 3.0, 'Film', magnetism=LayerMagnetism(rho_m=1.5, theta_m=270.0))],
    )
    _free(_film(model).thickness, 50, 200)
    interface = model.interface()
    channels = {
        channel: _dataset(channel, None, curve=interface.reflectivity_profile_channel(Q, model.unique_name, channel))
        for channel in ('pp', 'mm')
    }
    polarized = PolarizedDataSet(name='polarized', channels=channels, model=model)
    fitter = _sampled([polarized])

    bands = fitter.predictive_reflectivity(n_draws=5)

    assert [band.samples.shape for band in bands] == [(5, len(Q))] * 2
    for band, channel in zip(bands, ('pp', 'mm')):
        alone = predictive_reflectivity(
            fitter.select_posterior().draws, fitter.sampled_parameters(), model, Q, channel=channel, n_draws=5
        )
        np.testing.assert_allclose(band.samples, alone.samples)
    assert not np.allclose(bands[0].samples, bands[1].samples)

    original = MultiFitter._bind

    def bind(item, resolution_function=None):
        if item.label.endswith('mm'):
            return lambda x: 1 / 0
        return original(item, resolution_function)

    monkeypatch.setattr(MultiFitter, '_bind', staticmethod(bind))
    good, bad = fitter.predictive_reflectivity(n_draws=5)
    np.testing.assert_allclose(good.samples, bands[0].samples)
    assert bad is None


def test_bands_use_the_model_and_resolution_of_the_run():
    model = _model()
    _free(_film(model).thickness, 50, 200)
    sharp, broad = _dataset('sharp', model, PercentageFwhm(0.5)), _dataset('broad', model, PercentageFwhm(15))
    fitter = _sampled([sharp, broad])
    before = [band.samples for band in fitter.predictive_reflectivity(n_draws=3)]
    assert not np.allclose(*before)
    sharp.model = _model(interface=model.interface, name='other')
    assert fitter.sampled_models() == [model]
    for old, new in zip(before, fitter.predictive_reflectivity(n_draws=3)):
        np.testing.assert_allclose(old, new.samples)


def test_band_follows_a_root_of_another_model():
    leader = _model(name='leader')
    follower = _model(interface=leader.interface, name='follower')
    _free(_film(leader).thickness, 50, 200)
    _film(follower).thickness.make_dependent_on('other', {'other': _film(leader).thickness})
    fitter = _sampled([_dataset('data', follower)])

    assert fitter.sampled_parameters() == [_film(leader).thickness]
    (band,) = fitter.predictive_reflectivity()
    assert np.ptp(band.samples, axis=0).max() > 0
    assert (
        np.ptp(predictive_sld(fitter.select_posterior().draws, fitter.sampled_parameters(), follower).samples, axis=0).max() > 0
    )
    assert _film(leader).thickness.value == _film(follower).thickness.value == 100.0


def test_volume_fraction_sums_to_one():
    model = _model()
    draws = np.array([[70.0, 2.0], [100.0, 5.0], [150.0, 3.0]])
    result = predictive_volume_fraction(draws, [_film(model).thickness, _film(model).roughness], model)
    assert list(result) == volume_fraction_profile(model.sample).components
    np.testing.assert_allclose(sum(samples.samples for samples in result.values()), 1.0)
    assert np.ptp(next(iter(result.values())).samples, axis=0).max() > 0.1


def test_volume_fraction_keeps_the_chart_groups():
    """Two materials that look the same in the current profile stay one component when one SLD is sampled."""
    water, other_water = Material(6.0, 0.0, 'Water'), Material(6.0, 0.0, 'Water')
    model = _model(
        layers=[
            Layer(water, 50.0, 3.0, 'first'),
            Layer(Material(1.0, 0.0, 'Wall'), 20.0, 3.0, 'wall'),
            Layer(other_water, 50.0, 3.0, 'second'),
        ]
    )
    profile = volume_fraction_profile(model.sample)
    assert profile.members[water.unique_name] == (water.unique_name, other_water.unique_name)
    assert profile.grouped({'All': ['Water', 'Wall']}).members['All'] == (
        *profile.members[water.unique_name],
        *(name for key, names in profile.members.items() if profile.labels[key] == 'Wall' for name in names),
    )

    result = predictive_volume_fraction(np.array([[5.0], [7.0]]), [water.sld], model)

    assert list(result) == profile.components
    for samples in result[water.unique_name].samples:
        np.testing.assert_allclose(
            samples, np.interp(result[water.unique_name].x, profile.z, profile.fractions[water.unique_name])
        )


def test_volume_fraction_warnings_are_not_repeated():
    model = _model(layers=[Layer(Material(4.0, 0.0, 'Film'), 5.0, 1.0, 'Film')])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        predictive_volume_fraction(np.array([[20.0]]), [_film(model).roughness], model)


def test_magnetic_sld_keys():
    model = _model(
        calculator='refl1d',
        layers=[Layer(Material(4.0, 0.0, 'Film'), 100.0, 3.0, 'Film', magnetism=LayerMagnetism(rho_m=1.5, theta_m=270.0))],
    )
    result = predictive_magnetic_sld(np.array([[80.0], [120.0]]), [_film(model).thickness], model)
    assert set(result) == {'sld', 'rho_m'}
    np.testing.assert_array_equal(result['sld'].x, result['rho_m'].x)
    assert result['rho_m'].samples.max() == pytest.approx(1.5, rel=0.05)
    np.testing.assert_allclose(
        result['sld'].samples, predictive_sld(np.array([[80.0], [120.0]]), [_film(model).thickness], model).samples, atol=1e-6
    )
