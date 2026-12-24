# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""The refnx wrapper reads the model on every evaluation.

Agreement with independent reference data is in
``tests/calculators/test_validation_suite.py``, agreement with the old storage
wrapper in ``tests/calculators/test_calculator_baselines.py``.
"""

import gc
import os

import numpy as np
import pytest
from easyscience import global_object
from numpy.testing import assert_allclose
from numpy.testing import assert_almost_equal
from numpy.testing import assert_array_equal
from refnx import reflect
from refnx.reflect import reflect_model

from easyreflectometry.calculators.refnx import wrapper as refnx_wrapper
from easyreflectometry.calculators.refnx.wrapper import RefnxWrapper
from easyreflectometry.model import LinearSpline
from easyreflectometry.model import Model
from easyreflectometry.model import PercentageFwhm
from easyreflectometry.model import Pointwise
from easyreflectometry.model.resolution_functions import SIGMA_TO_FWHM
from easyreflectometry.sample import Layer
from easyreflectometry.sample import Material
from easyreflectometry.sample import MaterialMixture
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import RepeatingMultilayer
from easyreflectometry.sample import Sample

Q = np.linspace(0.001, 0.3, 25)


@pytest.fixture(autouse=True)
def clear():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


def build_model(repetitions: float = 1.0, scale: float = 1.0, background: float = 0.0) -> Model:
    """Ambient | (film, ambient) x repetitions | substrate."""
    ambient_layer = Layer(Material(0.0, 0.0, 'Ambient'), 0.0, 0.0, 'AmbientLayer')
    film_layer = Layer(Material(2.0, 0.0, 'Film'), 10.0, 1.0, 'FilmLayer')
    substrate_layer = Layer(Material(4.0, 0.0, 'Substrate'), 0.0, 1.0, 'SubstrateLayer')
    sample = Sample(
        Multilayer(ambient_layer, 'Fronting'),
        RepeatingMultilayer([film_layer, ambient_layer], repetitions, 'Stack'),
        Multilayer(substrate_layer, 'Backing'),
    )
    return Model(sample, scale, background, name='Model')


def wrapper_for(*models: Model) -> RefnxWrapper:
    wrapper = RefnxWrapper()
    for model in models:
        wrapper.register_model(model)
    return wrapper


class TestReferenceModels:
    def test_three_layer_reflectivity(self):
        # Given, the model the storage-based calculator tests pinned
        model = build_model()
        wrapper = wrapper_for(model)
        wrapper.set_resolution_function(PercentageFwhm(5.0))

        # When/Then
        expected = [
            9.99956517e-01,
            2.16286891e-03,
            1.14086254e-04,
            1.93031759e-05,
            4.94188894e-06,
            1.54191953e-06,
            5.45592112e-07,
            2.26619392e-07,
            1.26726993e-07,
            1.01842852e-07,
        ]
        assert_almost_equal(wrapper.calculate(np.linspace(0.001, 0.3, 10), model.unique_name), expected, decimal=6)

    def test_sld_profile_ends(self):
        model = build_model()
        z, sld = wrapper_for(model).sld_profile(model.unique_name)
        assert_almost_equal(sld[0], 0)
        assert_almost_equal(sld[-1], 4)

    def test_scale_and_background_are_taken_from_the_model(self):
        plain = build_model()
        scaled = build_model(scale=2.0, background=1e-3)
        assert_allclose(wrapper_for(scaled).calculate(Q), 2.0 * wrapper_for(plain).calculate(Q) + 1e-3)

    def test_material_mixture_gives_its_mixed_sld(self):
        mixture = MaterialMixture(Material(2.0, 0.0), Material(6.0, 0.0), fraction=0.25)
        sample = Sample(
            Multilayer(Layer(Material(0.0, 0.0, 'Ambient'), 0.0, 0.0, 'AmbientLayer')),
            Multilayer(Layer(mixture, 0.0, 1.0, 'MixtureLayer')),
        )
        structure = RefnxWrapper._build_structure(Model(sample, 1.0, 0.0))
        assert_almost_equal(structure.components[-1].sld.real.value, 3.0)


class TestStructureTraversal:
    def test_layer_and_assembly_order_is_preserved(self):
        model = build_model()
        names = [component.name for component in RefnxWrapper._build_structure(model).components]
        assert names == [
            model.sample[0].layers[0].unique_name,
            model.sample[1].layers[0].unique_name,
            model.sample[1].layers[1].unique_name,
            model.sample[2].layers[0].unique_name,
        ]

    def test_single_repetition_assemblies_are_flattened(self):
        structure = RefnxWrapper._build_structure(build_model(repetitions=1.0))
        assert all(isinstance(component, reflect.Slab) for component in structure.components)

    def test_repeated_assemblies_become_a_stack(self):
        model = build_model(repetitions=5.0)
        stacks = [c for c in RefnxWrapper._build_structure(model).components if isinstance(c, reflect.Stack)]
        assert len(stacks) == 1
        assert stacks[0].name == model.sample[1].unique_name
        assert stacks[0].repeats.value == 5.0
        assert len(stacks[0].components) == 2

    def test_values_are_read_at_evaluation_time(self):
        model = build_model()
        wrapper = wrapper_for(model)
        before = wrapper.calculate(Q)

        # A change on the model only, with no call into the calculator
        model.sample[1].layers[0].thickness.value = 55.0

        assert not np.array_equal(before, wrapper.calculate(Q))
        assert RefnxWrapper._build_structure(model).components[1].thick.value == 55.0

    def test_structural_edits_need_no_mirroring(self):
        model = build_model()
        model.sample[1].add_layer(Layer(Material(3.0, 0.0, 'Extra'), 20.0, 1.0, 'ExtraLayer'))
        assert len(RefnxWrapper._build_structure(model).components) == 5

    def test_an_evaluation_leaves_the_model_untouched(self):
        model = build_model(repetitions=3.0)
        before = [(p.value, p.error, p.min, p.max, p.fixed, p.independent) for p in model.get_all_parameters()]
        wrapper = wrapper_for(model)
        wrapper.calculate(Q)
        wrapper.sld_profile()
        assert [(p.value, p.error, p.min, p.max, p.fixed, p.independent) for p in model.get_all_parameters()] == before


class TestMembership:
    def test_models_are_registered_by_unique_name(self):
        first, second = build_model(), build_model()
        assert wrapper_for(first, second).models == {first.unique_name: first, second.unique_name: second}

    def test_the_sole_model_is_the_default(self):
        model = build_model()
        wrapper = wrapper_for(model)
        assert_array_equal(wrapper.calculate(Q), wrapper.calculate(Q, model.unique_name))

    def test_several_models_require_a_model_id(self):
        first, second = build_model(), build_model()
        with pytest.raises(ValueError, match='pass `model_id`'):
            wrapper_for(first, second).calculate(Q)

    def test_each_model_is_evaluated_from_its_own_structure(self):
        thin, thick = build_model(), build_model()
        thick.sample[1].layers[0].thickness.value = 100.0
        wrapper = wrapper_for(thin, thick)
        assert not np.array_equal(wrapper.calculate(Q, thin.unique_name), wrapper.calculate(Q, thick.unique_name))
        assert_array_equal(wrapper.calculate(Q, thin.unique_name), wrapper_for(thin).calculate(Q))

    def test_no_model_attached_raises(self):
        with pytest.raises(ValueError, match='No model is attached'):
            RefnxWrapper().calculate(Q)

    def test_unknown_model_id_raises(self):
        model = build_model()
        with pytest.raises(ValueError, match='No model with unique name'):
            wrapper_for(model).calculate(Q, 'not_a_model')

    def test_discard_and_reset(self):
        first, second = build_model(), build_model()
        wrapper = wrapper_for(first, second)
        wrapper.discard_model(first.unique_name)
        assert list(wrapper.models) == [second.unique_name]
        wrapper.reset_storage()
        assert wrapper.models == {}

    def test_registering_again_keeps_the_resolution(self):
        model = build_model()
        wrapper = wrapper_for(model)
        resolution = PercentageFwhm(3.0)
        wrapper.set_resolution_function(resolution, model.unique_name)
        wrapper.register_model(model)
        assert wrapper.resolution_function_for(model.unique_name) is resolution

    def test_a_dead_model_takes_its_entry_and_resolution_with_it(self):
        wrapper = RefnxWrapper()
        for _ in range(3):
            model = build_model()
            wrapper.register_model(model)
            wrapper.set_resolution_function(PercentageFwhm(3.0), model.unique_name)
            name = model.unique_name
            del model
            gc.collect()
            assert wrapper.models == {}
            assert wrapper._models == {}
            assert isinstance(wrapper.resolution_function_for(name), PercentageFwhm)
            assert wrapper.resolution_function_for(name).constant == PercentageFwhm().constant

    def test_a_recycled_name_keeps_the_new_models_entry(self):
        wrapper = RefnxWrapper()
        dead = build_model()
        name = dead.unique_name
        wrapper.register_model(dead)
        global_object.registry.discard(name)
        reborn = Model(name='reborn', unique_name=name)
        wrapper.register_model(reborn)
        del dead
        gc.collect()
        assert wrapper.models == {name: reborn}


class TestResolution:
    def test_precedence_dataset_then_model_then_default(self):
        model = build_model()
        wrapper = wrapper_for(model)
        default, own, dataset = PercentageFwhm(1.0), PercentageFwhm(4.0), PercentageFwhm(8.0)
        wrapper.set_resolution_function(default)
        assert wrapper._resolution_for(model.unique_name, None) is default
        wrapper.set_resolution_function(own, model.unique_name)
        assert wrapper._resolution_for(model.unique_name, None) is own
        assert wrapper._resolution_for(model.unique_name, dataset) is dataset

    def test_percentage_fwhm_is_passed_as_a_scalar(self, monkeypatch):
        assert _captured_x_err(monkeypatch, PercentageFwhm(5.0)) == 5.0

    @pytest.mark.parametrize(
        'resolution_function',
        [
            LinearSpline(np.array([0.0, 0.15, 0.3]), np.array([0.0005, 0.002, 0.006])),
            Pointwise([Q, np.ones_like(Q), (0.01 * Q + 1e-4) ** 2]),
        ],
        ids=['spline', 'pointwise'],
    )
    def test_other_resolutions_are_pointwise_fwhm(self, monkeypatch, resolution_function):
        assert_allclose(_captured_x_err(monkeypatch, resolution_function), resolution_function.smearing(Q) * SIGMA_TO_FWHM)


def _captured_x_err(monkeypatch, resolution_function):
    captured = {}
    real_reflectivity = reflect_model.reflectivity

    def spy(*args, dq, **kwargs):
        captured['dq'] = dq
        return real_reflectivity(*args, dq=dq, **kwargs)

    monkeypatch.setattr(reflect_model, 'reflectivity', spy)
    model = build_model()
    wrapper_for(model).calculate(Q, resolution_function=resolution_function)
    return captured['dq']


def layer(sld: float, thickness: float = 20.0, isld: float = 0.0) -> Layer:
    return Layer(Material(sld, isld), thickness, 3.0)


def refnx_reference(model: Model, q, resolution_function) -> np.ndarray:
    """The curve of refnx's own model of the same structure.

    On one thread, as the wrapper runs curves this small: in some refnx builds the
    last digit depends on the thread count.
    """
    refl_model = reflect.ReflectModel(
        RefnxWrapper._build_structure(model),
        scale=model.scale.value,
        bkg=model.background.value,
        threads=1,
        dq_type='pointwise',
    )
    return refl_model(x=q, x_err=refnx_wrapper._x_err(resolution_function, q))


RESOLUTIONS = {
    'none': PercentageFwhm(0.0),
    'percentage': PercentageFwhm(5.0),
    'spline': LinearSpline(np.array([0.0, 0.15, 0.3]), np.array([0.0005, 0.002, 0.006])),
    'pointwise': Pointwise([Q, np.ones_like(Q), (0.01 * Q + 1e-4) ** 2]),
}


def _mixture_layer() -> Layer:
    return Layer(MaterialMixture(Material(2.0, 0.1), Material(6.0, 0.3), 0.25), 30.0, 2.0)


class TestAgainstRefnxModel:
    @pytest.mark.parametrize('resolution', RESOLUTIONS)
    @pytest.mark.parametrize(
        'film, scale, background',
        [
            (lambda: layer(4.0), 1.0, 0.0),
            (_mixture_layer, 1.0, 0.0),
            (lambda: layer(4.0, isld=0.5), 1.0, 0.0),
            (lambda: layer(4.0), 0.8, 1e-6),
        ],
        ids=['flat', 'mixture', 'absorbing', 'scaled'],
    )
    def test_reflectivity_equals_the_refnx_model(self, film, scale, background, resolution):
        sample = Sample(Multilayer(layer(0.0, 0.0)), Multilayer(film()), Multilayer(layer(2.0, 0.0)))
        model = Model(sample, scale, background)
        resolution_function = RESOLUTIONS[resolution]
        calculated = wrapper_for(model).calculate(Q, resolution_function=resolution_function)
        assert_array_equal(calculated, refnx_reference(model, Q, resolution_function))

    def test_reflectivity_equals_the_refnx_model_after_edits(self):
        model = build_model(repetitions=3.0)
        wrapper = wrapper_for(model)
        before = wrapper.calculate(Q)
        model.sample[1].add_layer(layer(3.0))
        model.sample[1].layers[0].thickness.value = 55.0
        after = wrapper.calculate(Q)
        assert not np.array_equal(before, after)
        assert_array_equal(after, refnx_reference(model, Q, PercentageFwhm()))

    @pytest.mark.parametrize('repetitions, copies', [(0, 1), (1, 1), (1.4, 1), (2.4, 2), (2.6, 3), (3, 3), (-3, 3)])
    def test_repetitions_are_rounded_like_a_refnx_stack(self, repetitions, copies):
        model = build_model()
        model.sample[1].repetitions.min = -10
        model.sample[1].repetitions.value = repetitions
        calculated = wrapper_for(model).calculate(Q)
        assert_array_equal(calculated, refnx_reference(model, Q, PercentageFwhm()))
        assert refnx_wrapper._slab_array(model).shape == (2 + 2 * copies, 4)

    def test_reflectivity_builds_no_refnx_objects(self, monkeypatch):
        def fail(*args, **kwargs):
            raise AssertionError('a refnx object was built')

        monkeypatch.setattr(reflect, 'ReflectModel', fail)
        monkeypatch.setattr(RefnxWrapper, '_build_structure', fail)
        model = build_model(repetitions=3.0)
        assert wrapper_for(model).calculate(Q).shape == Q.shape

    @pytest.mark.parametrize('q', [Q, Q.reshape(5, 5), list(Q), 0.05], ids=['1d', '2d', 'list', 'scalar'])
    def test_q_shapes_are_preserved(self, q):
        model = build_model()
        assert np.shape(wrapper_for(model).calculate(q)) == np.shape(q)


class TestMalformedSamples:
    @pytest.mark.parametrize('layers', [0, 1])
    def test_too_few_layers_raise(self, layers):
        sample = Sample(populate_if_none=False)
        for _ in range(layers):
            sample.add_assembly(Multilayer(layer(2.0)))
        model = Model(sample)
        with pytest.raises(ValueError, match='Layer parameters'):
            wrapper_for(model).calculate(Q)

    @pytest.mark.parametrize('position, repetitions', [('first', 2), ('last', 2), ('last', 1.4), ('sole', 2)])
    def test_a_repeated_fronting_or_backing_raises(self, position, repetitions):
        repeated = RepeatingMultilayer([layer(1.0), layer(2.0)], repetitions)
        plain = Multilayer(layer(4.0))
        assemblies = {'first': [repeated, plain], 'last': [plain, repeated], 'sole': [repeated]}[position]
        model = Model(Sample(*assemblies))
        with pytest.raises(ValueError, match='first and last assemblies'):
            wrapper_for(model).calculate(Q)


class TestThreadCount:
    @pytest.mark.parametrize(
        'slab_points, cores, threads',
        [
            (0, 20, 1),
            (720, 20, 1),
            (12_240, 20, 1),
            (15_999, 20, 1),
            (16_000, 20, 2),
            (24_000, 20, 2),
            (67_320, 20, 4),
            (240_000, 20, 7),
            (1_000_000, 20, 15),
            (240_000, None, 1),
            (240_000, 1, 1),
            (240_000, 4, 4),
        ],
    )
    def test_thread_count_follows_the_work(self, monkeypatch, slab_points, cores, threads):
        monkeypatch.setattr(os, 'cpu_count', lambda: cores)
        assert refnx_wrapper._threads_for(slab_points) == threads

    def test_the_kernel_gets_a_thread_count_for_the_array_it_is_handed(self, monkeypatch):
        calls = []
        real_kernel = reflect_model.kernel

        def spy(q, slabs, *args, threads, **kwargs):
            calls.append((np.size(q), threads))
            return real_kernel(q, slabs, *args, threads=1, **kwargs)

        monkeypatch.setattr(reflect_model, 'kernel', spy)
        monkeypatch.setattr(refnx_wrapper, 'THREAD_COST_IN_SLAB_POINTS', 1)
        monkeypatch.setattr(os, 'cpu_count', lambda: 1_000_000)
        model = build_model()  # 4 slabs
        wrapper = wrapper_for(model)

        def handed(points, resolution_function):
            calls.clear()
            wrapper.calculate(np.linspace(0.005, 0.3, points), resolution_function=resolution_function)
            ((size, threads),) = calls
            assert threads == refnx_wrapper._threads_for(size * 4) > 1
            return size

        assert handed(25, PercentageFwhm(0.0)) == 25
        assert handed(25, PercentageFwhm(5.0)) == handed(2000, PercentageFwhm(5.0))
        assert handed(25, RESOLUTIONS['spline']) == 25 * 17


class TestMagnetism:
    def test_magnetism_is_not_supported(self):
        with pytest.raises(NotImplementedError):
            RefnxWrapper().magnetism = True

    def test_without_magnetism_only_pp_exists(self):
        model = build_model()
        wrapper = wrapper_for(model)
        assert_array_equal(wrapper.calculate_channel(Q, None, 'pp'), wrapper.calculate(Q))
        with pytest.raises(ValueError, match='requires magnetism'):
            wrapper.calculate_channel(Q, None, 'mm')
