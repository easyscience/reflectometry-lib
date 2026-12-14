# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""The constant resolution as a fit parameter, and switching an experiment between it and its measured one (#272)."""

import json
import warnings

import numpy as np
import pytest
import scipp as sc
from easyscience import global_object
from numpy.testing import assert_allclose

from easyreflectometry.calculators import CalculatorFactory
from easyreflectometry.constraints import constrain
from easyreflectometry.contrasts import derive_contrast
from easyreflectometry.fitting import FitPreconditionError
from easyreflectometry.fitting import MultiFitter
from easyreflectometry.model import Model
from easyreflectometry.model import ModelCollection
from easyreflectometry.model import PercentageFwhm
from easyreflectometry.model import Pointwise
from easyreflectometry.model.resolution_functions import ResolutionFunction
from easyreflectometry.project import Project
from easyreflectometry.sample import Layer
from easyreflectometry.sample import Material
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import Sample


@pytest.fixture(autouse=True)
def _isolated_global_object():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


def _film_model(name='Film', interface=None) -> Model:
    """Vacuum | 400 A film | Si: fringes that resolution smearing visibly damps."""
    layers = [
        Layer(Material(0.0, 0.0, f'Vacuum {name}'), 0, 0, f'Superphase {name}'),
        Layer(Material(4.0, 0.0, f'Film {name}'), 400, 3, f'Layer {name}'),
        Layer(Material(2.07, 0.0, f'Si {name}'), 0, 3, f'Subphase {name}'),
    ]
    sample = Sample(*[Multilayer(layer, name=layer.name) for layer in layers], name=f'Sample {name}')
    return Model(sample=sample, scale=1, background=0, name=name, interface=interface)


def _file(tmp_path, name, relative_sigma=None, q=None):
    """A data file; with `relative_sigma`, a fourth column of measured widths (sigma = relative_sigma * q)."""
    q = np.linspace(0.01, 0.3, 11) if q is None else q
    r = np.exp(-30 * q)
    columns = [q, r, 0.05 * r] + ([] if relative_sigma is None else [relative_sigma * q])
    path = tmp_path / f'{name}.txt'
    np.savetxt(path, np.column_stack(columns))
    return path


def _relative_sigma(dataset):
    return np.sqrt(np.asarray(dataset.xe)) / np.asarray(dataset.x)


# ----------------------------------------------------------------------------
# PercentageFwhm.parameter
# ----------------------------------------------------------------------------


class TestPercentageParameter:
    def test_no_parameter_until_it_is_read(self):
        resolution = PercentageFwhm(3.0)
        resolution.smearing(np.array([0.1]))
        resolution.constant = 4.0
        assert resolution.as_dict() == {'smearing': 'PercentageFwhm', 'constant': 4.0}
        assert resolution._parameter is None

        parameter = resolution.parameter

        assert parameter is resolution.parameter
        assert parameter.value == 4.0
        assert parameter.fixed
        assert (parameter.min, parameter.max) == (0.0, 100.0)

    def test_constant_reads_and_writes_through_the_parameter(self):
        resolution = PercentageFwhm(3.0)
        resolution.parameter.value = 7.0
        assert resolution.constant == 7.0
        assert_allclose(resolution.smearing(1.0), 0.07 / 2.3548200450309493)

        resolution.constant = 150.0

        assert resolution.parameter.value == 150.0
        assert resolution.parameter.max == 150.0

    @pytest.mark.parametrize('value', [0.0, 120.0])
    def test_zero_and_a_saved_value_above_100_are_kept(self, value):
        resolution = ResolutionFunction.from_dict({'smearing': 'PercentageFwhm', 'constant': value})
        assert resolution.parameter.value == value
        assert resolution.parameter.max == max(100.0, value)

    def test_fit_state_round_trips_and_an_old_dict_loads(self):
        resolution = PercentageFwhm(8.0)
        resolution.parameter.fixed = False
        resolution.parameter.min, resolution.parameter.max = 1.0, 20.0
        resolution.parameter.variance = 0.25

        restored = ResolutionFunction.from_dict(json.loads(json.dumps(resolution.as_dict())))

        parameter = restored.parameter
        assert (parameter.value, parameter.fixed, parameter.min, parameter.max, parameter.variance) == (
            8.0,
            False,
            1.0,
            20.0,
            0.25,
        )
        old = ResolutionFunction.from_dict({'smearing': 'PercentageFwhm', 'constant': 2.0})
        assert old._parameter is None and old.constant == 2.0


class TestModelResolution:
    def test_freed_resolution_is_a_free_parameter_and_not_in_the_model_dict(self):
        model = Model()
        model.resolution.fixed = False

        assert any(parameter is model.resolution for parameter in model.get_free_parameters())
        assert 'resolution' not in model.as_dict()

    def test_none_for_a_measured_resolution(self):
        model = Model(resolution_function=Pointwise([[0.1, 0.2], [1.0, 1.0], [1e-6, 1e-6]]))
        assert model.resolution is None

    @pytest.mark.parametrize('engine', ['refnx', 'refl1d'])
    def test_a_fit_recovers_the_percentage(self, engine):
        interface = CalculatorFactory()
        interface.switch(engine)
        model = _film_model(interface=interface)
        model.resolution_function = PercentageFwhm(8.0)
        q = np.linspace(0.01, 0.3, 200)
        truth = model.interface().reflectity_profile(q, model.unique_name)
        for parameter in model.get_free_parameters():
            parameter.fixed = True
        model.resolution.value = 3.0
        model.resolution.fixed = False
        data = sc.DataGroup({
            'coords': {'Qz_0': sc.array(dims=['Qz_0'], values=q)},
            'data': {'R_0': sc.array(dims=['Qz_0'], values=truth, variances=(0.02 * truth) ** 2)},
        })

        MultiFitter(model).fit(data)

        assert model.resolution.value == pytest.approx(8.0, rel=1e-3)

    def test_copies_of_a_model_carry_their_own_fit_state(self):
        project = Project()
        project.models = ModelCollection(_film_model())
        reference = project.models[0]
        reference.resolution.value = 6.0
        reference.resolution.fixed = False

        project.models.duplicate_model(0)
        contrast = derive_contrast(reference, name='Contrast')

        for copy in (project.models[1], contrast):
            assert copy.resolution is not reference.resolution
            assert (copy.resolution.value, copy.resolution.fixed) == (6.0, False)
        project.models[1].resolution.value = 2.0
        assert reference.resolution.value == 6.0

    def test_a_constraint_on_the_resolution_is_saved(self):
        project = Project()
        project.models = ModelCollection(_film_model())
        model = project.models[0]
        constrain(model.resolution, '10 * s', s=model.scale)
        project_dict = project.as_dict()

        global_object.registry.clear()
        restored = Project()
        restored.from_dict(project_dict)
        restored.models[0].scale.value = 0.8

        assert restored.models[0].resolution.value == pytest.approx(8.0)


# ----------------------------------------------------------------------------
# The model's percentage through loading, switching and appending
# ----------------------------------------------------------------------------


class TestExperimentResolution:
    def test_loading_keeps_the_model_percentage(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        model = project.models[0]
        parameter = model.resolution
        parameter.value, parameter.max, parameter.fixed, parameter.variance = 8.0, 20.0, False, 0.1

        project.load_new_experiment(_file(tmp_path, 'measured', 0.01))

        assert project.experiment_resolution_kind(0) == 'data'
        project.set_experiment_resolution_from_data(0, False)
        assert project.experiment_resolution_kind(0) == 'constant'
        assert model.resolution is parameter
        assert (parameter.value, parameter.max, parameter.variance) == (8.0, 20.0, 0.1)

    def test_switching_both_ways(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'measured', 0.01))
        model = project.models[0]
        model.resolution.fixed = False
        project.set_experiment_resolution_from_data(0, False)
        assert project.experiments[0].resolution_function is None
        assert project.model_resolution_in_use(0)
        assert not model.resolution.fixed

        project.set_experiment_resolution_from_data(0, True)

        assert project.experiment_resolution_kind(0) == 'data'
        assert_allclose(
            project.experiments[0].resolution_function.smearing(project.experiments[0].x), 0.01 * project.experiments[0].x
        )
        # No dataset follows the percentage any more: the data cannot constrain it.
        assert not project.model_resolution_in_use(0)
        assert model.resolution.fixed

    def test_from_data_is_refused_without_widths(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'bare'))

        assert not project.experiment_has_measured_resolution(0)
        with pytest.raises(ValueError, match='no measured resolution'):
            project.set_experiment_resolution_from_data(0, True)
        assert project.experiment_resolution_kind(0) == 'constant'

    def test_polarized_switch_is_all_or_nothing(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_polarized_experiment({'pp': _file(tmp_path, 'pp', 0.01), 'mm': _file(tmp_path, 'mm')})
        experiment = project.experiments[0]
        assert project.experiment_resolution_kind(0) == 'other'
        pp, mm = experiment['pp'].resolution_function, experiment['mm'].resolution_function

        with pytest.raises(ValueError):
            project.set_experiment_resolution_from_data(0, True)

        assert experiment['pp'].resolution_function is pp
        assert experiment['mm'].resolution_function is mm
        project.set_experiment_resolution_from_data(0, False)
        assert project.experiment_resolution_kind(0) == 'constant'

    def test_resolutions_are_the_dataset_own_else_the_model(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_polarized_experiment({'pp': _file(tmp_path, 'pp', 0.01), 'mm': _file(tmp_path, 'mm')})
        experiment = project.experiments[0]

        assert project.experiment_resolutions(0) == [
            experiment['pp'].resolution_function,
            project.models[0].resolution_function,
        ]
        assert isinstance(project.experiment_resolutions(0)[0], Pointwise)

        experiment.model = None
        assert project.experiment_resolutions(0) == [experiment['pp'].resolution_function, None]

    def test_older_measured_model_converts_without_changing_other_curves(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'a', 0.01))
        project.load_new_experiment(_file(tmp_path, 'b', 0.03))
        model = project.models[0]
        # An older project: the model carries B's widths, and B follows it.
        model.resolution_function = project.experiments[1].resolution_function
        project.experiments[1].resolution_function = None
        before = project.model_data_for_experiment_at_index(1).y
        assert project.experiment_resolution_kind(1) == 'other'

        project.set_experiment_resolution_from_data(0, False)

        assert isinstance(model.resolution_function, PercentageFwhm)
        assert isinstance(project.experiments[1].resolution_function, Pointwise)
        assert_allclose(project.model_data_for_experiment_at_index(1).y, before)

    def test_save_and_load_keep_the_choice_and_the_fit_state(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'a', 0.01))
        project.load_new_experiment(_file(tmp_path, 'b', 0.01))
        project.set_experiment_resolution_from_data(1, False)
        project.models[0].resolution.value = 7.0
        project.models[0].resolution.fixed = False
        project_dict = project.as_dict()

        global_object.registry.clear()
        restored = Project()
        restored.from_dict(project_dict)

        assert [restored.experiment_resolution_kind(index) for index in (0, 1)] == ['data', 'constant']
        assert (restored.models[0].resolution.value, restored.models[0].resolution.fixed) == (7.0, False)

    def test_append_on_constant_keeps_the_stored_widths(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'first', 0.01))
        project.set_experiment_resolution_from_data(0, False)
        parameter = project.models[0].resolution
        parameter.value = 8.0
        # Overlaps the first file at q = 0.3, with other widths.
        second = _file(tmp_path, 'second', 0.02, q=np.linspace(0.3, 0.5, 5))

        project.append_to_experiment_at_index(0, second)

        experiment = project.experiments[0]
        assert project.experiment_resolution_kind(0) == 'constant'
        assert project.models[0].resolution is parameter
        assert_allclose(_relative_sigma(experiment)[:11], 0.01)
        assert_allclose(_relative_sigma(experiment)[11:], 0.02)
        project.set_experiment_resolution_from_data(0, True)
        assert_allclose(experiment.resolution_function.smearing(experiment.x) / experiment.x, _relative_sigma(experiment))

    def test_append_without_stored_widths_behaves_as_before(self, tmp_path):
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'bare'))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            project.append_to_experiment_at_index(0, _file(tmp_path, 'measured', 0.02, q=np.linspace(0.3, 0.5, 5)))

        assert any('carry no q-resolution' in str(warning.message) for warning in caught)
        assert project.experiment_resolution_kind(0) == 'data'
        assert isinstance(project.models[0].resolution_function, PercentageFwhm)


# ----------------------------------------------------------------------------
# Fit scope: a free percentage must act on the run
# ----------------------------------------------------------------------------


class TestFitScope:
    @pytest.fixture
    def project(self, tmp_path):
        """One model; experiment A follows its percentage, B uses its measured widths; the percentage is free."""
        project = Project()
        project.models = ModelCollection(_film_model())
        project.load_new_experiment(_file(tmp_path, 'a', 0.01))
        project.load_new_experiment(_file(tmp_path, 'b', 0.01))
        project.set_experiment_resolution_from_data(0, False)
        project.models[0].resolution.fixed = False
        return project

    def test_runs_that_include_a_follower_vary_it(self, project):
        a, b = project.experiments[0], project.experiments[1]
        for experiments in ([a], [a, b]):
            free = project.prepare_fit(experiments).core_fitter.fit_object.get_free_parameters()
            assert any(parameter is project.models[0].resolution for parameter in free)

    def test_a_run_without_a_follower_is_refused(self, project):
        b = project.experiments[1]
        with pytest.raises(FitPreconditionError, match='resolution') as raised:
            project.prepare_fit([b])
        assert raised.value.parameters == [project.models[0].resolution]
        with pytest.raises(FitPreconditionError, match='resolution'):
            project.prepare_sample([b])

    def test_a_resolution_another_parameter_follows_acts(self, project):
        model = project.models[0]
        constrain(model.scale, 'r / 5', r=model.resolution)
        project.prepare_fit([project.experiments[1]])
