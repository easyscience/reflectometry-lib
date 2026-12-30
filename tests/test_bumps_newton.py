# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""The scaled BUMPS Newton fitter and where it replaces upstream's."""

import numpy as np
import pytest
from bumps.fitters import BFGSFit
from bumps.fitters import FitDriver
from bumps.fitters import LevenbergMarquardtFit
from bumps.names import Curve
from bumps.names import FitProblem
from easyscience import Minimizers
from easyscience import global_object
from easyscience.fitting import Fitter

from easyreflectometry import _bumps_newton
from easyreflectometry._bumps_newton import ScaledBFGSFit
from easyreflectometry.data import DataSet1D
from easyreflectometry.project import Project

INF = np.inf


@pytest.fixture(autouse=True)
def _clean_map():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


@pytest.fixture
def solves(monkeypatch):
    """One entry per run of the scaled fitter."""
    calls = []
    solve = ScaledBFGSFit.solve

    def spy(self, *args, **kwargs):
        calls.append(self)
        return solve(self, *args, **kwargs)

    monkeypatch.setattr(ScaledBFGSFit, 'solve', spy)
    return calls


def _project(minimizer=Minimizers.Bumps_newton) -> Project:
    project = Project()
    project.default_model()
    model = project.models[0]
    for parameter, low, high in ((model.scale, 0.5, 1.5), (model.background, 0.0, 1e-5)):
        parameter.fixed = False
        parameter.min, parameter.max = low, high
    project.minimizer = minimizer
    project.fit_settings.max_evaluations = 20
    return project


def _dataset() -> DataSet1D:
    q = np.linspace(0.01, 0.2, 20)
    return DataSet1D(name='d', x=q, y=np.exp(-q * 30), ye=np.full(20, 1e-4))


@pytest.mark.parametrize(('minimizer', 'runs'), [(Minimizers.Bumps_newton, 1), (Minimizers.Bumps_lm, 0)])
def test_library_fit_uses_the_scaled_fitter(solves, minimizer, runs):
    _project(minimizer).fitter.fit_single_data_set_1d(_dataset())
    assert len(solves) == runs


def test_core_fit_outside_the_library_is_untouched(solves):
    _project().fitter.fit_single_data_set_1d(_dataset())
    solves.clear()

    model = _project().models[0]
    fitter = Fitter(model, lambda x: model.interface.fit_func(x, model.unique_name))
    fitter.switch_minimizer(Minimizers.Bumps_newton)
    fitter.max_evaluations = 20
    dataset = _dataset()
    fitter.fit(x=dataset.x, y=dataset.y, weights=1 / np.sqrt(dataset.ye))

    assert solves == []


def test_fitclass_for_only_inside_applied():
    assert _bumps_newton.fitclass_for(BFGSFit) is BFGSFit
    with _bumps_newton.applied():
        assert _bumps_newton.fitclass_for(BFGSFit) is ScaledBFGSFit
        assert _bumps_newton.fitclass_for(LevenbergMarquardtFit) is LevenbergMarquardtFit
    assert _bumps_newton.fitclass_for(BFGSFit) is BFGSFit


@pytest.mark.parametrize(
    ('a_bounds', 'b_bounds', 'start'),
    [
        pytest.param((0, 1e-6), (0, 1000), (5e-7, 500), id='two bounds'),
        pytest.param((0, INF), (0, INF), (5e-7, 500), id='lower only'),
        pytest.param((-INF, 1e-6), (-INF, 1000), (5e-7, 500), id='upper only'),
        pytest.param((-INF, INF), (-INF, INF), (5e-7, 500), id='no bounds'),
        pytest.param((0, 1e-6), (0, 1000), (1e-6, 1000), id='two bounds, on the upper'),
        pytest.param((-INF, 1e-6), (-INF, 1000), (1e-6, 1000), id='upper only, on it'),
    ],
)
def test_scaled_fitter_converges_on_badly_scaled_parameters(a_bounds, b_bounds, start):
    def line(x, a, b):
        return a * 1e9 * x + b

    x = np.linspace(0, 10, 50)
    truth = (3e-7, 400.0)
    curve = Curve(line, x, line(x, *truth), dy=np.ones_like(x), a=start[0], b=start[1])
    curve.a.range(*a_bounds)
    curve.b.range(*b_bounds)
    driver = FitDriver(fitclass=ScaledBFGSFit, problem=FitProblem(curve), monitors=[], abort_test=lambda: False)

    best, _ = driver.fit()

    assert best == pytest.approx(truth, rel=0.01)
    for value, (low, high) in zip(best, (a_bounds, b_bounds)):
        assert low <= value <= high


@pytest.mark.parametrize(
    ('bounds', 'start'),
    [
        # A forward gradient step is 1e-4 of the range; from half of that
        # inside the upper bound its mirror image is the start itself.
        pytest.param((0.5, 1.5), 1.49993, id='over half a step inside'),
        pytest.param((0.5, 1.5), 1.49995, id='half a step inside'),
        pytest.param((0.5, 1.5), 1.49997, id='under half a step inside'),
        pytest.param((0, INF), 0.0, id='zero'),
        pytest.param((0, INF), 1e-10, id='tiny, lower only'),
        pytest.param((0, INF), 1e-6, id='small, lower only'),
        pytest.param((-INF, 2), 1e-10, id='tiny, upper only'),
        pytest.param((-INF, INF), 1e-10, id='tiny, no bounds'),
    ],
)
def test_fit_leaves_a_start_with_a_hidden_slope(bounds, start):
    project = Project()
    project.default_model()
    model = project.models[0]
    model.scale.value = 1.0
    q = np.linspace(0.01, 0.2, 50)
    y = model.interface.fit_func(q, model.unique_name)
    model.scale.fixed = False
    model.scale.max = bounds[1]
    model.scale.min = bounds[0]
    model.scale.value = start
    project.minimizer = Minimizers.Bumps_newton

    result = project.fitter.fit_single_data_set_1d(DataSet1D(name='d', x=q, y=y, ye=(0.1 * y) ** 2))

    assert model.scale.value == pytest.approx(1.0, abs=1e-3)
    assert result.chi2 < 1e-2


def test_reflect_mirrors_at_the_finite_bounds():
    x = np.array([0.25, -0.25, 1.25, 2.25, -1.0, 3.0, -7.0])
    low = np.array([0, 0, 0, 0, 0, -INF, -INF])
    high = np.array([1, 1, 1, 1, INF, 2, INF])
    np.testing.assert_allclose(_bumps_newton._reflect(x, low, high), [0.25, 0.25, 0.75, 0.25, 1.0, 1.0, -7.0])


def test_restarts_run_the_scaled_fitter_each_time(solves):
    project = _project()
    project.fit_settings.set_option('starts', 2)
    project.fitter.fit_single_data_set_1d(_dataset())
    assert len(solves) == 2


def test_progress_points_are_in_parameter_units():
    # The scale's range excludes 0, where the scaled variables start.
    project = _project()
    model = project.models[0]
    dataset = _dataset()
    dataset.model = model
    seen = []

    project.prepare_fit([dataset]).execute(progress_callback=lambda payload: seen.append(payload['parameter_values']))

    assert seen
    for values in seen:
        for parameter in (model.scale, model.background):
            assert parameter.min <= values[parameter.unique_name] <= parameter.max
