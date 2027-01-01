# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the convergence diagnostics."""

import json

import numpy as np
import pytest

from easyreflectometry.analysis import diagnostics
from easyreflectometry.analysis.diagnostics import _status
from easyreflectometry.analysis.diagnostics import diagnose

PHI = 0.9


def _ar1(n_chains, n_draws, n_parameters=1, seed=0):
    """Stationary AR(1) chains, whose autocorrelation time is (1 + PHI) / (1 - PHI)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n_chains, n_draws, n_parameters))
    chains = np.empty_like(noise)
    chains[:, 0] = noise[:, 0] / np.sqrt(1 - PHI**2)
    for i in range(1, n_draws):
        chains[:, i] = PHI * chains[:, i - 1] + noise[:, i]
    return chains


def test_ar1_statistics():
    result = diagnose(_ar1(20, 2000), ['p'])
    (parameter,) = result.parameters
    time = (1 + PHI) / (1 - PHI)
    assert parameter.ess_bulk == pytest.approx(20 * 2000 / time, rel=0.25)
    assert parameter.tau == pytest.approx(time, rel=0.25)
    assert parameter.rhat == pytest.approx(1.0, abs=0.02)
    assert parameter.mcse_mean > 0
    assert 'estimates' in result.messages[0]


def test_tau_counts_generations():
    chains = _ar1(20, 500)
    single, spaced = (diagnose(chains, ['p'], generation_step=step).parameters[0] for step in (1, 5))
    assert spaced.tau == pytest.approx(5 * single.tau)


def test_a_shifted_chain_fails_and_a_drift_shows_in_geweke():
    shifted = _ar1(10, 500)
    shifted[0] += 20
    assert diagnose(shifted, ['p']).parameters[0].status == 'fail'

    drifting = np.random.default_rng(1).normal(size=(10, 1000, 1)) + np.linspace(1, 0, 1000)[None, :, None]
    assert diagnose(drifting, ['p']).parameters[0].geweke_z > 2


@pytest.mark.parametrize('n_draws', [200, 1000])
def test_geweke_seldom_warns_about_stationary_chains(n_draws):
    result = diagnose(_ar1(10, n_draws, 200), [str(i) for i in range(200)])
    assert np.mean([abs(parameter.geweke_z) > 2 for parameter in result.parameters]) <= 0.15


def test_a_constant_chain_gives_no_infinite_values():
    result = diagnose(np.ones((10, 300, 1)), ['p'])
    assert result.parameters[0].geweke_z is None
    json.dumps(result.to_dict(), allow_nan=False)


@pytest.mark.parametrize('shape, message', [((10, 49, 1), 'Only 49 draws per chain'), ((1, 500, 1), 'at least two chains')])
def test_short_chains_are_unknown(shape, message):
    result = diagnose(np.random.default_rng(0).normal(size=shape), ['p'])
    (parameter,) = result.parameters
    assert (parameter.rhat, parameter.ess_bulk, parameter.ess_tail, parameter.mcse_mean, parameter.tau) == (None,) * 5
    assert parameter.status == 'unknown'
    assert any(message in text for text in result.messages)


def test_geweke_needs_200_draws():
    chains = np.random.default_rng(0).normal(size=(10, 200, 1))
    assert diagnose(chains, ['p']).parameters[0].geweke_z is not None
    assert diagnose(chains[:, 1:], ['p']).parameters[0].geweke_z is None


@pytest.mark.parametrize(
    'rhat, bulk, tail, geweke, status',
    [
        (1.01, 400, 400, 2.0, 'ok'),
        (1.01, 400, 400, None, 'ok'),
        (1.011, 400, 400, None, 'warn'),
        (1.0, 399, 500, None, 'warn'),
        (1.0, 500, 500, -2.1, 'warn'),
        (1.1, 100, 100, None, 'warn'),
        (1.101, 500, 500, None, 'fail'),
        (1.0, 500, 99, None, 'fail'),
        (None, 500, 500, None, 'unknown'),
    ],
)
def test_status_edges(rhat, bulk, tail, geweke, status):
    assert _status(rhat, bulk, tail, geweke) == status


def test_the_missing_burn_point_is_reported_only_for_an_automatic_trim():
    chains = _ar1(10, 100)
    assert any('no equilibrium' in text for text in diagnose(chains, ['p'], burn_detected=False).messages)
    assert not any('no equilibrium' in text for text in diagnose(chains, ['p']).messages)


def test_a_failing_statistic_is_a_message(monkeypatch):
    def fail(*args, **kwargs):
        raise TypeError('no luck')

    monkeypatch.setattr(diagnostics.arviz, 'rhat', fail)
    result = diagnose(_ar1(10, 100), ['p'])
    assert result.parameters[0].rhat is None and result.parameters[0].ess_bulk is not None
    assert result.parameters[0].status == 'unknown'
    assert 'Diagnostics failed: no luck' in result.messages


def test_to_dict_is_json():
    content = json.loads(json.dumps(diagnose(_ar1(10, 300, 2), ['p', 'q']).to_dict()))
    assert [parameter['name'] for parameter in content['parameters']] == ['p', 'q']
    assert content['thresholds']['rhat_fail'] == 1.1


def test_names_must_match_the_columns():
    with pytest.raises(ValueError, match='2 parameters but 1 names'):
        diagnose(np.zeros((4, 100, 2)), ['p'])
