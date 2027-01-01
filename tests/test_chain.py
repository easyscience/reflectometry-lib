# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the views of a stored DREAM chain."""

import numpy as np
import pytest
from bumps.dream.state import MCMCDraw

from easyreflectometry.analysis.chain import ChainSelection
from easyreflectometry.analysis.chain import select_chain
from easyreflectometry.analysis.chain import stored_generations


def _state(n_generations=40, n_chains=10, portion=0.75, bad_chain=None, n_parameters=2):
    """A BUMPS chain filled with random draws; ``bad_chain`` sits at a much lower probability."""
    state = MCMCDraw(n_generations, n_generations, n_generations, n_parameters, n_chains, 3, 1)
    rng = np.random.default_rng(0)
    for _ in range(n_generations):
        logp = rng.normal(size=n_chains)
        if bad_chain is not None:
            logp[bad_chain] -= 1000
        state._generation(n_chains, rng.normal(size=(n_chains, n_parameters)), logp, np.ones(n_chains, dtype=bool))
    state.portion = portion
    state.mark_outliers()
    return state


def _select(state, selection=ChainSelection(), auto_discard=10):
    n_stored = len(state.chains()[1])
    names = [str(i) for i in range(state.Nvar)]
    return select_chain(state, names, stored_generations(n_stored, n_stored, 1), selection, auto_discard)


@pytest.mark.parametrize('bad_chain', [None, 3])
def test_default_selection_is_bumps_draw(bad_chain):
    state = _state(bad_chain=bad_chain)
    posterior = _select(state)
    drawn = state.draw()
    np.testing.assert_array_equal(posterior.draws, drawn.points)
    np.testing.assert_array_equal(posterior.logp, drawn.logp)
    assert posterior.dropped_chains == (() if bad_chain is None else (3,))
    assert posterior.chains.shape == (10 - len(posterior.dropped_chains), 30, 2)
    assert posterior.selection == ChainSelection(discard=10)
    assert posterior.sampler_state is state
    assert posterior.acceptance_rate == pytest.approx(1.0)


def test_discard_thin_outliers_and_generations():
    state = _state(bad_chain=3)
    stored = np.asarray(state.chains()[1])

    everything = _select(state, ChainSelection(discard=0, outliers='none'))
    np.testing.assert_array_equal(everything.chains, np.moveaxis(stored, 1, 0))
    np.testing.assert_array_equal(everything.generations, np.arange(1, 41))

    thinned = _select(state, ChainSelection(discard=5, thin=4))
    assert thinned.chains.shape == (9, 9, 2)  # ceil((40 - 5) / 4) generations
    np.testing.assert_array_equal(thinned.generations, np.arange(6, 41, 4))
    np.testing.assert_array_equal(thinned.chains[3], stored[5::4, 4])  # chain 3 is gone, so 4 comes fourth


def test_stored_generations_follow_the_thinning():
    np.testing.assert_array_equal(stored_generations(4, 71, 3), [61, 64, 67, 70])
    np.testing.assert_array_equal(stored_generations(1, 40, 50), [1])


def test_selection_is_pure_and_rejects_bad_input():
    state = _state(bad_chain=3)
    portion, good = state.portion, np.array(state._good_chains)
    _select(state, ChainSelection(discard=2, outliers='none'))
    assert state.portion == portion
    np.testing.assert_array_equal(state._good_chains, good)

    for selection, message in (
        (ChainSelection(discard=40), '0 to 39'),
        (ChainSelection(discard=-1), 'at least 0'),
        (ChainSelection(discard=1.5), 'integer'),
        (ChainSelection(thin=0), 'thinning'),
        (ChainSelection(thin=1.5), 'integer'),
        (ChainSelection(outliers='magic'), 'Unknown outlier test'),
    ):
        with pytest.raises(ValueError, match=message):
            _select(state, selection)
    with pytest.raises(ValueError, match="'mahal' outlier test needs more than 2 chains"):
        _select(_state(n_chains=2), ChainSelection(outliers='mahal'))


def test_gelman_rubin_and_trace_use_the_chains():
    pytest.importorskip('plotly')
    posterior = _select(_state(n_generations=200, bad_chain=3), ChainSelection(discard=20))
    rhat = posterior.gelman_rubin()
    assert set(rhat) == {'0', '1'} and all(0.95 < value < 1.1 for value in rhat.values())

    lines = [trace for trace in posterior.trace(return_figure=True).data if trace.type == 'scatter']
    assert len(lines) == 9 * 2
    assert len({line.line.color for line in lines}) == 1  # the dropped chain is not among them
    np.testing.assert_array_equal(lines[0].x, posterior.generations)
