# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Views of a stored DREAM chain: which of its draws the posterior is made of.

Discarding more of the start, thinning further or judging outlier chains
differently only changes which stored draws are looked at, so none of it needs
a new run.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np

from easyreflectometry.analysis.bayesian import PosteriorResults
from easyreflectometry.fit_settings import check_integer

OUTLIER_TESTS = ('iqr', 'grubbs', 'mahal', 'none')


@dataclass(frozen=True)
class ChainSelection:
    """Which stored draws of a chain to use.

    Attributes
    ----------
    discard : int | None
        Stored generations dropped from the start. None: the burn-in of the
        run, or more where BUMPS finds equilibrium only later.
    thin : int
        Of what is left, keep every ``thin``-th stored generation. This comes
        on top of the thinning of the run.
    outliers : str
        Test that drops whole chains: ``'iqr'``, ``'grubbs'``, ``'mahal'`` or
        ``'none'``.
    """

    discard: int | None = None
    thin: int = 1
    outliers: str = 'iqr'


def stored_generations(n_stored: int, total: int, thinning: int) -> np.ndarray:
    """The generation in which each stored row of a chain was drawn.

    BUMPS stores generation 1 and then every ``thinning``-th.

    Parameters
    ----------
    n_stored : int
        Number of stored generations.
    total : int
        Generations run so far, burn-in and extensions included.
    thinning : int
        Thinning of the run.
    """
    last = 1 + (total - 1) // thinning * thinning
    return last - thinning * np.arange(n_stored - 1, -1, -1)


def select_chain(
    state: Any,
    param_names: list[str],
    generations: np.ndarray,
    selection: ChainSelection,
    auto_discard: int,
) -> PosteriorResults:
    """The posterior made of the selected draws of a BUMPS chain; ``state`` is not changed.

    Parameters
    ----------
    state : Any
        The BUMPS ``MCMCDraw`` that holds the chain.
    param_names : list[str]
        Parameter names, one per column.
    generations : np.ndarray
        Generation number of every stored row (:func:`stored_generations`).
    selection : ChainSelection
        The draws to use.
    auto_discard : int
        Stored generations to discard when ``selection.discard`` is None.

    Raises
    ------
    ValueError
        The selection is invalid for this chain, or leaves nothing of it.
    """
    from bumps.dream.outliers import identify_outliers

    _, chains, logp = state.chains()
    n_stored, n_chains, n_parameters = chains.shape
    discard = auto_discard if selection.discard is None else selection.discard
    check_integer('The number of generations to discard', discard, 0)
    if discard >= n_stored:
        raise ValueError(f'Cannot discard {discard} generations: the chain has {n_stored}, so 0 to {n_stored - 1}.')
    check_integer('The extra thinning', selection.thin, 1)
    if selection.outliers not in OUTLIER_TESTS:
        raise ValueError(f'Unknown outlier test {selection.outliers!r}; must be one of {OUTLIER_TESTS}.')

    dropped = ()
    if selection.outliers != 'none':
        try:
            dropped = tuple(int(i) for i in identify_outliers(selection.outliers, logp[discard:], chains[-1]))
        except (np.linalg.LinAlgError, ZeroDivisionError) as error:
            raise ValueError(f'The {selection.outliers!r} outlier test needs more than {n_chains} chains.') from error
    good = [i for i in range(n_chains) if i not in dropped]
    if not good:
        raise ValueError(f'The {selection.outliers!r} outlier test leaves no chain.')

    kept = chains[discard :: selection.thin, good, :]
    _, acceptance = state.acceptance_rate(portion=(n_stored - discard) / n_stored)
    return PosteriorResults(
        draws=kept.reshape(-1, n_parameters),
        param_names=param_names,
        logp=logp[discard :: selection.thin, good].reshape(-1),
        sampler_state=state,
        chains=np.moveaxis(kept, 1, 0),
        generations=generations[discard :: selection.thin],
        selection=dataclasses.replace(selection, discard=discard),
        dropped_chains=dropped,
        acceptance_rate=float(np.mean(acceptance)) / 100.0 if len(acceptance) else None,
    )
