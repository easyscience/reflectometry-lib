# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Convergence diagnostics of a DREAM sampling run."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any
from typing import Callable

import arviz
import numpy as np

from easyreflectometry.analysis.bayesian import _to_arviz_data


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Limits behind the status of a parameter (:attr:`ParameterDiagnostics.status`)."""

    rhat_ok: float = 1.01
    rhat_fail: float = 1.1
    ess_ok: float = 400.0
    ess_fail: float = 100.0
    geweke_warn: float = 2.0
    min_draws_per_chain: int = 50
    geweke_min_draws_per_chain: int = 200


THRESHOLDS = DiagnosticThresholds()


@dataclass(frozen=True)
class ParameterDiagnostics:
    """Diagnostics of one parameter; a value that could not be computed is None.

    Attributes
    ----------
    name : str
        Name of the parameter.
    rhat : float | None
        Rank-normalised split R-hat (Vehtari et al. 2021, Bayesian Analysis 16, 667).
    ess_bulk : float | None
        Effective sample size in the bulk of the distribution, over all chains.
    ess_tail : float | None
        Effective sample size in its tails, over all chains.
    mcse_mean : float | None
        Monte Carlo standard error of the mean.
    tau : float | None
        Integrated autocorrelation time of the draws used, estimated from the
        effective sample size of the mean and given in generations. A thinned
        chain holds no information on correlations shorter than its spacing.
    geweke_z : float | None
        Difference between the means of the first tenth and the last half of
        the chains, in standard errors.
    status : str
        ``'ok'``, ``'warn'``, ``'fail'`` or ``'unknown'``.
    """

    name: str
    rhat: float | None
    ess_bulk: float | None
    ess_tail: float | None
    mcse_mean: float | None
    tau: float | None
    geweke_z: float | None
    status: str


@dataclass(frozen=True)
class SamplingDiagnostics:
    """Diagnostics of a run: one entry per parameter, and messages for the user."""

    n_chains: int
    n_draws_per_chain: int
    parameters: tuple[ParameterDiagnostics, ...]
    thresholds: DiagnosticThresholds
    messages: tuple[str, ...]

    def to_dict(self) -> dict:
        """The same content in JSON types."""
        result = dataclasses.asdict(self)
        result['parameters'] = list(result['parameters'])
        result['messages'] = list(self.messages)
        return result


def diagnose(
    chains: np.ndarray,
    param_names: list[str],
    *,
    generation_step: int = 1,
    burn_detected: bool | None = None,
) -> SamplingDiagnostics:
    """Judge whether the chains have converged and how much information they hold.

    Parameters
    ----------
    chains : np.ndarray
        Draws of shape ``(n_chains, n_draws, n_params)``.
    param_names : list[str]
        Parameter names, one per column.
    generation_step : int, optional
        Generations between two draws of a chain (the thinning).
    burn_detected : bool | None, optional
        False when BUMPS found no equilibrium and kept the last half of the
        chain. None when that trim is not in use.
    """
    chains = np.asarray(chains, dtype=float)
    n_chains, n_draws, n_parameters = chains.shape
    if len(param_names) != n_parameters:
        raise ValueError(f'The chains have {n_parameters} parameters but {len(param_names)} names were given.')
    # Named by column: parameter names need not be valid arviz variable names.
    columns = [str(i) for i in range(n_parameters)]
    messages = []
    nothing = [None] * n_parameters

    def statistic(function: Callable, data: Any, **kwargs) -> list[float | None]:
        try:
            values = function(data, **kwargs)
            return [_finite(float(values[column].values)) for column in columns]
        except Exception as error:
            message = f'Diagnostics failed: {error}'
            if message not in messages:
                messages.append(message)
            return nothing

    rhat = ess_bulk = ess_tail = ess_mean = mcse_mean = geweke = nothing
    if n_chains < 2:
        messages.append('R-hat needs at least two chains.')
    elif n_draws < THRESHOLDS.min_draws_per_chain:
        messages.append(
            f'Only {n_draws} draws per chain were kept: too few to judge convergence. Increase Samples or reduce Thinning.'
        )
    else:
        data = _to_arviz_data(chains, columns)
        rhat = statistic(arviz.rhat, data)
        ess_bulk = statistic(arviz.ess, data, method='bulk')
        ess_tail = statistic(arviz.ess, data, method='tail')
        ess_mean = statistic(arviz.ess, data, method='mean')
        mcse_mean = statistic(arviz.mcse, data, method='mean')
    if n_draws >= THRESHOLDS.geweke_min_draws_per_chain:
        first, last = chains[:, : n_draws // 10], chains[:, -(n_draws // 2) :]
        difference = first.mean(axis=(0, 1)) - last.mean(axis=(0, 1))
        errors = zip(*(statistic(arviz.mcse, _to_arviz_data(part, columns), method='mean') for part in (first, last)))
        geweke = [
            None if None in pair or not any(pair) else _finite(d / math.hypot(*pair)) for d, pair in zip(difference, errors)
        ]
    if burn_detected is False:
        messages.append(
            'BUMPS found no equilibrium, so at most the last half of the chain was kept. The chain is probably too short.'
        )
    if any(value is not None for value in rhat + ess_bulk):
        messages.insert(0, 'DREAM chains are not independent, so R-hat and ESS are estimates.')

    parameters = tuple(
        ParameterDiagnostics(
            name=name,
            rhat=rhat[i],
            ess_bulk=ess_bulk[i],
            ess_tail=ess_tail[i],
            mcse_mean=mcse_mean[i],
            tau=n_chains * n_draws / ess_mean[i] * generation_step if ess_mean[i] else None,
            geweke_z=geweke[i],
            status=_status(rhat[i], ess_bulk[i], ess_tail[i], geweke[i]),
        )
        for i, name in enumerate(param_names)
    )
    return SamplingDiagnostics(n_chains, n_draws, parameters, THRESHOLDS, tuple(messages))


def _finite(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def _status(rhat: float | None, ess_bulk: float | None, ess_tail: float | None, geweke_z: float | None) -> str:
    if rhat is None or ess_bulk is None or ess_tail is None:
        return 'unknown'
    ess = min(ess_bulk, ess_tail)
    if rhat > THRESHOLDS.rhat_fail or ess < THRESHOLDS.ess_fail:
        return 'fail'
    drifting = geweke_z is not None and abs(geweke_z) > THRESHOLDS.geweke_warn
    if rhat <= THRESHOLDS.rhat_ok and ess >= THRESHOLDS.ess_ok and not drifting:
        return 'ok'
    return 'warn'
