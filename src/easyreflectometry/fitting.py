# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause


import contextlib
import copy
import dataclasses
import datetime
import functools
import logging
import math
import warnings
import weakref
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Callable
from typing import Sequence

import numpy as np
import scipp as sc
from easyscience import EasyList
from easyscience import Minimizers
from easyscience.fitting import FitResults
from easyscience.fitting import Sampler
from easyscience.fitting.multi_fitter import MultiFitter as EasyScienceMultiFitter
from easyscience.variable import Parameter

from easyreflectometry._bumps_constraints import NON_BUMPS_ERROR
from easyreflectometry._bumps_constraints import applied as _constraints_applied
from easyreflectometry._bumps_constraints import install as _install_bumps_shim
from easyreflectometry._bumps_constraints import is_applied as _constraints_active
from easyreflectometry._bumps_newton import applied as _scaled_newton_applied
from easyreflectometry._bumps_outliers import applied as _thinned_outliers_applied
from easyreflectometry.analysis.bayesian import PosteriorResults
from easyreflectometry.analysis.bayesian import PredictiveSamples
from easyreflectometry.analysis.bayesian import _tail_percentiles
from easyreflectometry.analysis.bayesian import predictive_curves
from easyreflectometry.analysis.bayesian import values_restored
from easyreflectometry.analysis.chain import ChainSelection
from easyreflectometry.analysis.chain import select_chain
from easyreflectometry.analysis.chain import stored_generations
from easyreflectometry.analysis.diagnostics import diagnose
from easyreflectometry.data import DataSet1D
from easyreflectometry.data import PolarizedDataSet
from easyreflectometry.fit_settings import FitSettings
from easyreflectometry.fit_settings import SamplingSettings
from easyreflectometry.fit_settings import check_integer
from easyreflectometry.fit_settings import check_seed
from easyreflectometry.fit_settings import normalize_objective as _validate_objective
from easyreflectometry.fit_settings import requires_finite_bounds
from easyreflectometry.model import Model
from easyreflectometry.model import PercentageFwhm
from easyreflectometry.model import Pointwise
from easyreflectometry.model import ResolutionFunction

_EPS = 1e-30

#: How far inside its range (as a fraction of it) LMFit ``leastsq`` starts a
#: free parameter that sits on one of its bounds; see
#: :meth:`MultiFitter._move_bound_starts_inside`.
LEASTSQ_BOUND_OFFSET = 1e-4

#: DREAM moves a chain by the difference of up to three pairs of other chains;
#: with fewer than 7 chains BUMPS fails.
MIN_CHAINS = 7

logger = logging.getLogger(__name__)


class _ConstrainedEasyScienceMultiFitter(EasyScienceMultiFitter):
    """EasyScience ``MultiFitter`` whose raw ``fit`` honours inequality constraints.

    ``fit`` is a read-only property on the base class (it builds a fresh
    callable per access), so the interception lives in an override rather
    than a monkey-patch. An explicit ``constraints_factory`` keyword is
    consumed here and enforced by this library — the core takes no such
    argument and would swallow it through ``**kwargs``. Without one, a call
    running inside an active :meth:`MultiFitter._constraints` block passes
    through untouched, leaving the outer factory in force.

    Every call also runs ``Bumps_newton`` with parameters scaled by their
    ranges (:mod:`easyreflectometry._bumps_newton`).
    """

    #: Weak reference to the owning :class:`MultiFitter` (weak to avoid a
    #: reference cycle); ``None`` disables the interception.
    _constraints_owner = None

    @property
    def fit(self) -> Callable:
        core_fit = EasyScienceMultiFitter.fit.fget(self)

        @functools.wraps(core_fit)
        def original(*args, **kwargs):
            _install_bumps_shim()
            with _scaled_newton_applied():
                return core_fit(*args, **kwargs)

        owner = self._constraints_owner() if self._constraints_owner is not None else None
        if owner is None:
            return original

        @functools.wraps(original)
        def fit_with_constraints(*args, **kwargs):
            explicit = kwargs.pop('constraints_factory', None)
            # An explicit factory wins over an outer block; without one, an
            # outer block has already attached what it resolved.
            if explicit is None and _constraints_active():
                return original(*args, **kwargs)
            with owner._constraints(explicit, fitter=self):
                return original(*args, **kwargs)

        return fit_with_constraints


def _prepare_fit_arrays(
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    variances: np.ndarray,
    objective: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Prepare x, y_eff, and weights arrays for fitting based on the objective mode.

    For ``legacy_mask``, zero-variance points are removed from all arrays.
    For ``hybrid``, valid-variance points use standard WLS while zero-variance
    points use Mighell-transformed y and weights.
    For ``mighell``, all points use the Mighell transform.

    Note: ``variances`` here means σ² (the scipp convention), not σ.

    Parameters
    ----------
    x_vals : np.ndarray
        Independent variable values.
    y_vals : np.ndarray
        Observed dependent variable values.
    variances : np.ndarray
        Variance (σ²) of each observed point.
    objective : str
        One of 'legacy_mask', 'hybrid', 'mighell'.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, dict]
        Tuple of (x_out, y_eff, weights, stats) where stats is a dict
        with keys 'valid', 'mighell_substituted', 'masked'.
    """
    n = len(y_vals)
    zero_mask = variances <= 0.0
    n_zero = int(np.sum(zero_mask))
    n_valid = n - n_zero

    if objective == 'legacy_mask':
        valid = ~zero_mask
        x_out = x_vals[valid]
        y_eff = y_vals[valid]
        if n_valid > 0:
            weights = 1.0 / np.sqrt(variances[valid])
        else:
            weights = np.array([])
        stats = {
            'valid': n_valid,
            'mighell_substituted': 0,
            'masked': n_zero,
            'transformed_all_points': False,
        }
        return x_out, y_eff, weights, stats

    # hybrid or mighell
    y_eff = np.copy(y_vals)
    sigma = np.empty(n)

    if objective == 'mighell':
        apply_mighell = np.ones(n, dtype=bool)
    else:
        # hybrid: apply Mighell only to zero-variance points
        apply_mighell = zero_mask

    # Standard WLS for non-Mighell points
    standard = ~apply_mighell
    if np.any(standard):
        sigma[standard] = np.sqrt(variances[standard])

    # Mighell transform for selected points
    if np.any(apply_mighell):
        y_m = y_vals[apply_mighell]
        delta = np.minimum(y_m, 1.0)
        y_eff[apply_mighell] = y_m + delta
        sigma[apply_mighell] = np.sqrt(np.maximum(y_m + 1.0, _EPS))

    weights = 1.0 / sigma
    n_mighell = int(np.sum(apply_mighell))
    stats = {
        'valid': n - n_mighell,
        'mighell_substituted': n_mighell,
        'masked': 0,
        'transformed_all_points': bool(objective == 'mighell'),
    }
    return x_vals, y_eff, weights, stats


def _compute_weighted_chi2(y_obs: np.ndarray, y_calc: np.ndarray, sigma: np.ndarray) -> float:
    """Return weighted chi-square for finite, strictly positive uncertainties."""
    valid = np.isfinite(y_obs) & np.isfinite(y_calc) & np.isfinite(sigma) & (sigma > 0.0)
    if not np.any(valid):
        return 0.0
    residual = (y_obs[valid] - y_calc[valid]) / sigma[valid]
    return float(np.sum(residual**2))


def _compute_reduced_chi2(chi2: float, n_points: int, n_params: int) -> float | None:
    """Return reduced chi-square or None when degrees of freedom are not positive."""
    dof = int(n_points) - int(n_params)
    if dof <= 0:
        return None
    return float(chi2 / dof)


def _fit_result_reduced_chi(result: FitResults, n_points: int | None = None) -> float:
    """Return reduced chi-square from either supported FitResults attribute name."""
    for attribute in ('reduced_chi', 'reduced_chi2'):
        value = getattr(result, attribute, None)
        if isinstance(value, (int, float, np.number)):
            return float(value)
    if n_points is not None:
        reduced_chi = _compute_reduced_chi2(float(result.chi2), n_points, result.n_pars)
        if reduced_chi is not None:
            return reduced_chi
    raise AttributeError('FitResults object has neither reduced_chi nor reduced_chi2')


def _bind_fit_func(func: Callable, unique_name: str) -> Callable:
    """Bind a model's fit function to its ``unique_name`` for ``EasyScienceMultiFitter``.

    ``EasyScienceMultiFitter`` calls each fit function positionally as
    ``func(x, *extra_args)``; the model's ``interface.fit_func`` expects its
    ``unique_name`` as that extra positional argument, so it has to be closed
    over here rather than passed through the fitter's call signature.
    """

    def wrapped(*args, **kwargs):
        return func(*args, unique_name, **kwargs)

    return wrapped


def _resolution_for_fitted_points(
    resolution_function: ResolutionFunction | None,
    x_vals: np.ndarray,
    y_vals: np.ndarray,
    variances: np.ndarray,
    objective: str,
) -> ResolutionFunction | None:
    """The dataset resolution restricted to the points :func:`_prepare_fit_arrays` keeps.

    ``legacy_mask`` drops zero-variance points, so the fit evaluates the model
    on a subset of ``x``. A merged dataset can hold the same q twice with
    different widths; looked up by q alone, the subset would lose which width
    belongs to which point (:meth:`Pointwise.smearing` only keeps per-point
    widths when evaluated on exactly its stored q). The widths are therefore
    evaluated on the full grid and selected together with the points.
    """
    if resolution_function is None or objective != 'legacy_mask':
        return resolution_function
    keep = ~(variances <= 0.0)
    if np.all(keep):
        return resolution_function
    sigma = np.asarray(resolution_function.smearing(x_vals), dtype=float)
    return Pointwise([x_vals[keep], y_vals[keep], np.square(sigma[keep])])


def _emit_array_prep_warnings(stats: dict, y_vals: np.ndarray, label: str, *, action: str = 'fitting', extra: str = '') -> None:
    """Warn about zero-variance handling applied by :func:`_prepare_fit_arrays`.

    Parameters
    ----------
    stats : dict
        The ``stats`` dict returned by :func:`_prepare_fit_arrays`.
    y_vals : np.ndarray
        The original (pre-transform) y values, used for the "all points" count.
    label : str
        Identifies what was fitted/sampled, e.g. ``'reflectivity 1'`` or
        ``'channel pp'``.
    action : str, optional
        Verb describing the operation, e.g. ``'fitting'`` or ``'sampling'``. By default, 'fitting'.
    extra : str, optional
        Extra sentence(s) appended to the Mighell-related warnings (e.g. a
        likelihood-validity caveat for MCMC). By default, ''.
    """
    if stats['masked'] > 0:
        warnings.warn(
            f'Masked {stats["masked"]} data point(s) in {label} due to zero variance during {action}.',
            UserWarning,
        )
    if stats.get('transformed_all_points'):
        warnings.warn(
            f'Applied Mighell transform to all {len(y_vals)} point(s) in {label} during {action}.{extra}',
            UserWarning,
        )
    elif stats['mighell_substituted'] > 0:
        warnings.warn(
            f'Applied Mighell substitution to {stats["mighell_substituted"]} '
            f'zero-variance point(s) in {label} during {action}.{extra}',
            UserWarning,
        )


def _classical_metrics_for(original: dict, model_curve: np.ndarray, result: FitResults, n_points: int | None = None) -> dict:
    """The classical (positive-variance-only) and objective-space chi-square of one dataset.

    Reduced values are not given per dataset: their degrees of freedom belong
    to the pooled fit (see :class:`FitRun` and the ``MultiFitter`` properties).

    Parameters
    ----------
    original : dict
        Dict with keys ``'y'`` and ``'variances'`` holding the un-transformed
        observed values and their variances (σ²).
    model_curve : np.ndarray
        Model evaluated at the original x values.
    result : FitResults
        The minimizer's result for this dataset/channel.
    n_points : int | None, optional
        Number of points actually fitted. If ``None``, derived from ``result.x``.

    Returns
    -------
    dict
        Keys ``'classical_chi2'``, ``'n_classical_points'``, ``'objective_chi2'``
        and ``'n_points'`` (the points fitted).
    """
    sigma_classical = np.sqrt(np.clip(original['variances'], 0.0, None))
    return {
        'classical_chi2': _compute_weighted_chi2(original['y'], model_curve, sigma_classical),
        'n_classical_points': int(np.sum(original['variances'] > 0.0)),
        'objective_chi2': float(result.chi2),
        'n_points': int(np.size(result.x) if n_points is None else n_points),
    }


def _followed_parameters(models: list) -> list[Parameter]:
    """The parameters that those of `models` follow, directly or through other
    dependencies, but that no model in `models` owns."""
    owned = {id(parameter) for model in models for parameter in model.get_all_parameters()}
    pending = [parameter for model in models for parameter in model.get_all_parameters() if not parameter.independent]
    followed, seen = {}, set()
    while pending:
        parameter = pending.pop()
        if id(parameter) in seen:
            continue
        seen.add(id(parameter))
        for leader in (parameter.dependency_map or {}).values():
            if not isinstance(leader, Parameter):
                continue
            if not leader.independent:
                pending.append(leader)
            if id(leader) not in owned:
                followed[id(leader)] = leader
    return list(followed.values())


def _free_roots(models: list) -> list[Parameter]:
    """Free parameters that parameters of `models` follow but that no model in
    `models` owns: a tie to a model left out of the fit. Leaving them out of the
    fit would hold them fixed; a root that is fixed is so on purpose."""
    return [parameter for parameter in _followed_parameters(models) if parameter.independent and not parameter.fixed]


@functools.lru_cache(maxsize=1)
def _numba_seeder() -> Callable[[int], None] | None:
    """A function seeding numba's own random generator, or None without numba.

    Built on first use, so that importing the library does not import numba.
    """
    try:
        from numba import njit
    except ImportError:
        return None

    @njit
    def seed_numba(seed):
        np.random.seed(seed)

    return seed_numba


@contextlib.contextmanager
def _seeded(seed: int):
    """Seed the generators DREAM draws from; NumPy's global state is put back afterwards.

    BUMPS uses NumPy's global generator and, in its compiled functions,
    numba's. The latter is separate for each thread, so this must be entered in
    the thread that samples.
    """
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        seed_numba = _numba_seeder()
        if seed_numba is not None:
            seed_numba(seed)
        yield
    finally:
        np.random.set_state(state)


def _new_seed() -> int:
    return int(np.random.SeedSequence().generate_state(1)[0] >> 1)


def _trim(state: Any) -> None:
    """Determine the equilibrium of a chain that ended before its buffer was full, from its draws only.

    BUMPS sizes the test by the buffer, so its result would depend on how
    many samples were asked for, not only on those that were drawn.
    """
    held = state.generation
    if held >= state.Ngen:
        return
    history = copy.copy(state)
    history._gen_draws, history._gen_logp = state._gen_draws[:held], state._gen_logp[:held]
    history._good_chains = slice(None)
    state.portion = history.trim_portion() if held > 1 else 0.5
    state.mark_outliers()


class FitScopeError(ValueError):
    """The experiments asked for cannot be fitted together (none selected, or one has no model)."""


class FitPreconditionError(ValueError):
    """A fit that cannot start: the minimizer needs finite bounds some free parameters lack,
    or a free parameter acts on none of the fitted datasets.

    Attributes
    ----------
    parameters : list
        The offending parameters, each once.
    """

    def __init__(self, message: str, parameters: list):
        super().__init__(message)
        self.parameters = parameters


@dataclass
class _FitInput:
    """One dataset (or spin channel) to fit, before zero-variance handling."""

    x: np.ndarray
    y: np.ndarray
    variances: np.ndarray
    model: Model
    label: str
    channel: Any = None
    #: The dataset's own resolution; None smears with the model's.
    resolution_function: ResolutionFunction | None = None
    #: A stored fit function to use when neither a channel nor a resolution
    #: of its own applies (the plain ``DataGroup`` and single-dataset fits).
    fit_func: Callable | None = None


def _curve_ids(data: sc.DataGroup) -> list[str]:
    """The ``<n>`` of every ``Qz_<n>`` coordinate of a ``DataGroup``, in numeric order.

    Curve *k* is paired with model *k* (or dataset *k*) by this order, so it
    follows the key numbers rather than the order the keys were inserted in,
    and ``Qz_10`` comes after ``Qz_2``. Suffixes that are not numbers keep
    their insertion order, after the numbered ones.
    """
    ids = [key[3:] for key in data['coords'].keys() if key.startswith('Qz_')]
    return sorted(ids, key=lambda suffix: (0, int(suffix)) if suffix.isdigit() else (1, 0))


@dataclass
class PreparedFit:
    """Everything one fit run needs, fixed when it is prepared.

    Built by :meth:`MultiFitter.prepare`, the one place that applies the
    zero-variance objective, decides which resolution each fit function is
    bound to, and configures the core fitter. Settings edited afterwards do not
    reach it.

    Attributes
    ----------
    settings : FitSettings | None
        Snapshot of the settings; None for a fitter without settings.
    objective : str
        The resolved zero-variance objective.
    channels : list
        Spin channel per dataset (None when unpolarized); keys polarized results.
    original : list[dict]
        ``x``, ``y``, ``variances`` as measured, all points; for the classical metrics.
    fitted : list[dict]
        ``x``, ``y``, ``weights`` handed to the engine.
    stats : list[dict]
        Zero-variance handling counts per dataset.
    curve_funcs : list[Callable]
        Full-resolution evaluators, for model curves and classical metrics.
    fit_funcs : list[Callable]
        Evaluators bound to the fitted points' resolution, as executed.
    core_fitter : EasyScienceMultiFitter
        The fitter that is executed.
    fit_kwargs : dict
        Method-specific option keyword arguments for the engine.
    added_roots : list[Parameter]
        Free parameters the fitted models follow but do not own (a tie to a
        model left out of the fit), varied so the tie does not hold them fixed.
    experiments : list
        The project experiment behind each dataset (one entry per spin channel
        of a polarized one), set by :meth:`Project.prepare_fit`; empty otherwise.
    skipped : list[str]
        Experiments left out because they have no model (``skip_invalid``).
    """

    settings: FitSettings | None
    objective: str
    channels: list
    original: list[dict]
    fitted: list[dict]
    stats: list[dict]
    curve_funcs: list[Callable]
    fit_funcs: list[Callable]
    core_fitter: EasyScienceMultiFitter
    fit_kwargs: dict
    added_roots: list = field(default_factory=list)
    experiments: list = field(default_factory=list)
    skipped: list = field(default_factory=list)

    @property
    def x(self) -> list[np.ndarray]:
        return [arrays['x'] for arrays in self.fitted]

    @property
    def y(self) -> list[np.ndarray]:
        return [arrays['y'] for arrays in self.fitted]

    @property
    def weights(self) -> list[np.ndarray]:
        return [arrays['weights'] for arrays in self.fitted]

    def call_kwargs(self, **kwargs) -> dict:
        """The engine keyword arguments of this run merged with per-call ones (which win).

        ``minimizer_kwargs`` and scipy's ``options`` inside it are merged key by
        key, so overriding one option keeps the others and the budget.
        """
        merged = copy.deepcopy(self.fit_kwargs)
        explicit = kwargs.pop('minimizer_kwargs', None)
        if explicit:
            prepared = merged.get('minimizer_kwargs', {})
            merged['minimizer_kwargs'] = {**prepared, **explicit}
            if prepared.get('options') and isinstance(explicit.get('options'), dict):
                merged['minimizer_kwargs']['options'] = {**prepared['options'], **explicit['options']}
        merged.update(kwargs)
        return merged

    def execute(self, **kwargs) -> list[FitResults]:
        """Run the fit synchronously; ``kwargs`` go to the core fitter's ``fit``."""
        return self.core_fitter.fit(x=self.x, y=self.y, weights=self.weights, **self.call_kwargs(**kwargs))

    def finalize(self, results: list[FitResults]) -> list[dict]:
        """Objective and classical metrics of a finished run, one dict per dataset.

        The classical metrics are computed from the measured arrays and the
        full-resolution curves, not from the transformed fitted arrays.
        """
        return [
            _classical_metrics_for(original, curve(original['x']), result, n_points=len(fitted['x']))
            for original, fitted, curve, result in zip(self.original, self.fitted, self.curve_funcs, results)
        ]


def _ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator > 0 else None


def _remapped_inputs(inputs: tuple, keys: dict[int, int]) -> tuple:
    """The ``(key, name, channel)`` entries of a run record after experiments were re-keyed."""
    return tuple((None if key is None else keys.get(key), name, channel) for key, name, channel in inputs)


@dataclass(frozen=True)
class FitRun:
    """The record of one completed (or failed, or cancelled) fit, kept by the project.

    It belongs to the run, not to a fitter, so it outlives a change of the
    current model; and it names its datasets, so it can be read after the
    experiments were rearranged.

    Statistics (only for a completed run):

    - ``pooled``: ``objective_chi2`` (the engine's, on the transformed fitted
      points), ``objective_n_points``, ``objective_dof`` (points minus
      :attr:`n_free_parameters`), ``objective_reduced_chi2``; and the same
      four ``classical_*`` values over the measured points with a positive
      variance. A reduced value is None when its dof is not positive.
    - ``per_dataset``, in :attr:`inputs` order: ``objective_chi2``,
      ``objective_n_points``, ``objective_chi2_per_point``, ``classical_chi2``,
      ``classical_n_points``, ``classical_chi2_per_point`` (None without
      points) and ``share_of_objective`` (None when the pooled chi-square is
      zero). The per-dataset objective values add up to the pooled one: the
      engine's per-dataset results are disjoint slices of the pooled residuals.

    A record is history: read it, do not write to it. Being frozen, it
    protects its fields from reassignment, but not the ``pooled`` and
    ``per_dataset`` dictionaries inside them, which are plain and shared with
    every holder of the record. Copy them before changing anything.
    """

    status: str
    completed_at: str
    minimizer: str
    objective: str
    #: ``(experiment key, experiment name, channel)`` per fitted dataset; the key
    #: is None for data that is not (or no longer) a project experiment.
    inputs: tuple
    n_free_parameters: int = 0
    pooled: dict = field(default_factory=dict)
    per_dataset: tuple = ()

    @classmethod
    def from_results(
        cls,
        prepared: PreparedFit,
        results: list[FitResults] | None,
        status: str,
        minimizer: str,
        metrics: list[dict] | None = None,
        inputs: Sequence[tuple] | None = None,
    ) -> 'FitRun':
        """The record of a run; `metrics` is ``prepared.finalize(results)`` when already
        computed, `inputs` the ``(key, name, channel)`` of each dataset (unnamed otherwise)."""
        inputs = tuple(inputs) if inputs else tuple((None, f'dataset {index}', None) for index in range(len(prepared.fitted)))
        completed_at = datetime.datetime.now().isoformat(timespec='seconds')
        if status != 'completed' or not results:
            return cls(status, completed_at, minimizer, prepared.objective, inputs)
        n_free = int(results[0].n_pars)
        per_dataset = [
            {
                'objective_chi2': metric['objective_chi2'],
                'objective_n_points': metric['n_points'],
                'objective_chi2_per_point': _ratio(metric['objective_chi2'], metric['n_points']),
                'classical_chi2': metric['classical_chi2'],
                'classical_n_points': metric['n_classical_points'],
                'classical_chi2_per_point': _ratio(metric['classical_chi2'], metric['n_classical_points']),
            }
            for metric in (metrics if metrics is not None else prepared.finalize(results))
        ]
        pooled = {}
        for kind, points in (('objective', 'objective_n_points'), ('classical', 'classical_n_points')):
            chi2 = float(sum(entry[f'{kind}_chi2'] for entry in per_dataset))
            n_points = int(sum(entry[points] for entry in per_dataset))
            pooled[f'{kind}_chi2'] = chi2
            pooled[f'{kind}_n_points'] = n_points
            pooled[f'{kind}_dof'] = n_points - n_free
            pooled[f'{kind}_reduced_chi2'] = _ratio(chi2, n_points - n_free)
        for entry in per_dataset:
            entry['share_of_objective'] = _ratio(entry['objective_chi2'], pooled['objective_chi2'])
        return cls(status, completed_at, minimizer, prepared.objective, inputs, n_free, pooled, tuple(per_dataset))

    def remapped(self, keys: dict[int, int]) -> 'FitRun':
        """This record after experiments were re-keyed (old key -> new key; a removed one -> None)."""
        return dataclasses.replace(self, inputs=_remapped_inputs(self.inputs, keys))


@dataclass(frozen=True)
class SampleRun:
    """The record of a Bayesian sampling run and its extensions, as currently viewed.

    Built by :meth:`MultiFitter.sample_run` and kept by the project as
    :attr:`Project.last_sample`. Like :class:`FitRun` it is history: read it,
    do not write to it.
    """

    #: ``'completed'``, or ``'cancelled'`` when the latest run or extension was stopped.
    status: str
    completed_at: str
    #: ``(experiment key, experiment name, channel)`` per dataset, as :attr:`FitRun.inputs`.
    inputs: tuple
    #: The :class:`~easyreflectometry.fit_settings.SamplingSettings` of the run, with the seed it used.
    settings: dict
    #: ``{'requested', 'generations', 'seed', 'stopped'}`` per extension.
    extensions: tuple
    #: Over the run and its extensions, burn-in included.
    generations_run: int
    n_parameters: int
    #: Before the outlier test.
    n_chains: int
    stored_generations: int
    thinning: int
    discard: int
    discard_is_automatic: bool
    burn_detected: bool
    view_thin: int
    outliers: str
    dropped_chains: int
    n_draws: int
    acceptance_rate: float | None
    credible_level: float
    #: ``{'unique_name', 'median', 'mean', 'sd', 'lower', 'upper'}`` per parameter.
    parameters: tuple
    #: :meth:`SamplingDiagnostics.to_dict() <easyreflectometry.analysis.diagnostics.SamplingDiagnostics.to_dict>`.
    diagnostics: dict

    def remapped(self, keys: dict[int, int]) -> 'SampleRun':
        """This record after experiments were re-keyed (old key -> new key; a removed one -> None)."""
        return dataclasses.replace(self, inputs=_remapped_inputs(self.inputs, keys))


@dataclass
class _Chain:
    """What a fitter keeps of its latest sampling run, besides the core ``Sampler``."""

    inputs: list[_FitInput]
    parameters: list[Parameter]
    param_names: list[str]
    settings: SamplingSettings
    snapshot: list
    generations_run: int = 0
    #: Generations of burn-in, fewer than asked for when the run was stopped in it.
    burn_in: int = 0
    extensions: list[dict] = field(default_factory=list)
    stopped: bool = False
    completed_at: str = ''
    selection: ChainSelection = ChainSelection()

    @property
    def models(self) -> list[Model]:
        return list({id(item.model): item.model for item in self.inputs}.values())


class MultiFitter:
    def __init__(self, *args: Model, objective: str = 'hybrid'):
        r"""A convenience class for the :py:class:`easyscience.Fitting.Fitting`
        which will populate the :py:class:`sc.DataGroup` appropriately
        after the fitting is performed.

        Parameters
        ----------
        *args : Model
            Reflectometry model(s).
        objective : str, optional
            Zero-variance handling strategy. One of
            ``'hybrid'`` (default, Mighell for zero-variance, WLS otherwise),
            ``'mighell'`` (Mighell transform for all points),
            ``'legacy_mask'`` (drop zero-variance points),
            ``'auto'`` (alias for ``'hybrid'``). By default, 'hybrid'.
        """

        self._fit_func = [_bind_fit_func(m.interface.fit_func, m.unique_name) for m in args]
        self._models = args
        self.easy_science_multi_fitter = self._build_easy_science_fitter(args, self._fit_func)
        self._fit_results: list[FitResults] | None = None
        self._classical_fit_metrics: list[dict] | None = None
        self._objective = _validate_objective(objective)
        self._sampler: Sampler | None = None
        self._chain: _Chain | None = None
        # Set by `for_experiments`: the datasets the fit functions correspond
        # to, and the spin channel each one is evaluated on (None = unpolarized).
        self.fit_datasets: list[DataSet1D] = []
        self.fit_channels: list[Any] = []
        # Names of the experiments `Project.prepare_sample(skip_invalid=True)`
        # left out (no model in the project); empty otherwise.
        self.skipped: list[str] = []
        # Optional zero-argument callable returning the ``constraints_factory``
        # for the next fit (or ``None``). ``Project.fitter`` binds it to
        # ``Project.build_constraints_factory`` so inequality constraints
        # registered on the project are applied without passing them
        # explicitly; an explicit ``constraints_factory=`` argument wins.
        self.constraints_factory_provider: Callable[[], Callable | None] | None = None
        # The settings runs are prepared from (a snapshot is taken per run).
        # None: the stored core fitter's own minimizer, tolerance and budget.
        self.settings: FitSettings | None = None

    def _build_easy_science_fitter(self, models, fit_funcs, keep_owner: bool = False) -> EasyScienceMultiFitter:
        """Build the EasyScience fitter, with its raw ``fit`` honouring constraints.

        :meth:`for_experiments` documents that the caller drives
        ``easy_science_multi_fitter.fit(...)`` directly (e.g. a GUI worker
        thread), which would bypass :meth:`_constraints` and silently fit an
        unconstrained problem. The returned fitter routes that path through
        the constraints machinery: :attr:`constraints_factory_provider` is
        resolved at call time (and in the calling thread — the shim's context
        variable is thread-local), and non-BUMPS engines are rejected rather
        than silently dropping the constraints.

        The stored fitter refers to its owner weakly (the owner holds it). A
        prepared run's fitter (``keep_owner``) holds it strongly: the caller may
        keep only the run, and the constraints need the owner at execution.
        """
        fitter = _ConstrainedEasyScienceMultiFitter(models, fit_funcs)
        fitter._constraints_owner = (lambda: self) if keep_owner else weakref.ref(self)
        return fitter

    def _resolve_constraints_factory(self, explicit: Callable | None) -> Callable | None:
        if explicit is not None:
            return explicit
        if self.constraints_factory_provider is not None:
            return self.constraints_factory_provider()
        return None

    @contextlib.contextmanager
    def _constraints(self, explicit: Callable | None, fitter: EasyScienceMultiFitter | None = None):
        """Make any inequality constraints active for the duration of the block.

        The penalties are attached to the BUMPS problem as it is built (see
        :mod:`easyreflectometry._bumps_constraints`); nothing is handed to the
        core as a keyword. Engines that cannot enforce the constraints are
        rejected rather than left to fit an unconstrained problem.

        Parameters
        ----------
        explicit : Callable | None
            Factory passed to the fit call, or None to use
            :attr:`constraints_factory_provider`.
        fitter : EasyScienceMultiFitter | None, optional
            The fitter whose minimizer is about to run, when it is not this
            one's — ``fit_polarized`` builds its own. By default, None.
        """
        factory = self._resolve_constraints_factory(explicit)
        if factory is not None:
            minimizer = (fitter or self.easy_science_multi_fitter).minimizer
            package = getattr(minimizer, 'package', None)
            if package != 'bumps':
                raise ValueError(NON_BUMPS_ERROR.format(package=package))
        with _constraints_applied(factory):
            yield

    @staticmethod
    def _keep_constraints_on_extend(sampler: Sampler, factory: Callable | None) -> None:
        """Re-enter the constraints context around ``sampler.extend()``.

        The factory is current only for the duration of the sampling call that
        built the problem; without this a continued chain would silently sample
        an unpenalised posterior.
        """
        if factory is None:
            return
        original = sampler.extend

        @functools.wraps(original)
        def extend(*args, **kwargs):
            with _constraints_applied(factory):
                return original(*args, **kwargs)

        sampler.extend = extend

    @classmethod
    def for_experiments(
        cls,
        experiments: list[DataSet1D | PolarizedDataSet],
        objective: str = 'hybrid',
        constraints_factory_provider: Callable[[], Callable | None] | None = None,
    ) -> 'MultiFitter':
        """Build a fitter for a mixed list of unpolarized and polarized experiments.

        Every experiment contributes one fit function per dataset: an ordinary
        experiment one, a polarized experiment one per measured spin channel,
        each evaluating that channel's spin cross-section against the single
        model the channels share. Structural parameters are therefore common to
        all channels and the magnetic ones are constrained by all of them at
        once, exactly as in :meth:`fit_polarized` — but here several experiments
        (and several models) can be fitted together, which is what an
        application's "fit everything that is loaded" action needs.

        The resulting fitter is *not* run. :meth:`prepare` (with no inputs)
        prepares a run over :attr:`fit_datasets`, which a GUI can then execute
        from a worker thread. Each fit function is bound to its dataset's own
        resolution. Inequality constraints are resolved at execution through
        :attr:`constraints_factory_provider` — pass ``constraints_factory_provider``
        (e.g. ``project.build_constraints_factory``) or set the attribute
        before fitting; with none set, no inequality constraints are enforced.

        The fitter starts from the core defaults (minimizer, tolerance, budget)
        unless :attr:`settings` is set, as :meth:`Project.prepare_fit` does.

        Parameters
        ----------
        experiments : list[DataSet1D | PolarizedDataSet]
            The loaded experiments, in the order they should be fitted.
        objective : str, optional
            Zero-variance handling strategy, see :meth:`__init__`. By default, 'hybrid'.
        constraints_factory_provider : Callable[[], Callable | None] | None, optional
            Zero-argument callable returning the ``constraints_factory`` for
            the next fit, typically ``project.build_constraints_factory``;
            stored as :attr:`constraints_factory_provider`. By default, None
            (no inequality constraints are applied).

        Returns
        -------
        MultiFitter
            Fitter whose ``easy_science_multi_fitter`` has one fit function per
            entry of ``fit_datasets``, with ``fit_channels`` holding the
            matching :class:`PolarizationChannel` (``None`` when unpolarized).
        """
        if not experiments:
            raise ValueError('At least one experiment is required to build a fitter.')

        models: list[Model] = []
        datasets: list[DataSet1D] = []
        channels: list[Any] = []
        for experiment in experiments:
            model = experiment.model
            if model is None:
                raise ValueError(f"Experiment '{getattr(experiment, 'name', experiment)}' has no model to fit.")
            # `in` would compare models by value; identity is what matters here.
            if not any(model is known for known in models):
                models.append(model)
            experiment_channels = getattr(experiment, 'available_channels', None)
            if experiment_channels is None:
                datasets.append(experiment)
                channels.append(None)
                continue
            for channel in experiment_channels:
                datasets.append(experiment[channel])
                channels.append(channel)

        fitter = cls(*models, objective=objective)
        fitter.fit_datasets = datasets
        fitter.fit_channels = channels
        # Bound with every point's resolution; `prepare` rebinds for a subset.
        fitter._fit_func = [fitter._bind(item, item.resolution_function) for item in fitter._experiment_inputs()]
        fitter.easy_science_multi_fitter = fitter._build_easy_science_fitter(models, fitter._fit_func)
        fitter.constraints_factory_provider = constraints_factory_provider
        return fitter

    def _experiment_inputs(self) -> list[_FitInput]:
        """One input per entry of :attr:`fit_datasets`."""
        inputs = []
        for dataset, channel in zip(self.fit_datasets, self.fit_channels):
            name = getattr(dataset, 'name', None) or 'dataset'
            inputs.append(
                _FitInput(
                    x=np.asarray(dataset.x),
                    y=np.asarray(dataset.y),
                    variances=np.asarray(dataset.ye),
                    model=dataset.model,
                    label=name if channel is None else f'{name} channel {channel.value}',
                    channel=channel,
                    resolution_function=getattr(dataset, 'resolution_function', None),
                )
            )
        return inputs

    def _datagroup_inputs(self, data: sc.DataGroup) -> tuple[list[str], list[_FitInput]]:
        """Inputs for the reflectivity curves of a ``DataGroup``.

        For a fitter built with the models, curve *k* belongs to model *k* and
        is smeared with that model's resolution. For a fitter built with
        :meth:`for_experiments`, curve *k* belongs to entry *k* of
        :attr:`fit_datasets` (one per dataset, one per spin channel of a
        polarized experiment) and keeps that dataset's model, channel and own
        resolution; only the arrays come from the ``DataGroup``.

        Curves are taken in the order of their ``Qz_<n>`` numbers, not of the
        ``DataGroup``'s insertion order (see :func:`_curve_ids`).
        """
        refl_nums = _curve_ids(data)
        if self.fit_datasets:
            experiment_inputs = self._experiment_inputs()
            if len(refl_nums) != len(experiment_inputs):
                raise ValueError(
                    f'The DataGroup holds {len(refl_nums)} reflectivity curve(s) but the fitter was built for '
                    f'{len(experiment_inputs)} dataset(s); pass one curve per dataset (per spin channel of a '
                    'polarized experiment), in the same order, or call without a DataGroup.'
                )
            inputs = [
                dataclasses.replace(
                    item,
                    x=data['coords'][f'Qz_{i}'].values,
                    y=data['data'][f'R_{i}'].values,
                    variances=data['data'][f'R_{i}'].variances,
                    label=f'reflectivity {i}',
                )
                for item, i in zip(experiment_inputs, refl_nums)
            ]
            return refl_nums, inputs
        inputs = [
            _FitInput(
                x=data['coords'][f'Qz_{i}'].values,
                y=data['data'][f'R_{i}'].values,
                variances=data['data'][f'R_{i}'].variances,
                model=self._models[index],
                label=f'reflectivity {i}',
                fit_func=self._fit_func[index],
            )
            for index, i in enumerate(refl_nums)
        ]
        return refl_nums, inputs

    @staticmethod
    def _bind(item: _FitInput, resolution_function: ResolutionFunction | None = None) -> Callable:
        """The fit function of one input, bound to ``resolution_function``.

        With neither a channel nor a resolution of its own, an input carrying a
        stored fit function uses it, so a plain fit reuses the stored core fitter.
        """
        if item.fit_func is not None and item.channel is None and resolution_function is None:
            return item.fit_func
        func = item.model.interface.fit_func_for(channel=item.channel, resolution_function=resolution_function)
        return _bind_fit_func(func, item.model.unique_name)

    def _resolve_objective(self, objective: str | None, settings: FitSettings | None) -> str:
        if objective is not None:
            return _validate_objective(objective)
        if settings is not None:
            return _validate_objective(settings.objective)
        return self._objective

    def prepare(
        self,
        inputs: list[_FitInput] | None = None,
        *,
        objective: str | None = None,
        action: str = 'fitting',
        extra_warning: str = '',
    ) -> PreparedFit:
        """Prepare one fit run: zero-variance handling, bindings, configured core fitter.

        This is the only place those rules are applied; :meth:`fit`,
        :meth:`fit_single_data_set_1d`, :meth:`fit_polarized`,
        :meth:`mcmc_sample` and an application's worker all run what it returns.
        Preparing never changes this fitter, so preparing again (with another
        objective, say) starts from the measured data each time. It changes
        parameters in one case only: for LMFit ``leastsq``, a free parameter
        starting on a bound is moved just inside it (reported as a warning).

        Parameters
        ----------
        inputs : list[_FitInput] | None, optional
            Datasets to fit. By default the :attr:`fit_datasets` set by
            :meth:`for_experiments`.
        objective : str | None, optional
            Zero-variance objective; by default the settings' or this fitter's.
        action : str, optional
            Verb for the zero-variance warnings. By default, 'fitting'.
        extra_warning : str, optional
            Sentence appended to the Mighell warnings. By default, ''.

        Returns
        -------
        PreparedFit
            The run, ready to execute.

        Raises
        ------
        ValueError
            If the settings are invalid (however they were edited), or
            ``legacy_mask`` leaves a dataset without points.
        FitPreconditionError
            If a free parameter's bounds are unusable for the minimizer, or a
            model's free resolution percentage acts on none of its datasets.

        Note
        ----
        The run owns copies of the measured arrays, so editing a dataset
        afterwards changes neither what it fits nor its metrics. Model
        parameters and constraints stay live: they are what the fit changes.
        """
        if inputs is None:
            inputs = self._experiment_inputs()
        if not inputs:
            raise ValueError('Nothing to fit: no datasets were given.')
        settings = copy.deepcopy(self.settings)
        if settings is not None:
            settings.validate()
        obj = self._resolve_objective(objective, settings)

        original, fitted, stats, fit_funcs, curve_funcs, models = [], [], [], [], [], []
        for item in inputs:
            x_vals, y_vals, variances = np.array(item.x), np.array(item.y), np.array(item.variances)
            x_out, y_eff, weights, item_stats = _prepare_fit_arrays(x_vals, y_vals, variances, obj)
            _emit_array_prep_warnings(item_stats, y_vals, item.label, action=action, extra=extra_warning)
            if obj == 'legacy_mask' and len(x_out) == 0:
                raise ValueError(f'Cannot fit {item.label}: all points have zero variance.')
            original.append({'x': x_vals, 'y': y_vals, 'variances': variances})
            fitted.append({'x': x_out, 'y': y_eff, 'weights': weights})
            stats.append(item_stats)
            # `legacy_mask` drops points: a per-point resolution must drop the
            # same ones, so the fitted function is bound to the subset while
            # the curve function keeps every point.
            fitted_resolution = _resolution_for_fitted_points(item.resolution_function, x_vals, y_vals, variances, obj)
            fit_funcs.append(self._bind(item, fitted_resolution))
            curve_funcs.append(
                fit_funcs[-1] if fitted_resolution is item.resolution_function else self._bind(item, item.resolution_function)
            )
            if not any(item.model is known for known in models):
                models.append(item.model)

        self._check_resolution_in_use(inputs, models)
        roots = _free_roots(models)
        core_fitter = self._core_fitter_for(models, fit_funcs, settings, roots)
        self._check_fit_preconditions(core_fitter)
        self._move_bound_starts_inside(core_fitter)
        return PreparedFit(
            settings=settings,
            objective=obj,
            channels=[item.channel for item in inputs],
            original=original,
            fitted=fitted,
            stats=stats,
            curve_funcs=curve_funcs,
            fit_funcs=fit_funcs,
            core_fitter=core_fitter,
            fit_kwargs=settings.engine_kwargs(n_free=self._free_count(core_fitter)) if settings is not None else {},
            added_roots=roots,
        )

    def _core_fitter_for(self, models: list, fit_funcs: list[Callable], settings: FitSettings | None, roots: list = ()):
        """The core fitter a prepared run executes.

        Without settings, a run over exactly the stored fit functions uses the
        stored core fitter, as direct configuration of it (notebooks, tests)
        expects; any other run gets a fresh one carrying the stored minimizer,
        tolerance and budget.
        """
        if (
            settings is None
            and not roots
            and len(fit_funcs) == len(self._fit_func)
            and all(a is b for a, b in zip(fit_funcs, self._fit_func))
        ):
            return self.easy_science_multi_fitter
        fit_objects = [*models, EasyList(*roots)] if roots else list(models)
        core_fitter = self._build_easy_science_fitter(fit_objects, fit_funcs, keep_owner=True)
        if settings is not None:
            settings.configure(core_fitter)
        else:
            stored = self.easy_science_multi_fitter
            core_fitter.switch_minimizer(stored.minimizer.enum)
            core_fitter.tolerance = stored.tolerance
            core_fitter.max_evaluations = stored.max_evaluations
        return core_fitter

    @staticmethod
    def _check_fit_preconditions(core_fitter) -> None:
        """Refuse a run whose minimizer needs finite bounds that some free parameter lacks.

        Checked before any engine call, over the unique free independent
        parameters. Ordered bounds and a value inside them need no check here:
        ``Parameter`` refuses anything else.
        """
        minimizer = getattr(core_fitter, 'minimizer', None)
        enum = getattr(minimizer, 'enum', None)
        if not isinstance(enum, Minimizers) or not requires_finite_bounds(enum):
            return  # also: a stand-in fitter (tests) has nothing to check
        unbounded, seen = [], set()
        for parameter in core_fitter.fit_object.get_free_parameters():
            if id(parameter) not in seen and not (np.isfinite(parameter.min) and np.isfinite(parameter.max)):
                unbounded.append(parameter)
            seen.add(id(parameter))
        if unbounded:
            names = ', '.join(f"'{parameter.display_name}'" for parameter in unbounded)
            raise FitPreconditionError(
                f'{enum.name} requires finite bounds on all free parameters; {names} have none.', unbounded
            )

    @staticmethod
    def _free_count(core_fitter) -> int:
        """Number of distinct free parameters the core fitter varies."""
        return len({id(parameter) for parameter in core_fitter.fit_object.get_free_parameters()})

    @staticmethod
    def _check_resolution_in_use(inputs: list[_FitInput], models: list) -> None:
        """Refuse a run that would vary a model's resolution percentage that acts on none of its datasets.

        A model's percentage (`Model.resolution`) smears only the inputs of
        the run without a resolution of their own; one that every input
        replaces with its measured resolution, and that no other parameter of
        the run depends on, cannot be constrained by the data.
        """
        unused, owners = [], []
        for model in models:
            parameter = getattr(model, 'resolution', None)
            if parameter is None or parameter.fixed or not parameter.independent:
                continue
            if any(item.model is model and item.resolution_function is None for item in inputs):
                continue
            if any(
                parameter is source
                for known in models
                for dependent in known.get_all_parameters()
                if not dependent.independent
                for source in dependent.dependency_map.values()
            ):
                continue
            unused.append(parameter)
            owners.append(f"'{model.name}'")
        if unused:
            names = ', '.join(owners)
            raise FitPreconditionError(
                f'The resolution of {names} is free, but every dataset fitted with it uses its own measured '
                'resolution, so the data cannot constrain it. Fix it, or use the constant resolution for a dataset.',
                unused,
            )

    @staticmethod
    def _move_bound_starts_inside(core_fitter) -> None:
        """Start lmfit ``leastsq`` parameters that sit on a bound just inside it.

        ``leastsq`` maps a bounded parameter through a transform whose
        derivative vanishes at the bound (a sine between two bounds, a square
        root beside one), so a parameter starting there is not moved and the
        fit can stall with the rest far from the minimum. A previous fit that
        ended on a bound leaves exactly this state behind, so refitting can end
        worse than the answer just found. Starting
        :data:`LEASTSQ_BOUND_OFFSET` of the range inside is enough (see
        ``tests/integration/convergence/reference.md``); the move is reported.
        A parameter with a bound on one side only has no range to scale the
        move by: it is reported, not moved.
        """
        enum = getattr(getattr(core_fitter, 'minimizer', None), 'enum', None)
        if not isinstance(enum, Minimizers) or (enum.package, enum.method) != ('lm', 'leastsq'):
            return
        moved, on_bound = [], []
        for parameter in {id(p): p for p in core_fitter.fit_object.get_free_parameters()}.values():
            span = parameter.max - parameter.min
            tolerance = 1e-6 * span if np.isfinite(span) else 0.0
            at_min = np.isfinite(parameter.min) and parameter.value - parameter.min <= tolerance
            at_max = np.isfinite(parameter.max) and parameter.max - parameter.value <= tolerance
            if not (at_min or at_max):
                continue
            if np.isfinite(span) and span > 0:
                step = LEASTSQ_BOUND_OFFSET * span
                parameter.value = parameter.min + step if at_min else parameter.max - step
                moved.append(f"'{parameter.display_name}'")
            else:
                on_bound.append(f"'{parameter.display_name}'")
        if moved:
            warnings.warn(
                f'{", ".join(moved)} start on a bound, where LMFit leastsq cannot move them; they start '
                f'{LEASTSQ_BOUND_OFFSET:g} of their range inside it.',
                UserWarning,
            )
        if on_bound:
            warnings.warn(
                f'{", ".join(on_bound)} start on a bound. LMFit leastsq may not move such a parameter; '
                'move it away from its bound or use LMFit_scipy_least_squares or a BUMPS minimizer.',
                UserWarning,
            )

    def fit(
        self,
        data: sc.DataGroup,
        id: int = 0,
        objective: str | None = None,
        constraints_factory: Callable | None = None,
    ) -> sc.DataGroup:
        """Perform the fitting and populate the DataGroups with the result.

        On a fitter built with the models, curve *k* (the *k*-th ``Qz_<n>``
        by number) is fitted with model *k* and its resolution. On a fitter
        built with :meth:`for_experiments`, curve *k* is fitted as entry *k*
        of :attr:`fit_datasets`: that dataset's model, spin channel and own
        resolution, with the arrays taken from the ``DataGroup``. Each
        curve's model curve, SLD profile and model are written back for that
        curve's own model.

        Parameters
        ----------
        data : sc.DataGroup
            DataGroup to be fitted to and populated. For a
            :meth:`for_experiments` fitter it holds one curve per entry of
            :attr:`fit_datasets` (one per spin channel of a polarized
            experiment), in the same order.
        id : int, optional
            Unused parameter kept for backward compatibility. By default, 0.
        objective : str | None, optional
            Per-call override for the zero-variance objective.
            If ``None``, uses the instance default set at construction. By default, None.
        constraints_factory : Callable | None, optional
            Inequality constraints to enforce (BUMPS engines only); see
            :mod:`easyreflectometry.inequality_constraints`. Defaults to what
            :attr:`constraints_factory_provider` returns. By default, None.

        Returns
        -------
        sc.DataGroup
            A new DataGroup with fitted model curves, SLD profiles, and fit statistics.

        Raises
        ------
        ValueError
            On a :meth:`for_experiments` fitter, when the number of curves
            differs from the number of entries of :attr:`fit_datasets`.
        """
        refl_nums, inputs = self._datagroup_inputs(data)
        prepared = self.prepare(inputs, objective=objective)
        with self._constraints(constraints_factory, fitter=prepared.core_fitter):
            result = prepared.execute()
        self.record_fit_results(result, prepared.finalize(result))
        new_data = data.copy()
        for i, _ in enumerate(result):
            id = refl_nums[i]
            model = inputs[i].model
            model_curve = prepared.curve_funcs[i](data['coords'][f'Qz_{id}'].values)
            new_data[f'R_{id}_model'] = sc.array(dims=[f'Qz_{id}'], values=model_curve)
            sld_profile = model.interface.sld_profile(model.unique_name)
            new_data[f'SLD_{id}'] = sc.array(dims=[f'z_{id}'], values=sld_profile[1] * 1e-6, unit=sc.Unit('1/angstrom') ** 2)
            if 'attrs' in new_data:
                new_data['attrs'][f'R_{id}_model'] = {'model': sc.scalar(model.as_dict())}
            new_data['coords'][f'z_{id}'] = sc.array(
                dims=[f'z_{id}'],
                values=sld_profile[0],
                unit=(1 / new_data['coords'][f'Qz_{id}'].unit).unit,
            )
        new_data['objective_chi2'] = self.objective_chi2
        new_data['objective_reduced_chi'] = self.objective_reduced_chi
        new_data['classical_chi2'] = self.classical_chi2
        new_data['classical_reduced_chi'] = self.classical_reduced_chi
        new_data['reduced_chi'] = self.objective_reduced_chi
        new_data['success'] = all(item.success for item in result)
        return new_data

    def fit_single_data_set_1d(
        self,
        data: DataSet1D,
        objective: str | None = None,
        constraints_factory: Callable | None = None,
    ) -> FitResults:
        """Perform fitting on a single 1D dataset.

        Parameters
        ----------
        data : DataSet1D
            The 1D dataset to fit. Note that ``data.ye`` stores
            variances (σ²), not standard deviations.
        objective : str | None, optional
            Per-call override for the zero-variance objective.
            If ``None``, uses the instance default set at construction. By default, None.
        constraints_factory : Callable | None, optional
            Inequality constraints to enforce (BUMPS engines only). Defaults
            to what :attr:`constraints_factory_provider` returns. By default, None.

        Returns
        -------
        FitResults
            Fit results from the minimizer.

        Note
        ----
        When ``data`` carries its own ``resolution_function`` the fit is
        smeared with it rather than with the model's.
        """
        item = _FitInput(
            x=np.asarray(data.x),
            y=np.asarray(data.y),
            variances=np.asarray(data.ye),
            model=self._models[0],
            label='single-dataset fit',
            resolution_function=getattr(data, 'resolution_function', None),
            fit_func=self._fit_func[0],
        )
        prepared = self.prepare([item], objective=objective)
        with self._constraints(constraints_factory, fitter=prepared.core_fitter):
            result = prepared.execute()[0]
        self.record_fit_results([result], prepared.finalize([result]))
        return result

    def fit_polarized(
        self,
        data: PolarizedDataSet,
        objective: str | None = None,
        constraints_factory: Callable | None = None,
    ) -> dict[str, FitResults]:
        """Fit all measured spin channels of a polarized experiment simultaneously.

        Each channel dataset gets its own fit function evaluating the
        corresponding spin cross-section, while every channel shares the single
        model — so structural parameters (thickness, roughness, nuclear SLD,
        scale, background) are common, and the magnetic parameters
        (`rho_m`/`theta_m`) are constrained by all channels at once. The refl1d
        backend computes all four cross-sections in one kernel evaluation and
        caches them per iteration, so fitting N channels costs about as much as
        fitting one.

        Parameters
        ----------
        data : PolarizedDataSet
            The polarized experiment (its model must be the model this fitter
            was constructed with). Note that per-channel ``ye`` stores
            variances (σ²), not standard deviations.
        objective : str | None, optional
            Per-call override for the zero-variance objective.
            If ``None``, uses the instance default set at construction. By default, None.
        constraints_factory : Callable | None, optional
            Inequality constraints to enforce (BUMPS engines only); see
            :mod:`easyreflectometry.inequality_constraints`. Defaults to what
            :attr:`constraints_factory_provider` returns. By default, None.

        Returns
        -------
        dict[str, FitResults]
            Fit results per channel, keyed 'pp', 'pm', 'mp', 'mm' (measured
            channels only, in that order).

        Note
        ----
        Unlike :meth:`for_experiments`, this method does not populate
        :attr:`fit_datasets` / :attr:`fit_channels` — those are set only by the
        caller-driven, `for_experiments`-built flow.
        """
        if len(self._models) != 1:
            raise ValueError('Polarized fitting requires a MultiFitter constructed with exactly one model.')
        model = self._models[0]
        if data.model is not model:
            raise ValueError('PolarizedDataSet.model must be the model this fitter was constructed with.')
        inputs = []
        for channel in data.available_channels:
            dataset = data[channel]
            if dataset.model is not model:
                raise ValueError(f"The '{channel.value}' channel dataset is bound to a different model than the fitter's.")
            inputs.append(
                _FitInput(
                    x=np.asarray(dataset.x),
                    y=np.asarray(dataset.y),
                    variances=np.asarray(dataset.ye),
                    model=model,
                    label=f'channel {channel.value}',
                    channel=channel,
                    resolution_function=getattr(dataset, 'resolution_function', None),
                )
            )
        prepared = self.prepare(inputs, objective=objective)
        with self._constraints(constraints_factory, fitter=prepared.core_fitter):
            results = prepared.execute()
        # All channels are fitted against one parameter vector (the shared model),
        # so `result.n_pars` is identical across `results`; `reduced_chi` and
        # `classical_reduced_chi` rely on that invariant.
        self.record_fit_results(results, prepared.finalize(results))
        return {channel.value: result for channel, result in zip(prepared.channels, results)}

    def mcmc_sample(
        self,
        data: sc.DataGroup | None = None,
        samples: int | None = None,
        burn: int | None = None,
        thin: int | None = None,
        population: int | None = None,
        objective: str | None = None,
        initializer: str | None = None,
        progress_callback: Callable[..., Any] | None = None,
        abort_test: Callable[[], bool] | None = None,
        constraints_factory: Callable | None = None,
        *,
        seed: int | None = None,
    ) -> dict:
        """Run Bayesian MCMC sampling on reflectometry data using the DREAM sampler.

        Requires that the minimizer is a BUMPS instance (i.e. the minimizer was
        switched to ``Minimizers.Bumps``).

        ``samples``, ``burn``, ``thin``, ``population``, ``initializer`` and
        ``seed`` default to the fitter's settings
        (:attr:`FitSettings.sampling <easyreflectometry.fit_settings.FitSettings.sampling>`),
        or to those of a new
        :class:`~easyreflectometry.fit_settings.SamplingSettings` when it has none.

        :param data: DataGroup with reflectivity data. May be left out for a
            fitter built with :meth:`for_experiments`: the sampler then runs
            on :attr:`fit_datasets`, each dataset (each spin channel of a
            polarized experiment) smeared with its own resolution, exactly as
            :meth:`prepare` fits them. With a ``DataGroup`` and such a fitter,
            curve *k* must be dataset *k*; its arrays are sampled with that
            dataset's model, channel and resolution.
        :param samples: Draws to run over all chains, before thinning. BUMPS
            advances in blocks of 10 generations, so it may run a few more.
        :param burn: Burn-in generations, run and discarded first. More is
            discarded when BUMPS finds that equilibrium was reached only later.
        :param thin: Store every ``thin``-th generation only.
        :param population: Chains per free parameter. DREAM needs at least
            :data:`MIN_CHAINS` chains in all.
        :param objective: Zero-variance handling strategy.
        :param initializer: DREAM population initializer. One of ``'eps'``,
            ``'cov'``, ``'lhs'``, or ``'random'``.
        :param progress_callback: Optional callback for progress updates during
            sampling.
        :param abort_test: Optional callable returning ``True`` to abort sampling.
            A stopped run returns the draws so far; one stopped during
            burn-in has burn-in draws only, and :meth:`sample_run` says so.
        :param constraints_factory: Inequality constraints to enforce (see
            :mod:`easyreflectometry.inequality_constraints`); the posterior is
            penalised in the infeasible region. Defaults to what
            :attr:`constraints_factory_provider` returns.
        :param seed: Random seed. The same seed, settings and starting values
            give the same draws, unless another thread draws from
            ``numpy.random`` during the run.
        :return: Dictionary with keys ``'draws'``, ``'param_names'``, ``'state'``
            and ``'logp'``, ``'posterior'`` (the same draws as
            :class:`~easyreflectometry.analysis.bayesian.PosteriorResults`),
            ``'seed'`` (the seed used) and ``'stopped'``.
        :raises RuntimeError: If the current minimizer is not a BUMPS instance.
        :raises ValueError: Without ``data`` on a fitter not built with
            :meth:`for_experiments`, with a ``DataGroup`` whose curve count
            differs from the fitter's datasets, for an invalid setting, when
            there are too few chains or no free parameter, or when the
            thinning would store nothing after the burn-in.

        The sampler reads none of the generic settings (tolerance, budget):
        only the minimizer, which must be a BUMPS one.

        The parameters have the values they started with again when this
        returns or raises. The chain is kept: continue it with
        :meth:`mcmc_extend` and choose which of its draws to use with
        :meth:`select_posterior`::

            fitter.mcmc_sample(data, samples=2000, burn=500)
            longer = fitter.mcmc_extend(8000)
        """
        # Checked before preparing, so a wrong engine is reported before any data warnings.
        minimizer = self.settings.minimizer if self.settings is not None else self.easy_science_multi_fitter.minimizer
        if getattr(minimizer, 'package', None) != 'bumps':
            raise RuntimeError(
                'Bayesian sampling requires a BUMPS minimizer. Select one first, e.g. '
                '``project.minimizer = Minimizers.Bumps_simplex`` or '
                '``fitter.switch_minimizer(Minimizers.Bumps_simplex)``.'
            )
        given = {
            'samples': samples,
            'burn': burn,
            'thin': thin,
            'population': population,
            'initializer': initializer,
            'seed': seed,
        }
        settings = self.settings.sampling if self.settings is not None else SamplingSettings()
        settings = dataclasses.replace(settings, **{name: value for name, value in given.items() if value is not None})
        settings.validate()
        if settings.seed is None:
            settings.seed = _new_seed()
        obj = self._resolve_objective(objective, self.settings)
        if data is None:
            if not self.fit_datasets:
                raise ValueError('mcmc_sample needs a DataGroup unless the fitter was built with MultiFitter.for_experiments.')
            inputs = self._experiment_inputs()
        else:
            _, inputs = self._datagroup_inputs(data)
        # Copies: the chain and its bands belong to the data as they are now.
        inputs = [
            dataclasses.replace(item, x=np.array(item.x), y=np.array(item.y), variances=np.array(item.variances))
            for item in inputs
        ]
        for item in inputs:
            if obj != 'mighell' and np.all(np.asarray(item.variances) <= 0.0):
                raise ValueError(
                    f'Cannot run Bayesian sampling on {item.label}: all points have zero variance. '
                    'The likelihood is undefined without measurement uncertainties. Supply uncertainties, '
                    "or explicitly opt in to the Mighell transform with objective='mighell' "
                    '(a chi-square bias correction, not a true likelihood).'
                )
        prepared = self.prepare(
            inputs,
            objective=obj,
            action='sampling',
            extra_warning=(
                ' The Mighell transform is a chi-square bias correction, not a true likelihood; '
                'posterior widths may be unreliable.'
            ),
        )
        core_fitter = prepared.core_fitter

        parameters = list({id(parameter): parameter for parameter in core_fitter.fit_object.get_free_parameters()}.values())
        if not parameters:
            raise ValueError('Nothing to sample: no parameter is free.')
        n_chains = settings.population * len(parameters)
        if n_chains < MIN_CHAINS:
            raise ValueError(
                f'DREAM needs at least {MIN_CHAINS} chains; {settings.population} x {len(parameters)} parameters '
                f'gives {n_chains}. Increase Population.'
            )
        # Core divides by the population instead of the number of chains.
        total_steps = settings.burn + math.ceil(settings.samples / n_chains)
        last_stored = stored_generations(1, total_steps, settings.thin)[0]
        if settings.thin > 1 and last_stored <= max(settings.burn, 1):
            raise ValueError(
                f'With a thinning of {settings.thin}, none of the {total_steps - settings.burn} generations after '
                'the burn-in would be stored. Reduce Thinning or increase Samples.'
            )

        def report(payload: dict) -> None:
            progress_callback({**payload, 'total_steps': total_steps})

        stopped = False

        def stop() -> bool:
            nonlocal stopped
            stopped = stopped or (abort_test is not None and bool(abort_test()))
            return stopped

        # Resolved once and passed on as the explicit factory, so building it
        # (which resolves every constraint's parameter paths) happens once.
        factory = self._resolve_constraints_factory(constraints_factory)
        with (
            self._constraints(factory, fitter=core_fitter),
            values_restored(parameters),
            _thinned_outliers_applied(),
            _seeded(settings.seed),
        ):
            # The factory is current only while the problem is being built, so
            # `_keep_constraints_on_extend` covers a later continuation.
            # Samples the raw per-dataset `fit_functions`, not the constraint-aware
            # `fit` override (that one serves fit/prepare only): sampling gets its
            # constraints from the patched `FitDriver` instead.
            sampler = Sampler.from_fitter(core_fitter, prepared.x, prepared.y, prepared.weights)
            self._keep_constraints_on_extend(sampler, factory)
            results = sampler.sample(
                samples=settings.samples,
                burn=settings.burn,
                thin=settings.thin,
                population=settings.population,
                sampler_kwargs={'init': settings.initializer},
                progress_callback=report if progress_callback is not None else None,
                abort_test=stop,
            )
        self._sampler = sampler
        by_name = {parameter.unique_name: parameter for parameter in parameters}
        self._chain = _Chain(
            inputs=inputs,
            parameters=[by_name[name] for name in results.param_names],
            param_names=list(results.param_names),
            settings=settings,
            snapshot=[],
            generations_run=results.state.total_generations,
            burn_in=min(settings.burn, results.state.total_generations),
        )
        self._chain.snapshot = self._chain_snapshot()
        return self._finish_chain(settings.seed, stopped)

    def _finish_chain(self, seed: int, stopped: bool) -> dict:
        """What :meth:`mcmc_sample` and :meth:`mcmc_extend` return."""
        self._chain.stopped = stopped
        self._chain.completed_at = datetime.datetime.now().isoformat(timespec='seconds')
        with _seeded(seed):
            _trim(self._sampler.state)
        posterior = self.select_posterior()
        return {
            'draws': posterior.draws,
            'param_names': posterior.param_names,
            'state': posterior.sampler_state,
            'logp': posterior.logp,
            'posterior': posterior,
            'seed': seed,
            'stopped': stopped,
        }

    def mcmc_extend(
        self,
        additional_samples: int,
        *,
        seed: int | None = None,
        progress_callback: Callable[..., Any] | None = None,
        abort_test: Callable[[], bool] | None = None,
    ) -> dict:
        """Continue the chain of the latest :meth:`mcmc_sample`, without a new burn-in.

        Runs ``ceil(additional_samples / number of chains)`` generations with
        the thinning of the chain, and keeps every stored draw. The current
        selection (:meth:`select_posterior`) stays in use; an automatic
        discard is determined again. The parameters keep their values.

        :param additional_samples: Draws to add over all chains, before thinning.
        :param seed: Random seed. Without one a new seed is drawn, whatever the
            settings say.
        :param progress_callback: Optional callback for progress updates, counting
            the generations of this extension.
        :param abort_test: Optional callable returning ``True`` to stop. The draws
            made until then are kept.
        :return: As :meth:`mcmc_sample`.
        :raises ValueError: If the chain cannot be continued
            (:meth:`extend_blocker`), or ``additional_samples`` or ``seed``
            is invalid.
        """
        blocker = self.extend_blocker()
        if blocker:
            raise ValueError(blocker)
        check_integer('additional_samples', additional_samples, 1)
        if seed is None:
            seed = _new_seed()
        check_seed(seed)
        chain, state = self._chain, self._sampler.state
        thin = int(state.thinning)
        held = min(state.generation, state.Ngen)
        n_steps = math.ceil(additional_samples / state.Npop)
        done = 0
        stopped = False

        def report(payload: dict) -> None:
            nonlocal done
            done += 1
            if progress_callback is not None:
                progress_callback({**payload, 'iteration': done, 'total_steps': n_steps})

        def stop() -> bool:
            nonlocal stopped
            if done >= n_steps:
                return True
            stopped = stopped or (abort_test is not None and bool(abort_test()))
            return stopped

        # BUMPS checks its target only every 10 generations and overwrites the
        # oldest draws when its buffer is full. So the run is ended here, after
        # exactly `n_steps`, and the buffer gets room for one more stored
        # generation than those need; that room is never used up.
        with values_restored(chain.parameters), _thinned_outliers_applied(), _seeded(seed):
            results = self._sampler.extend(
                total_samples=(held + n_steps + thin) * state.Npop,
                thin=thin,
                progress_callback=report,
                abort_test=stop,
            )
        generations = int(results.state.generation) - held
        chain.generations_run += generations
        chain.extensions.append({
            'requested': additional_samples,
            'generations': generations,
            'seed': seed,
            'stopped': stopped,
        })
        return self._finish_chain(seed, stopped)

    def _require_chain(self) -> _Chain:
        if self._chain is None:
            raise RuntimeError('No chain yet: run mcmc_sample() first.')
        return self._chain

    def _only_burn_in(self) -> bool:
        """Whether every stored draw is from the burn-in: the run was stopped during it."""
        chain, state = self._chain, self._sampler.state
        return stored_generations(1, chain.generations_run, int(state.thinning))[0] <= chain.burn_in

    def _select(self, selection: ChainSelection) -> PosteriorResults:
        chain, state = self._require_chain(), self._sampler.state
        n_stored = len(state.chains()[1])
        generations = stored_generations(n_stored, chain.generations_run, int(state.thinning))
        auto_discard = int((1 - state.portion) * n_stored)
        if not self._only_burn_in():
            auto_discard = max(auto_discard, int(np.sum(generations <= chain.burn_in)))
        posterior = select_chain(
            state,
            chain.param_names,
            generations,
            selection,
            auto_discard,
        )
        posterior.auto_discard = auto_discard
        # BUMPS keeps exactly half when it finds no burn point; a burn point lies in the first half.
        posterior.burn_detected = state.portion != 0.5
        return posterior

    def select_posterior(self, selection: ChainSelection | None = None) -> PosteriorResults:
        """The posterior made of the selected draws of the stored chain; nothing is sampled.

        The selection becomes the current one, also for later extensions.

        :param selection: The draws to use. By default, the current selection,
            which after a new run is ``ChainSelection()``.
        :raises RuntimeError: If nothing was sampled yet.
        :raises ValueError: If the selection is invalid; the current one stays.
        """
        chain = self._require_chain()
        selection = chain.selection if selection is None else selection
        posterior = self._select(selection)
        chain.selection = selection
        return posterior

    def stored_chain(self) -> PosteriorResults:
        """Every stored generation of every chain; the current selection does not change.

        :raises RuntimeError: If nothing was sampled yet.
        """
        return self._select(ChainSelection(discard=0, outliers='none'))

    def sampled_parameters(self) -> list[Parameter]:
        """The sampled parameters, in the order of the columns of the draws.

        :raises RuntimeError: If nothing was sampled yet.
        """
        return list(self._require_chain().parameters)

    def sampled_models(self) -> list[Model]:
        """The models that were sampled, also when a dataset has another model by now.

        :raises RuntimeError: If nothing was sampled yet.
        """
        return self._require_chain().models

    def _chain_snapshot(self) -> list[tuple[str, dict]]:
        """What must stay the same for the chain to be continued: ``(what to say, state)`` per aspect."""
        chain = self._chain
        models = chain.models
        sampled = {id(parameter) for parameter in chain.parameters}
        owned = [parameter for model in models for parameter in model.get_all_parameters()]
        followed = _followed_parameters(models)
        everything = {id(parameter): parameter for parameter in [*owned, *followed]}.values()

        datasets = self.fit_datasets or chain.inputs
        bindings = [dataset.model for dataset in datasets] + [model.resolution_function for model in models]
        widths = []
        for dataset, item in zip(datasets, chain.inputs):
            own = dataset.resolution_function
            bindings.append(own)
            resolution = item.model.resolution_function if own is None else own
            # A model's percentage is one of its parameters, compared as such below.
            if not (isinstance(resolution, PercentageFwhm) and any(resolution is m.resolution_function for m in models)):
                widths.append(np.asarray(resolution.smearing(item.x)).tobytes())
        data = [np.asarray(values).tobytes() for dataset in self.fit_datasets for values in (dataset.x, dataset.y, dataset.ye)]

        return [
            ("A dataset's model or resolution changed", {'bindings': _SameObjects(bindings), 'widths': widths}),
            ("A dataset's data changed", {'data': data}),
            ('The calculation engine changed', {'engines': [model.interface.current_interface_name for model in models]}),
            (
                'The free parameters changed',
                {'free': {p.unique_name for p in everything if p.independent and not p.fixed}},
            ),
            (
                'The model structure or a constraint changed',
                {'structure': [(p.unique_name, p.independent, _dependency(p)) for p in everything]},
            ),
            (
                '',  # names the parameters instead
                {p.unique_name: (p.min, p.max) if id(p) in sampled else (p.value,) for p in everything if p.independent},
            ),
        ]

    def extend_blocker(self) -> str:
        """Why the chain cannot be continued, in one sentence; ``''`` when it can.

        It can when what was sampled is still what the models describe: the
        same data, models, resolutions, calculation engine, constraints,
        free parameters and their bounds, and the same values of all others.
        The values of the sampled parameters may change. Inequality
        constraints are not compared: an extension enforces those of the run.
        """
        if self._chain is None:
            return 'No chain to extend.'
        for (what, before), (_, now) in zip(self._chain.snapshot, self._chain_snapshot()):
            if before == now:
                continue
            if not what:
                changed = [name for name in now if before.get(name) != now[name]]
                labels = {p.unique_name: p.display_name for m in self._chain.models for p in m.get_all_parameters()}
                labels.update({p.unique_name: p.display_name for p in _followed_parameters(self._chain.models)})
                what = ', '.join(labels[name] for name in changed[:3])
                if len(changed) > 3:
                    what += f' and {len(changed) - 3} more'
                what += ' changed'
            return f'{what} since the chain was sampled.'
        return ''

    def predictive_reflectivity(self, *, n_draws: int = 200, seed: int = 0) -> list[PredictiveSamples | None]:
        """The curve of each entry of :attr:`fit_datasets` over the current posterior.

        Each dataset is evaluated at its own q values, with its spin channel and
        resolution, as the sampler compared it. Everything that was not
        sampled is used as it is now; :meth:`extend_blocker` tells whether it
        changed since. See
        :func:`~easyreflectometry.analysis.bayesian.predictive_curves` for the
        arguments and for the restriction on threads.

        :return: One entry per dataset; None for a dataset that cannot be
            evaluated (the reason is logged).
        :raises RuntimeError: If nothing was sampled yet, or the fitter was not
            built with :meth:`for_experiments`.
        """
        chain = self._require_chain()
        if not self.fit_datasets:
            raise RuntimeError('Bands per dataset need a fitter built with MultiFitter.for_experiments.')
        failed = set()

        def evaluator(index: int, item: _FitInput) -> Callable[[], np.ndarray | None]:
            func = self._bind(item, item.resolution_function)

            def evaluate():
                if index in failed:
                    return None
                try:
                    return np.asarray(func(item.x))
                except Exception:
                    failed.add(index)
                    logger.exception('No posterior band for %s', item.label)
                    return None

            return evaluate

        curves = predictive_curves(
            self.select_posterior().draws,
            chain.parameters,
            [evaluator(index, item) for index, item in enumerate(chain.inputs)],
            n_draws=n_draws,
            seed=seed,
        )
        return [
            None if index in failed else PredictiveSamples(x=item.x.copy(), samples=np.array(samples))
            for index, (item, samples) in enumerate(zip(chain.inputs, curves))
        ]

    def sample_run(self, credible_level: float = 0.95) -> SampleRun:
        """The record of the latest sampling run with the current selection of draws.

        :param credible_level: Probability inside the equal-tailed intervals.
        :raises RuntimeError: If nothing was sampled yet.
        """
        chain, state = self._require_chain(), self._sampler.state
        posterior = self.select_posterior()
        selection = posterior.selection
        automatic = chain.selection.discard is None
        lower, upper = np.percentile(posterior.draws, _tail_percentiles(credible_level), axis=0)
        parameters = tuple(
            {
                'unique_name': name,
                'median': float(np.median(column)),
                'mean': float(np.mean(column)),
                'sd': float(np.std(column)),
                'lower': float(lower[i]),
                'upper': float(upper[i]),
            }
            for i, (name, column) in enumerate(zip(chain.param_names, posterior.draws.T))
        )
        diagnostics = diagnose(
            posterior.chains,
            chain.param_names,
            generation_step=int(state.thinning) * selection.thin,
            burn_detected=posterior.burn_detected if automatic else None,
        )
        if self._only_burn_in():
            message = 'The run was stopped during burn-in, so all its draws are from the burn-in.'
            diagnostics = dataclasses.replace(diagnostics, messages=(message, *diagnostics.messages))
        return SampleRun(
            status='cancelled' if chain.stopped else 'completed',
            completed_at=chain.completed_at,
            inputs=tuple(
                (None, f'dataset {i}', None if item.channel is None else item.channel.value)
                for i, item in enumerate(chain.inputs)
            ),
            settings=chain.settings.to_dict(),
            extensions=tuple(dict(extension) for extension in chain.extensions),
            generations_run=chain.generations_run,
            n_parameters=len(chain.param_names),
            n_chains=int(state.Npop),
            stored_generations=len(state.chains()[1]),
            thinning=int(state.thinning),
            discard=selection.discard,
            discard_is_automatic=automatic,
            burn_detected=posterior.burn_detected,
            view_thin=selection.thin,
            outliers=selection.outliers,
            dropped_chains=len(posterior.dropped_chains),
            n_draws=len(posterior.draws),
            acceptance_rate=posterior.acceptance_rate,
            credible_level=credible_level,
            parameters=parameters,
            diagnostics=diagnostics.to_dict(),
        )

    @property
    def sampler(self) -> Sampler | None:
        """The ``Sampler`` behind the most recent :meth:`mcmc_sample` call, or None.

        Holds the live BUMPS chain state. Continue the chain with
        :meth:`mcmc_extend`: one continued directly with ``sampler.extend()``
        is not tracked by this fitter, whose posterior, generation numbers and
        :meth:`sample_run` then no longer describe it.
        """
        return self._sampler

    @property
    def chi2(self) -> float | None:
        """Total chi-squared across all fitted datasets, or None if no fit has been performed.

        These properties describe this fitter's latest fit; a run prepared through
        :meth:`Project.prepare_fit` is recorded in :attr:`Project.last_fit`, which
        outlives a change of the current model.
        """
        if self._fit_results is None:
            return None
        return sum(r.chi2 for r in self._fit_results)

    @property
    def reduced_chi(self) -> float | None:
        """Reduced chi-squared from the most recent fit, or None if no fit has been performed."""
        if self._fit_results is None:
            return None
        total_chi2 = sum(r.chi2 for r in self._fit_results)
        total_points = sum(np.size(r.x) for r in self._fit_results)
        n_params = self._fit_results[0].n_pars
        total_dof = total_points - n_params

        if total_dof <= 0:
            return None

        return total_chi2 / total_dof

    @property
    def classical_chi2(self) -> float | None:
        """Classical chi-squared using only points with positive variances."""
        if self._classical_fit_metrics is None:
            return None
        return float(sum(metric['classical_chi2'] for metric in self._classical_fit_metrics))

    @property
    def classical_reduced_chi(self) -> float | None:
        """Reduced classical chi-squared using only points with positive variances."""
        if self._classical_fit_metrics is None or self._fit_results is None:
            return None
        total_chi2 = self.classical_chi2
        total_points = sum(metric['n_classical_points'] for metric in self._classical_fit_metrics)
        n_params = self._fit_results[0].n_pars
        return _compute_reduced_chi2(total_chi2, total_points, n_params)

    @property
    def objective_chi2(self) -> float | None:
        """Objective-space chi-squared returned by the minimizer."""
        return self.chi2

    @property
    def objective_reduced_chi(self) -> float | None:
        """Objective-space reduced chi-squared returned by the minimizer."""
        return self.reduced_chi

    def record_fit_results(self, results: list[FitResults] | None, metrics: list[dict] | None = None) -> None:
        """Adopt fit results produced elsewhere, so this fitter reports on them.

        An application that executes a :class:`PreparedFit` itself — in a
        worker thread, for instance — leaves the ``MultiFitter`` that owns the
        goodness-of-fit properties none the wiser. Handing the results back
        here makes :attr:`chi2` / :attr:`reduced_chi` describe that fit.

        Parameters
        ----------
        results : list[FitResults] | None
            Results of the fit, one per fitted dataset. None clears them.
        metrics : list[dict] | None, optional
            :meth:`PreparedFit.finalize` of the same run; without it the
            classical metrics stay None, as they need the measured arrays.
        """
        self._fit_results = list(results) if results else None
        self._classical_fit_metrics = list(metrics) if (results and metrics) else None

    def switch_minimizer(self, minimizer: Minimizers) -> None:
        """Switch the minimizer for the fitting.

        A fitter with :attr:`settings` (one a project hands out) switches the
        settings' minimizer, as its runs are configured from them; for a
        project's fitter that is ``project.minimizer``.

        Parameters
        ----------
        minimizer : Minimizers
            Minimizer to be switched to.
        """
        if self.settings is None:
            self.easy_science_multi_fitter.switch_minimizer(minimizer)
            return
        self.settings.minimizer = minimizer
        self.settings.configure(self.easy_science_multi_fitter)


class _SameObjects:
    """A list compared by the identity of its objects, which it keeps alive."""

    def __init__(self, objects: list):
        self._objects = objects

    def __eq__(self, other: '_SameObjects') -> bool:
        return len(self._objects) == len(other._objects) and all(a is b for a, b in zip(self._objects, other._objects))


def _dependency(parameter: Parameter) -> tuple | None:
    """What a dependent parameter follows: the expression and the object behind each of its names."""
    if parameter.independent:
        return None
    sources = tuple(
        # Parameters are compared by their own entries; any other input is a plain number.
        (name, source.unique_name, None if isinstance(source, Parameter) else source.value)
        for name, source in sorted((parameter.dependency_map or {}).items())
    )
    return parameter.dependency_expression, sources


def _flatten_list(this_list: list) -> list:
    """Flatten nested lists.

    Parameters
    ----------
    this_list : list
        List to be flattened.

    Returns
    -------
    list
        Flattened list.
    """
    return np.array([item for sublist in this_list for item in sublist])
