# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Inequality-constraint enforcement for the BUMPS engine.

EasyScience builds the ``FitProblem`` internally and offers no hook for
attaching inequality penalties to it, so the enforcement lives here
rather than in the core: :func:`install` wraps the ``FitDriver`` name in
the core's ``minimizer_bumps`` and ``sampler_bumps`` namespaces and
:func:`applied` makes a
factory current for the duration of a fit, attaching the constraints to
each problem as it is handed to the driver.

``FitProblem.constraints`` is a plain list read live by
``constraints_nllf()``, and the problem's single model is the ``Curve``
whose ``.pars`` is the very ``{prefixed name: BumpsParameter}`` mapping
the factory expects — so attaching before the driver runs is equivalent
to passing ``constraints=`` to the ``FitProblem`` constructor.

Classical fitting (``minimizer_bumps``) and DREAM sampling
(``samplers.sampler_bumps``) construct their driver through their own
module-level ``FitDriver`` binding.
Only problems whose model exposes a ``.pars`` mapping are touched; any
other problem passes through the shim untouched.

The same shim hands the driver a population mapper (see
:mod:`easyreflectometry._bumps_mapper`), for which the core has no argument either.

Nothing here is passed to the core as a keyword: ``Bumps.fit`` accepts
arbitrary ``**kwargs`` and would swallow an unrecognised one without
complaint, which is exactly the silent-unconstrained-fit failure this
module exists to prevent.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Callable
from typing import Iterator
from typing import Optional

from easyscience.fitting.minimizers import minimizer_bumps
from easyscience.fitting.samplers import sampler_bumps

#: Raised for engines that cannot enforce inequality constraints. The wording is
#: matched by the test suite and printed in the constraints tutorial, so keep it
#: stable; ``constraints_factory`` names this library's own keyword.
NON_BUMPS_ERROR = (
    "Inequality constraints (constraints_factory) require the BUMPS engine; the selected minimizer uses '{package}'."
)

_active: contextvars.ContextVar[Optional[Callable]] = contextvars.ContextVar(
    'easyreflectometry_constraints_factory', default=None
)

_mapper_factory: contextvars.ContextVar[Optional[Callable]] = contextvars.ContextVar(
    'easyreflectometry_mapper_factory', default=None
)


def _attach_constraints(problem) -> None:
    """Attach the active factory's constraints to a freshly built problem."""
    factory = _active.get()
    if factory is None or problem is None:
        return
    model = next(iter(problem.models), None)
    pars = getattr(model, 'pars', None)
    if pars is None:
        return
    # ``model.pars`` is empty when no parameter is free; the factory then
    # yields constant-only penalties, which is harmless.
    problem.constraints = list(factory(dict(pars)))
    # Only to get the warning BUMPS emits for an infeasible start point;
    # the penalties themselves are already live without this.
    problem.model_reset()


def _patch(module) -> None:
    """Wrap ``FitDriver`` in one consumer namespace."""
    original = module.FitDriver
    if getattr(original, '_easyreflectometry_shim', False):
        return

    def FitDriver(*args, **kwargs):
        # Both core call sites pass ``problem=`` by keyword; the positional
        # fallback covers a caller using BUMPS' (fitclass, problem) order.
        problem = kwargs.get('problem', args[1] if len(args) > 1 else None)
        _attach_constraints(problem)
        mapper_factory = _mapper_factory.get()
        if mapper_factory is not None and kwargs.get('mapper') is None:
            kwargs['mapper'] = mapper_factory(problem)
        return original(*args, **kwargs)

    FitDriver.__name__ = getattr(original, '__name__', 'FitDriver')
    FitDriver.__qualname__ = FitDriver.__name__
    FitDriver.__doc__ = getattr(original, '__doc__', None)
    FitDriver.__wrapped__ = original
    FitDriver._easyreflectometry_shim = True
    module.FitDriver = FitDriver


def install() -> None:
    """Patch the BUMPS driver entry points of fitting and sampling."""
    _patch(minimizer_bumps)
    _patch(sampler_bumps)


def is_applied() -> bool:
    """Whether an :func:`applied` block is active in the current context.

    Lets an inner wrapper (``MultiFitter`` routes the raw
    ``easy_science_multi_fitter.fit`` through the constraints machinery)
    detect that an outer block already attached a factory — possibly an
    explicit one that must not be overridden by re-resolving the provider.
    """
    return _active.get() is not None


@contextlib.contextmanager
def applied(factory: Optional[Callable], mapper_factory: Optional[Callable] = None) -> Iterator[None]:
    """Attach `factory`'s constraints, and a mapper, to problems built inside the block.

    A no-op when both are ``None``.

    Parameters
    ----------
    factory : Optional[Callable]
        Receives the ``{prefixed name: BumpsParameter}`` mapping of a freshly
        built problem and returns the constraints to attach.
    mapper_factory : Optional[Callable]
        Receives the problem and returns the mapper its driver evaluates
        populations with. ``None`` leaves the driver its own.
    """
    if factory is None and mapper_factory is None:
        yield
        return
    install()
    # Only what is given is set, so that a block nested in another one keeps the outer value.
    tokens = [
        (variable, variable.set(value)) for variable, value in ((_active, factory), (_mapper_factory, mapper_factory)) if value
    ]
    try:
        yield
    finally:
        for variable, token in tokens:
            variable.reset(token)
