# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""DREAM's replacement of outlier chains during a run, for a thinned chain.

``MCMCDraw._replace_outlier`` of BUMPS 1.1.0 uses the index of the unthinned
history for the thinned one too. That raises an ``IndexError``, or overwrites
an unrelated stored draw when the index happens to fit. :func:`applied` leaves
the stored draws alone: only the current position of the chain is replaced.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Iterator

from bumps.dream.state import MCMCDraw

_active: contextvars.ContextVar[bool] = contextvars.ContextVar('easyreflectometry_thinned_outliers', default=False)
_original = MCMCDraw._replace_outlier


def _replace_outlier(self: MCMCDraw, old: int, new: int) -> None:
    if not _active.get() or self.thinning == 1:
        _original(self, old, new)
        return
    self._outliers.append((self._thin_index, old, new))
    self._gen_current[old] = self._gen_current[new]


@contextlib.contextmanager
def applied() -> Iterator[None]:
    """Replace outlier chains correctly in the sampling runs inside the block."""
    MCMCDraw._replace_outlier = _replace_outlier
    token = _active.set(True)
    try:
        yield
    finally:
        _active.reset(token)
