# SPDX-FileCopyrightText: 2026 EasyReflectometry contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Post-hoc analysis utilities for reflectometry fitting results."""

from easyreflectometry.analysis.bayesian import PosteriorResults
from easyreflectometry.analysis.bayesian import PredictiveSamples
from easyreflectometry.analysis.bayesian import credible_intervals
from easyreflectometry.analysis.bayesian import plot_corner
from easyreflectometry.analysis.bayesian import plot_distribution
from easyreflectometry.analysis.bayesian import plot_trace
from easyreflectometry.analysis.bayesian import posterior_predictive_reflectivity
from easyreflectometry.analysis.bayesian import posterior_predictive_sld_profile
from easyreflectometry.analysis.bayesian import posterior_summary
from easyreflectometry.analysis.bayesian import predictive_magnetic_sld
from easyreflectometry.analysis.bayesian import predictive_reflectivity
from easyreflectometry.analysis.bayesian import predictive_sld
from easyreflectometry.analysis.bayesian import predictive_volume_fraction
from easyreflectometry.analysis.chain import ChainSelection
from easyreflectometry.analysis.diagnostics import DiagnosticThresholds
from easyreflectometry.analysis.diagnostics import ParameterDiagnostics
from easyreflectometry.analysis.diagnostics import SamplingDiagnostics
from easyreflectometry.analysis.diagnostics import diagnose

__all__ = [
    'PosteriorResults',
    'plot_corner',
    'plot_distribution',
    'plot_trace',
    'posterior_summary',
    'credible_intervals',
    'posterior_predictive_reflectivity',
    'posterior_predictive_sld_profile',
    'ChainSelection',
    'PredictiveSamples',
    'predictive_reflectivity',
    'predictive_sld',
    'predictive_magnetic_sld',
    'predictive_volume_fraction',
    'diagnose',
    'SamplingDiagnostics',
    'ParameterDiagnostics',
    'DiagnosticThresholds',
]
