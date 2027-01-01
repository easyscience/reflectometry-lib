# Bayesian analysis

A sampling run is made by `MultiFitter.mcmc_sample` and continued by
`MultiFitter.mcmc_extend`; `MultiFitter.select_posterior` chooses which
of the stored draws to use (see [Fitting](fitting.md)). Its settings are
`FitSettings.sampling`, which a project saves. By default the burn-in is
discarded, and more where BUMPS finds that equilibrium came later.

A chain can be continued while the data, the models, their resolution
and constraints are those it was sampled with;
`MultiFitter.extend_blocker` says what changed.

```python
from easyreflectometry.analysis import ChainSelection, diagnose

fitter = project.prepare_sample()
posterior = fitter.mcmc_sample(samples=20000, seed=1)['posterior']
diagnose(posterior.chains, posterior.param_names)

fitter.mcmc_extend(20000)
posterior = fitter.select_posterior(ChainSelection(discard=500))
bands = [curve.band(0.95) for curve in fitter.predictive_reflectivity()]
project.record_sample(fitter)  # for the report
```

`diagnose` gives each parameter a status. It is `'fail'` when R-hat is
above 1.1 or the smaller of the bulk and tail effective sample sizes is
below 100. It is `'ok'` when R-hat is at most 1.01, both sizes are at
least 400 and the Geweke z is within ±2, and `'warn'` in between. With
fewer than 50 draws per chain it is `'unknown'`.

The `predictive_*` functions evaluate the model at a random subsample of
the draws. They need the parameter behind each column, which
`MultiFitter.sampled_parameters` returns. The draws are written to the
live model and the values put back afterwards, so do not call them while
a fit or a sampling uses the model in another thread.

::: easyreflectometry.analysis.bayesian

::: easyreflectometry.analysis.chain

::: easyreflectometry.analysis.diagnostics
