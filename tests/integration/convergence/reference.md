# Reference costs for the convergence tests

Cost = classical χ² = Σ (y − R)² / σ² over the points with σ² > 0, at
the end of a fit. The tests assert a run ends within a tolerance of the
reference, never parameter values (weakly identified parameters can
differ with an equally good curve).

Environment: `pixi run python` — Python 3.13.13, easyscience 2.5.1,
lmfit 1.3.4, scipy 1.17.1, bumps 1.0.4, refnx 0.1.63, 2026-10-08.

Models, bounds and starts are those in `test_convergence.py`
(`film_model`), which follow `tests/test_fitting.py::test_fitting` for
`example.ort` and refnx's own `test_reflect.py` setup for `e361r.txt`.

| Fixture       | Resolution                | Reference | How it was obtained                                                                                                                       | Cross-check                                                                                                  |
| ------------- | ------------------------- | --------- | ----------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| `example.ort` | model, 0.02 % FWHM        | 1262.352  | LMFit differential evolution, `seed=1`, `polish=True`, notebook path                                                                      | refnx 0.1.63 `CurveFitter('differential_evolution', seed=1)`, same structure and bounds, linear χ²: 1263.172 |
| `example.ort` | its own sQz (`Pointwise`) | 1008.59   | `LMFit_leastsq` and `LMFit_scipy_least_squares` from the test start agree to 0.01; a DE run stopped on its 4000-evaluation budget at 1555 | none                                                                                                         |
| `e361r.txt`   | model, 5 % FWHM           | 380.506   | LMFit differential evolution, `seed=1`, `polish=True`, notebook path                                                                      | refnx as above: 381.172                                                                                      |

refnx and easyreflectometry use different reflectivity kernels, so their
costs differ by 0.1–0.2 %; refnx is a sanity check, not the reference.

The free parameters at the reference costs are `OPTIMUM` in
`test_convergence.py`. The 2026-12-05 differential evolution runs
(`seed=1`, the lib's settings path, easyscience 3, lmfit 1.3.4) gave the
two model-resolution references to the last digit.

## Does LMFit leave a good answer? (2026-12-05)

The complaint was that LMFit moves away from the correct answer.
Notebook path, model resolution, both fixtures:

- **Started at the optimum, nothing leaves it.** Every classical
  minimizer (LMFit leastsq, least_squares, powell, cobyla; BUMPS
  simplex, newton, lm; DFO-LS) ends at the reference cost, with no
  parameter moved by more than 0.1 % of its range
  (`test_a_fit_started_at_the_optimum_stays_there`).
- **Started on a bound, leastsq can stall.** From 10 starts within ±5 %
  of each range around the e361 optimum, leastsq reached the reference
  in 7. The 3 others all started with a parameter clipped to a bound,
  and in two of them leastsq stopped after 15 evaluations without moving
  (costs 1216 and 1321). From the same starts least_squares reached it
  every time. leastsq maps a bounded parameter through a transform whose
  derivative vanishes at the bound. The e361 optimum has the D2O SLD on
  its upper bound (6.36), so refitting after a fit that ended there
  starts exactly in this state. With the film SLD put on its upper bound
  in 20 such starts, leastsq reached the reference in 17 from the bound
  and in 20 from 1e-4 of the range inside it. `MultiFitter.prepare` now
  starts a leastsq parameter that sits on a two-sided bound
  `LEASTSQ_BOUND_OFFSET` (1e-4) of its range inside, and says so
  (`test_leastsq_refits_from_a_start_on_the_bound`).
- **With the measured resolution, the answer itself moves.** The app
  fits `example.ort` with its own sQz (`Pointwise`). Started at the
  model-resolution optimum (1174.65 under the measured resolution),
  leastsq and BUMPS lm both go to 1008.59, the film roughness down by
  2.1 Å. That is a different model reaching its own minimum, not a
  minimizer leaving the right one; an answer obtained with a constant
  dQ/Q (refnx's, say) is not the optimum of the measured resolution.
- **BUMPS newton is the weak one.** From the same ±5 % starts it reached
  the reference in 0 of 10 on either fixture (median 904 on e361, 2345
  on `example.ort`), though it stays at the optimum when started there.
