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
- **BUMPS newton ran in raw parameter units.** From the same ±5 % starts
  it reached the reference in 0 of 10 on either fixture, though it
  stayed at the optimum when started there. BUMPS gives its quasi-Newton
  method no parameter scale, so a background near 1e-7 and a thickness
  near 250 got the same first step, and it stopped after a step or two.
  Fits run through the library now use `ScaledBFGSFit`
  (`src/easyreflectometry/_bumps_newton.py`), which scales each
  parameter by its range and mirrors it at its bounds. The measurements
  are below.

## BUMPS newton, scaled (2026-12-30)

Environment: `pixi run python` with Python 3.13, easyscience 3.0.2,
bumps 1.1.0, lmfit 1.3.4, scipy 1.18.1. The upstream bound starts were
run with scipy 1.16.2.

Random starts are `OPTIMUM` plus uniform offsets within the given
fraction of each range, `numpy.random.default_rng(1)`, clipped to the
bounds. Bound starts are `OPTIMUM` with one parameter on its lower or
upper bound, for each parameter in turn. "Reached" is a final cost
within 0.1 % of the reference; "worst" is the largest final cost over
the reference.

| Starts                        | Upstream `BFGSFit`   | `ScaledBFGSFit`     |
| ----------------------------- | -------------------- | ------------------- |
| `e361r.txt`, ±5 %, 10         | 0 reached, worst 4.3 | 10 reached          |
| `example.ort`, ±5 %, 10       | 0 reached, worst 2.7 | 10 reached          |
| `e361r.txt`, ±20 %, 10        | 0 reached, worst 35  | 8 reached, worst 32 |
| `example.ort`, ±20 %, 10      | 0 reached, worst 31  | 10 reached          |
| `e361r.txt`, on a bound, 12   | worst 491            | 12 reached          |
| `example.ort`, on a bound, 14 | worst 171            | 14 reached          |
| At the optimum, both          | stays                | stays (within 1e-6) |

It is still a local method: from ±20 % it can end in another minimum.

With an inequality constraint, on `e361r.txt`: oxide plus film thickness
below a limit, where the sum is 224.9 at the optimum. Values are the
final cost over the unconstrained reference.

| Case                                          | Upstream    | `ScaledBFGSFit` | `Bumps_simplex` |
| --------------------------------------------- | ----------- | --------------- | --------------- |
| Limit 400 (not reached), 5 starts             | 1.31 - 3.80 | 1.00            | 1.00 - 1.02     |
| Limit 222 (reached), 5 starts that satisfy it | 3.61 - 3.95 | 1.72 - 3.27     | 1.10 - 1.83     |
| Limit 222, started at the optimum             | stays there | stays there     | moves inside    |

Newton keeps to a constraint its start satisfies, but stops at the limit
before the best point on it. Started at the optimum, which violates the
limit of 222, it stayed there and left the constraint violated.

## The original complaint (closed 2026-12-30)

The data of the original complaint was never in either repository and is
not available. By decision of 2026-12-30 (issue 425) the complaint is
closed on the two fixtures and the findings above.
