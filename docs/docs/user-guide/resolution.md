---
icon: material/blur
---

# :material-blur: Resolution

The instrument smears a reflectivity curve: at every $q$ the measured
value is a weighted average of the ideal curve over neighbouring $q$,
with Gaussian weights whose width depends on the wavelength spread and
the angular divergence. EasyReflectometry describes that width with a
**resolution function**, and this page explains which resolution is used
where: by a model, by a dataset, by a fit, and by a polarised
experiment. The functions themselves are introduced in
[Creating a Model](../tutorials/basic/model.md#resolution-functions) and
the
[Resolution Functions](../tutorials/simulation/resolution_functions.ipynb)
notebook.

## The three resolution functions

| Class            | Width at $q$                                          | Typical use                                   |
| ---------------- | ----------------------------------------------------- | --------------------------------------------- |
| `PercentageFwhm` | a fixed percentage of $q$ (FWHM)                      | simulations; data without a resolution column |
| `LinearSpline`   | interpolated between given $(q, \mathrm{FWHM})$ pairs | a resolution known at a few points            |
| `Pointwise`      | one width per measured point, exact at those points   | the sQz column of a measured file             |

All three are `ResolutionFunction` objects with a `smearing(q)` method
returning the Gaussian $\sigma$ at each $q$; the calculator (refnx or
Refl1D) converts it to its own convention.

## The model's resolution

Every `Model` has a `resolution_function` (5 % FWHM by default). It is
used for

- simulations, i.e. `Project.model_data_for_model_at_index` and the
  calculator's `reflectity_profile` when no other resolution is given;
- any dataset whose own resolution is `None` (see below);
- the resolution field of the GUI's Experiment page.

A project has one calculator for all its models, and the calculator
keeps one resolution per model, so two contrasts with different measured
widths are each smeared with their own. Switching the calculation engine
keeps them.

```python
from easyreflectometry.model import Model, PercentageFwhm

model = Model(resolution_function=PercentageFwhm(2.0))
model.resolution_function = PercentageFwhm(1.1)  # takes effect at once
```

### Fitting the percentage

A `PercentageFwhm` percentage is also a fit parameter,
`Model.resolution` (`None` when the model's resolution is not a
percentage). It is fixed by default, with bounds of 0 to 100 %, and is
fitted, saved, constrained and copied with a contrast like the model's
scale and background:

```python
model.resolution.fixed = False      # fit it
model.resolution.min, model.resolution.max = 1.0, 10.0
model.resolution.value              # the same number as model.resolution_function.constant
```

The parameter is created the first time it is read (the parameter list
of a model or project reads it), so the throwaway `PercentageFwhm(0)`
used for unsmeared curves registers nothing. Writing
`resolution_function.constant` past the bounds widens them, as the plain
number it used to be accepted any value; a project saved with more than
100 % loads with a wider upper bound.

Only the percentage is fitted. A measured (`Pointwise`) resolution is
what the instrument reports and stays fixed, as in other reflectometry
packages.

The percentage acts only on the datasets that follow the model's
resolution. A fit or sampling run in which every dataset of a model uses
its own measured resolution, while that model's percentage is free (and
no other parameter depends on it), is refused with a
`FitPreconditionError`: the data could not constrain it.

## A dataset's own resolution

A `DataSet1D` carries the resolution it was measured with in
`resolution_function`. Loading a file with a fourth column (`sQz`,
either as $\sigma$ or as FWHM in an ORSO header) sets a `Pointwise` on
the dataset; a two- or three-column file leaves it `None`, which means
_the model's resolution applies_.

```python
from easyreflectometry.data import load_as_dataset, resolution_from_dataset

dataset = load_as_dataset('film.ort')
dataset.resolution_function          # Pointwise, or None
resolution_from_dataset(dataset)     # the same, built from xe
dataset.resolution_function = None   # fall back to the model's
```

A fit smears each dataset with its own resolution. Several datasets of
one model (different angles, contrasts measured with another slit
setting, spin channels) are each compared to the model smeared with the
width they were measured with. The curve a dataset is compared to is
available as

```python
project.model_data_for_experiment_at_index(index)            # unpolarised
project.model_data_for_experiment_at_index(index, 'pp')      # one channel
project.model_data_for_model_at_index(i, q, resolution_function=dataset.resolution_function)
```

The same holds for Bayesian sampling: `Project.prepare_sample()` (or
`MultiFitter.for_experiments(...)` followed by `mcmc_sample()` without a
`DataGroup`) samples each dataset with its own resolution, and
`posterior_predictive_reflectivity(..., resolution_function=...)` draws
the band with it.

### What loading a dataset does to its model

The first dataset loaded onto a model sets the model's background (the
smallest measured value). The model keeps its resolution percentage,
with its value, bounds and fit state: a measured resolution stays on the
dataset. Only a model whose resolution is not a percentage (from a
project saved by an earlier release, or set by hand) is given the
default 5 % when no other experiment uses it. Later datasets loaded onto
the same model change nothing on it.

Earlier releases set the model's resolution to the first dataset's
`Pointwise` instead, so a simulation of the model used those widths. It
now uses the percentage; the fitted and plotted curve of each dataset is
unchanged.

Project files store each dataset's resolution next to its arrays, so a
saved project fits exactly as before it was saved.

### Choosing between the measured resolution and the model's

An experiment that stores measured widths can use either:

```python
project.experiment_has_measured_resolution(index)        # every dataset (channel) stores widths
project.set_experiment_resolution_from_data(index, False) # follow the model's percentage
project.set_experiment_resolution_from_data(index, True)  # back to the measured widths
project.experiment_resolution_kind(index)                 # 'constant', 'data' or 'other'
```

The switch applies to every spin channel of a polarised experiment, and
is refused, changing nothing, when one of them stores no widths. The
widths stay in the dataset's `xe` meanwhile, so switching back restores
them. When no dataset of the model follows its percentage any longer, a
free percentage is fixed. `'other'` describes what neither choice is: a
percentage or spline of the dataset's own, a model whose resolution is
measured, channels that differ.

## One contrast from several files

A contrast is often measured as several curves, one per incident angle
or wavelength band, each with its own resolution. They can be combined
into a single experiment:

```python
index = project.load_experiment_from_files(['angle1.ort', 'angle2.ort', 'angle3.ort'])
project.append_to_experiment_at_index(index, 'angle4.ort')
```

The points are concatenated and sorted by $q$ and every point keeps the
width it was measured with; overlapping $q$ ranges with different widths
are honoured because a `Pointwise` is exact at its stored points. A
polarised experiment and a file holding several datasets cannot be
merged this way.

Files without a resolution column are handled as follows:

- **Mixed with files that have one.** Their points get the model's
  resolution when that is a `PercentageFwhm`, and the default 5 % FWHM
  otherwise, and a warning says so. Their widths are written into the
  merged `xe`, so the merged experiment uses its measured resolution.
  Set the merged experiment's `resolution_function` yourself if that is
  not what you want.
- **None of the files has one.** The merged experiment has no resolution
  of its own (`None`) and follows the model's, like a single
  three-column file. No warning is emitted.

Appending to an experiment that follows the model's percentage while it
stores measured widths (see above) merges those stored widths with the
new file's, and the experiment keeps following the percentage.

For scripts working on datasets directly,
`easyreflectometry.data.merge_datasets` does the same without a project.

## Polarised experiments

Each spin channel of a `PolarizedDataSet` is a `DataSet1D` and keeps the
resolution of its own file. The fit and the per-channel model curves use
it; a channel without a resolution column follows the model's
percentage. An earlier release applied the first channel's resolution to
every channel.

## Getting an unsmeared curve

Pass a zero-width resolution to one calculation instead of changing the
model:

```python
sharp = project.model_data_for_model_at_index(0, q, resolution_function=PercentageFwhm(0))
sharp = project.sample_data_for_model_at_index(0, q)   # the same
```

The model's resolution is calculator state that a fit running in another
thread reads, so it should not be swapped back and forth for a plot.
