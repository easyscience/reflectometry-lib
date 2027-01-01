# Unreleased

## Bayesian analysis

- New: `mcmc_sample` takes a `seed`. The same seed, settings and
  starting values give the same draws; without one, the seed used is
  returned.
- New: `MultiFitter.mcmc_extend` continues a chain without losing stored
  draws, and `MultiFitter.select_posterior` discards, thins or drops
  outlier chains without sampling again.
- New: `diagnose` reports R-hat, bulk and tail effective sample size,
  Monte Carlo error, autocorrelation time and a Geweke test for each
  parameter, with one status.
- New: credible bands per dataset and spin channel
  (`MultiFitter.predictive_reflectivity`), on the magnetic SLD and on
  volume fractions, at any credible level. A band follows every sampled
  parameter, also those of another model.
- New: the sampling settings and the credible level are part of
  `FitSettings` and saved with the project.
- New: `Project.record_sample` keeps a record of a sampling run, which
  the report shows in a Bayesian section.
- New: the trace plot draws every chain against the generation number.
- Changed: `mcmc_sample` takes its defaults from the fitter's settings.
  The default `thin` is 1; it was 10.
- Changed: the parameters have the values from before the run after
  sampling. They used to stay at one of the last draws.
- Changed: fewer than 7 chains are refused; BUMPS fails with them.
- Changed: `posterior_predictive_reflectivity` and
  `posterior_predictive_sld_profile` use a random subsample instead of
  the last draws, and raise `ValueError` for a column that is not a
  parameter of the model, which they used to skip. The SLD band compares
  the profiles at the same depth; with a free thickness it did not.
- Changed: `arviz` is a runtime dependency.
- Changed: a thinning that would store nothing after the burn-in is
  refused before sampling starts.
- Changed: when only a sampling run is recorded, the reflectivity figure
  of the report shows the datasets of that run.
- Fixed: the progress of a sampling run reported a wrong total.
- Fixed: the posterior of a short run could contain burn-in draws.
- Fixed: a thinned run could fail with an `IndexError`, or overwrite a
  stored draw, when BUMPS replaced an outlier chain.
- Fixed: `PosteriorResults.gelman_rubin` failed for a parameter name
  with a `/`.

## Fitting

- Fixed: `Bumps_newton` ran in raw parameter units and stopped after a
  step or two on reflectivity models. Fits run through the library now
  scale each parameter by its range and mirror it at its limits. From
  starts within 5 % of the range around the optimum it reached the
  optimum in 10 of 10 runs on each test dataset, against none before. It
  is still a local method.
- New: `LMFit_cobyla` takes `rhobeg`, its initial step, as a method
  option. The evaluation budget is kept.

## Performance

- Changed: a refnx evaluation picks its number of threads from the size
  of the calculation. It used to start one per core on every call, which
  cost more than the calculation itself for ordinary datasets. It also
  no longer builds a refnx object model each time. Results are
  unchanged. The refnx example fits of EasyReflectometryApp ran 2 to 7.5
  times faster on a 20-core Windows machine; other platforms have not
  been measured.
- Changed: a model with no layers raises `ValueError` from the refnx
  calculator; it raised `TypeError` before.
- Changed: refnx 0.1.60 or newer is required.
- Changed: a refl1d evaluation, magnetic or not, spreads its
  reflectivity and resolution kernels over several threads when the
  calculation is large enough to gain from it. Results are unchanged.
  This needs refl1d's default numba backend; with another backend refl1d
  runs on one thread as before.

## Data

- New: `Project.load_new_experiment` and
  `Project.load_all_experiments_from_file` take an optional
  `model_index`, the model to bind the loaded data to. Without it
  nothing changes: a single dataset goes to the model at its own index
  (the first model when there is none), the datasets of a multi-dataset
  file to the current model.

## Magnetism

- Fixed: with magnetism on, `reflectity_profile` (and the fit function
  of an unpolarized dataset) returned the `pp` spin channel, so a
  magnetic model's plain curve was R++ and unpolarized data were fitted
  to R++. It now returns the unpolarized reflectivity, (R++ + R+- +
  R-+ + R--) / 2, with the background counted once.
  `polarization_channel` defaults to `None` for this, and returns to it
  when magnetism is switched off; setting a channel selects that channel
  as before, and `None` deselects it. Per-channel calculations and
  polarized fits are unchanged. Projects that fit unpolarized data with
  a magnetic model will fit to different values. reflectometry-lib#499.

## Resolution

- New: the constant resolution is a fit parameter, `Model.resolution`
  (the `PercentageFwhm` percentage, `None` for a measured resolution).
  It is fixed by default, bounded 0 to 100 %, and is fitted, saved,
  constrained and copied with a contrast or a duplicated model like
  scale and background. It is created on first use, so throwaway
  `PercentageFwhm` instances register nothing. A project file stores its
  fit state with the resolution (`fixed`, `min`, `max`, `variance`);
  older files load unchanged, and a saved value above 100 % widens the
  upper bound. reflectometry-lib#272.
- New: `Project.set_experiment_resolution_from_data(index, from_data)`
  switches an experiment between its measured resolution and its model's
  percentage, every spin channel at once (refused, changing nothing,
  when a channel stores no widths), with
  `experiment_has_measured_resolution` and `experiment_resolution_kind`
  to query it. The measured widths stay in `xe`, so switching back
  restores them.
- New: `Project.experiment_resolutions(index)` gives the resolution
  function that smears each dataset (each spin channel) of an
  experiment: the dataset's own, else its model's.
- New: `easyreflectometry.data.datasets_of(experiment)`, the datasets an
  experiment is made of: each measured spin channel of a
  `PolarizedDataSet`, else the experiment itself (was private in
  `project.py`).
- Changed: loading data keeps the model's resolution percentage, with
  its value, bounds and fit state; a measured resolution goes on the
  dataset only. Previously the first dataset loaded onto a model
  replaced the model's resolution with its `Pointwise` (or a fresh 5 %),
  so a simulation of the model used those widths; it now uses the
  percentage. Fitted and plotted curves of the datasets are unchanged.
- Fix: appending a file to an experiment that follows the model's
  percentage while storing measured widths wrote the percentage's widths
  over the stored ones in `xe` and switched the experiment to a measured
  resolution. The stored widths are kept, and so is the choice.
- New: a fit or sampling run refuses, with `FitPreconditionError`, a
  model's free resolution percentage that acts on none of its datasets
  (every one uses its own measured resolution), which the data could not
  constrain.

# Version 2.2.0 (10 Dec 2026)

## Data and reports

- New: the summary report has a volume fraction figure, one panel per
  model on a shared z axis (`Summary.save_volume_fraction_plot` for the
  PDF, an interactive plotly figure in the HTML report).
- New: `DataSet1D.source_files`, the file(s) a dataset was loaded from,
  as given to the loader. Every `Project` loader records it (each
  channel of a polarized experiment its own), `merge_datasets` and
  `append_to_experiment_at_index` combine them, and a project file keeps
  them (`experiments_source_files`; older files load with none).
- New: the summary report gives the date and time it was made, the
  versions of easyreflectometry and easyscience, the data file names of
  each experiment (names only, not folders) and the calculator's
  version. `Summary(project, software={...})` lists further software
  first; the app names itself there. The unused "Measured intensity
  range" unit was removed.
- Fix: each section of the summary report (project information, sample,
  experiments, refinement) is a table of its own. They were rows of one
  table, so the longest cell of any section (typically the project
  description) set the width of the parameter values' column and left a
  wide gap between each value and its unit. In the PDF, whose converter
  shares a table's width out evenly over its columns, the tables now
  have set column widths, so parameter names no longer wrap in a quarter
  of the page.

## Fitting

- Fix: an LMFit `leastsq` fit starts a free parameter that sits on one
  of its (two) bounds `LEASTSQ_BOUND_OFFSET` (1e-4) of its range inside
  it, and warns that it did. Before, it only warned: `leastsq`'s bound
  transform has no slope at the bound, so such a parameter was not moved
  and the fit could stop far from the minimum. Refitting after a fit
  that ended on a bound started exactly there. On `e361r.txt`, from
  starts near the optimum with the D2O SLD on its upper bound, the fit
  stopped at about three times the attainable χ² (see
  `tests/integration/convergence/reference.md`). A parameter with a
  bound on one side only is still just reported.
- New: BUMPS restarts in `FitSettings`. Every BUMPS method takes
  `starts` (runs from different starting points, the best kept) and
  `jump` (restart distance from the best point, as a fraction of each
  range; 0 restarts at random), and `Bumps_simplex` its initial simplex
  size `radius`. A GUI listing `option_schema` offers them. LMFit's
  `powell` and `cobyla` still have no options: their scipy options
  replace LMFit's own, iteration budget included.

## Calculators

- Fix: the refl1d `sld_profile` and `magnetic_sld_profile` now give z as
  depth below the top (superphase) interface, as refnx does. Before, the
  profile values were reversed but z was not, so the profile was shifted
  by the difference of refl1d's two outer margins, which follow the
  outer roughnesses: about 80 Å for a 2 Å top and a 30 Å substrate
  roughness. Volume fraction profiles, which put z = 0 at the top
  interface, did not line up with it.

## Resolution

- Fix: a dataset without a measured resolution (no sQz), loaded onto a
  model that already has a dataset, is smeared with 5 % FWHM. Before, it
  followed the model's resolution, which is the first dataset's measured
  `Pointwise` when that one had sQz, so it was fitted and plotted with
  another file's widths. It still follows the model when the model's
  resolution is a percentage. The same holds for a polarized channel
  without sQz next to one with it, and for an experiment moved to
  another model with `Project.set_model_for_experiment`.

## Samples

- New: `VolumeFractionProfile.materials` maps each component to the
  material it stands for (the first of a merged group; `None` for a
  group made by `grouped()`), e.g. to colour a trace by material.
- New: `VolumeFractionProfile.excursions()` lists the components whose
  fraction leaves `[0, 1]`, with their lowest and highest fraction and
  the depths of both, so a program can report an inadmissible profile
  without catching the warning. `VolumeFractionWarning` is built from it
  and now also reports a fraction above one.
- Fix: `plot_volume_fraction` widens the upper y-limit when a fraction
  exceeds one. Before, the limit was fixed at 1.05 and such a fraction
  was clipped, contrary to the docstring.
- Fix: `load_orso_model` reads a `FunctionTwoElements` sub-stack (a
  gradient between two materials) as a multilayer of slices, each a
  `MaterialMixture` of the two end materials with the fixed fraction the
  block's function gives at that slice. Before, it raised
  `AttributeError: 'FunctionTwoElements' object has no attribute 'sequence'`.
  An end material that a plain layer of the stack also uses is that
  layer's material, so editing the layer moves the gradient. A gradient
  as the first or last stack item raises `ValueError`; the ambient and
  the substrate must be plain layers.

# Version 2.1.0 (1 Dec 2026)

## Multiple contrasts

- Fix: `derive_contrast` (and `Project.add_contrast`) used a
  `ReplaceMaterial` whose replacement is of another class than the
  material it replaces, e.g. a `MaterialDensity` for a plain `Material`.
  Before, the replacement was dropped without an error: the contrast got
  a default `Material` whose SLD was tied to the replaced one, so it
  stayed the reference contrast. `references.rebuild` now raises
  `ValueError` when a kept child cannot be placed in the copy, instead
  of building a default object in its place.

## Samples

- Behaviour change: `Project.replace_models_from_orso` names the new
  model after the sample (`model.name`, e.g. the ORSO file's sample
  name) instead of storing that name in
  `model.user_data['original_name']`, which is no longer set. Before,
  the model's own name stayed `Model`, so a program showing the stored
  name had to clear it for a rename to show. `add_sample_from_orso`
  names its model after the sample too; it used to name it `Model`.
- New: `easyreflectometry.sample.labels.layer_labels(models)` gives a
  readable name to every layer of a set of models
  (`{id(layer): label}`), e.g. to label their parameters as the app's
  parameter table does. A layer alone in its assembly goes by the
  assembly's name, a layer of a multilayer by its own; layers of one
  model still named alike go by assembly and position (`Twins layer 2`),
  and a layer shared by several models is labelled once.

# Version 2.0.0 (12 Nov 2026)

Built on easyscience 3. Code written for 1.x needs the renames below,
and project files saved by 1.x no longer load. Stay on 1.9 to keep using
easyscience 2.

## Dependencies

- Requires `easyscience>=3.0.2,<4`.

## Calculators

- Behaviour change: the refnx and refl1d calculators read the model when
  they calculate, instead of keeping a copy of every value that the
  model had to push to them. Value and structural edits (a layer added,
  a material swapped, an assembly removed) need no extra step, so
  `model.generate_bindings()` after a change is no longer needed.
- Behaviour change: refl1d now oversamples before smearing. It always
  meant to: it evaluates the kernel on 21 evenly spaced points per data
  point, reaching 3.5 resolution widths beyond the data. Earlier
  releases asked for this in a way refl1d 1.0 ignores, so every smeared
  refl1d curve was convolved on the data points only. On the
  reflectivity/analysis validation data that was up to 26 % off; it is
  now within 1.5 %, and refl1d agrees with refnx much more closely. Fits
  with refl1d give different, more accurate results, and are about 3
  times slower (up to 15 times for thick repeated multilayers).
- `include_magnetism` is now also switched off when the last magnetic
  layer leaves the models some other way (a layer or an assembly
  removed, or a model removed from the project). It is never switched on
  by itself, and a value set explicitly is kept.
- A calculator serves exactly the project's models:
  `Project.remove_model_at_index` and assigning `Project.models` update
  it.
- The calculator factory can no longer be pickled; save projects to file
  instead.

## Fitting

- `AvailableMinimizers` is now `Minimizers` (same member names); import
  it with `from easyreflectometry import Minimizers`.
- `get_fit_parameters()` is removed; use `get_free_parameters()`, or
  `get_all_parameters()`. `get_parameters()` is removed too.

## Parameters

- Parameters have no `name` any more; their label is `display_name`
  (`layer.thickness.display_name == 'thickness'`). Layers, materials,
  assemblies and models keep `name`.

## Project persistence

- Behaviour change: projects are saved as `file_format=4`, and files
  written by easyreflectometry 1.x (`file_format` 2, 3 or none) are
  refused with a message. Re-create such a project with 2.0, or open it
  with 1.9.
- Collections keep their `name` across a save and reload, and the model
  list keeps its next colour.
- No longer written: `materials_not_in_model` (the `materials` list
  holds every material), `fitter_minimizer` (part of `fit_settings`) and
  the by-name `experiments_models` (experiments are matched by
  `experiments_model_indices`). `as_dict` lost its
  `include_materials_not_in_model` argument.
- `DataSet1D` no longer has `as_dict`/`from_dict`; experiments are saved
  with their project.

## Samples

- Fixed: `SurfactantLayer.constrain_solvent_roughness` and
  `Bilayer.constrain_solvent_roughness` raised `AttributeError` when the
  solvent roughness was already constrained, e.g. one solvent layer
  shared by two contrasts. The second call now rewires it, and the tie
  is now kept when the project is saved and reloaded.

## Documentation

- The tutorials and the example notebooks use the 2.0 API.
- The magnetism tutorial compared refl1d's mm cross-section with
  EasyReflectometry's pp and labelled refl1d's channels in the wrong
  order; it now compares like with like.

# Version 1.9.0 (19 Oct 2026)

## Multiple contrasts

- New `easyreflectometry.contrasts`: a contrast is an ordinary model
  whose structure is shared with another model, by identity (one
  assembly or material object in both) or by equality
  (`constrain_equal`).
  `Project.add_contrast(reference_index, name, substitutions)` builds
  one: `ReplaceMaterial(old, new)` swaps a material or a mixture's
  component (e.g. the solvent of every hydrated layer and the bulk at
  once), `ReplaceFormula(target, formula)` re-formulates a
  `LayerAreaPerMolecule` or `MaterialDensity` (isotopic substitution).
  Untouched assemblies are shared; a touched one is copied with its
  other materials shared and its parameters tied to the reference's.
  `substitution_candidates(model)` lists what can be substituted;
  `Project.contrast_reference` gives the model a contrast was derived
  from.
- `Project.plan_link(follower, reference)` lays out the equalities tying
  two models of one layout, row by row with a reason (scale and
  background stay per contrast, material chemistry is left to the
  caller); `apply_link` ties all of them or none and `unlink` removes
  them again, restoring each parameter's value, bounds and fixed state.
  `Project.detach(model_index, parameter)` frees one parameter for one
  model, copying a shared assembly for that model when needed.
  `Project.parameter_models(parameter)` lists the models a parameter
  belongs to.
- `SurfactantLayer`/`Bilayer.constrain_multiple_contrast` ties are now
  user constraints, so they are saved with the project.

## Project persistence

- Behaviour change: objects used in several places (a material in two
  layers, an assembly in two models, a solvent inside mixtures) are
  saved once and are one object again after loading; previously each
  place came back as an independent copy, so edits no longer reached the
  other places and the materials list filled with duplicates. A file an
  older release would read as another project is written as
  `file_format=3`, which it refuses: the models share objects, an
  experiment is left out of the fit, or an experiment's model has a name
  several models have (older releases pair by name). Other files keep
  `file_format=2`.
- The materials list is saved in order, unused materials included
  (`materials`), whatever `include_materials_not_in_model` says.
- An experiment's model is saved by index (`experiments_model_indices`)
  as well as by name, so models with equal names keep their experiments.
  Older files, an ambiguous name or an experiment without a model are
  reported in `Project.load_report` instead of raising or binding
  silently.
- `Project.load_report` now collects every warning of a load; it used to
  keep only the fit settings' ones.
- Contrast provenance, links and each experiment's `include_in_fit` are
  saved.
- A shared object of the wrong class in a file is reported in
  `Project.load_report` and replaced by a default, like a missing one.

## Experiments and models

- Behaviour change: a loaded dataset gives its model a background and a
  resolution only when no other experiment uses that model; loading a
  second contrast or angle onto a model no longer overwrites what the
  first set. Each dataset keeps its own measured resolution as before.
  Loading several datasets from one file adds all of them or none.
- `Project.remove_experiment(index)` removes an experiment, keeps the
  keys contiguous and returns the old-to-new key table;
  `set_model_for_experiment`, `model_index_for_experiment` and
  `experiments_for_model` replace reaching into `experiments`.
- Behaviour change: `Project.remove_model_at_index` no longer removes
  the experiment at the same index. Experiments bound to the model are
  removed or rebound only on request (`experiments='remove'` or a model
  index; a `ValueError` without it); parameters of other models tied to
  it become independent, inequality constraints on it are removed and
  the others are re-pathed. `plan_model_removal` reports all of that
  beforehand, and `move_model` re-paths inequality constraints too.
- Fixed: a model with conformal roughness or thickness can be assigned
  to `Project.models` (default limits were applied to the dependent
  layers).

## Fitting

- `DataSet1D.include_in_fit` / `PolarizedDataSet.include_in_fit`:
  `Project.prepare_fit()` fits the included experiments. A parameter of
  a fitted model that follows a free parameter of a model left out of
  the fit keeps it free (`prepared.added_roots`); the left-out data does
  not enter the fit. An experiment without a model raises
  `FitScopeError` unless `skip_invalid=True`.
- `Project.record_fit(prepared, results, status)` keeps a `FitRun`
  record (`Project.last_fit`) of the last run: its datasets by
  experiment key, pooled objective and classical chi-square, degrees of
  freedom and reduced chi-square, and per-dataset chi-square, chi-square
  per point and share of the objective. It no longer depends on the
  current model.
- Behaviour change: `PreparedFit.finalize` no longer gives per-dataset
  reduced chi-square values (their degrees of freedom belong to the
  pooled fit); `MultiFitter.fit` writes the pooled statistics to the
  `DataGroup`.
- The summary counts the parameters of every model, lists them all with
  their model's name and reports the goodness of fit of `last_fit`.

## Resolution functions

- The resolution function now follows the model and the dataset, not the
  calculator. One calculator serves every model of a project but held a
  single resolution function, so when two models (two contrasts) had
  different `Pointwise` resolutions both were smeared with whichever was
  set last. The calculator keeps one resolution per model
  (`set_resolution_function(resolution, model_id)`), `Model` registers
  its own on every interface assignment and engine switch (which
  previously reverted the model to the 5% default until the resolution
  was set again), and `reflectity_profile`,
  `reflectivity_profile_channel` and `polarized_reflectivity_profiles`
  accept an explicit `resolution_function`. The per-model
  `CalculatorFactory()` workaround in the multi-contrast tutorial is no
  longer needed.
- A `DataSet1D` carries the resolution it was measured with
  (`resolution_function`, a `Pointwise` built from its sQz column on
  load; `None` means the model's resolution applies).
  `MultiFitter.for_experiments`, `fit_polarized` and
  `fit_single_data_set_1d` smear each dataset with its own resolution,
  so several datasets of one model — different angles, contrasts or spin
  channels — are each fitted with the width they were measured with.
  Each channel of a polarized experiment keeps its own resolution;
  previously the first channel's was used for all of them.
  `Project.model_data_for_experiment_at_index` returns the curve the fit
  compares an experiment (or one of its channels) to, and
  `model_data_for_model_at_index` takes an optional
  `resolution_function`. Project files store a dataset's resolution next
  to its arrays (a fifth entry, a sixth per polarized channel); older
  files derive it from the stored `xe` on load.
- Several measured curves of one contrast can be combined into a single
  experiment: `Project.load_experiment_from_files(paths)` and
  `Project.append_to_experiment_at_index(index, path)`, built on
  `easyreflectometry.data.merge_datasets`. Points are concatenated
  sorted by q and every point keeps its own width; `Pointwise.smearing`
  returns the stored per-point widths exactly when evaluated at the data
  points (so overlapping angles with different widths at the same q are
  honoured) and interpolates from sorted points otherwise. Mixing files
  with and without a resolution column fills the latter from the model's
  percentage resolution and warns.
- `easyreflectometry.data.resolution_from_dataset` gives a dataset's
  measured resolution, or `None`.
- Bayesian sampling follows suit. `MultiFitter.mcmc_sample()` can be
  called without a `DataGroup` on a fitter built with `for_experiments`
  and then samples each dataset (each spin channel of a polarized
  experiment) with its own resolution; given a `DataGroup`, curve _k_ is
  sampled as dataset _k_ (its model, channel and resolution) rather than
  as model _k_, and a curve count that differs from the datasets is
  refused. `Project.prepare_sample()` builds that fitter with a snapshot
  of the project's settings taken when it is called (as `prepare_fit`
  does) and its inequality constraints; experiments left out by
  `skip_invalid` are listed in the fitter's `skipped`. Previously every
  curve was smeared with its model's resolution, so the posterior
  disagreed with the classical fit whenever a model had several
  datasets.
- Fixed: `MultiFitter.fit(data)` on a `for_experiments` fitter with two
  datasets on one model failed on the second curve (it indexed the
  de-duplicated model list by curve). Each curve's model curve, SLD
  profile and model are now written for that curve's own model.
- Behaviour change: the curves of a `DataGroup` are paired with models
  (or datasets) in the order of their `Qz_<n>` numbers, so `Qz_10` comes
  after `Qz_2` and a `DataGroup` built out of order is no longer
  mis-paired. Curves whose suffix is not a number keep their order.
- `Project.sample_data_for_model_at_index` and
  `posterior_predictive_reflectivity` bind the resolution they need to
  the one calculation instead of swapping the model's resolution and
  restoring it afterwards. The model's resolution is calculator state
  that a fit running in another thread reads, so the swap could smear a
  fit evaluation with zero width. The posterior band still applies the
  draws to the model's parameters while it runs.
- New user-guide page _Resolution_: which resolution a model, a dataset,
  a fit and a polarized experiment use, loading several files as one
  contrast, and getting an unsmeared curve.

## Volume fraction profiles

- New volume fraction (occupancy) profiles:
  `Sample.volume_fraction_profile()` /
  `easyreflectometry.sample.volume_fraction_profile()` return the volume
  fraction of every component of a sample versus depth, built from the
  sample tree alone and smeared with the same error-function kernel as
  the SLD profile, so the fractions sum to one and reproduce the SLD
  profile. `Project.volume_fraction_data_for_model_at_index` returns
  them as `DataSet1D` objects and
  `easyreflectometry.plot.plot_volume_fraction` draws them. Materials
  with equal name and SLD are merged by default; `profile.grouped(...)`
  merges and renames traces for presentation. A `VolumeFractionWarning`
  reports fractions below zero (very unequal roughness around a thin
  layer) instead of clipping them.

## Collections

- Collections (`LayerCollection`, `MaterialCollection`, `Sample`, ...)
  now deserialize each item through the item's own `from_dict`. The
  generic `EasyList.from_dict` path called every item's constructor with
  the stored keys, so a collection holding a `MaterialDensity` (whose
  `sld_coupled` key is not a constructor argument), or any nested item
  that restores state in `from_dict`, failed to load or lost that state.
  Copying such a collection (`copy.deepcopy`) is fixed the same way.
- A collection constructed with an explicit `protected_types` list no
  longer has those classes swallowed as items by the legacy list-valued
  keyword handling, so a collection declaring protected types now
  round-trips through `as_dict`/`from_dict`.

## Materials

- Behaviour change: `MaterialDensity.sld_coupled` now reports the live
  state. Removing the density dependency from `sld`/`isld` directly,
  with `unconstrain()` or a raw `make_independent()`, makes it read
  `False` (it kept reporting `True`), so the manually entered values are
  saved instead of being dropped, and setting `sld_coupled = True`
  afterwards restores the density coupling instead of being a no-op. A
  user constraint placed on a decoupled `sld` still reads as decoupled.
- Behaviour change: setting `sld_coupled = True` on a decoupled material
  whose `sld`/`isld` carry a user constraint (`constrain`,
  `constrain_equal`) now replaces that constraint with the density
  coupling; the setter used to return without restoring it. The
  constraint's persistence marker is removed with it, so a saved project
  no longer records the material's internal density formula as a user
  constraint, which on reload overrode the correct coupling with a
  wrongly scaled value and a frozen molecular weight. The coupling is
  all-or-nothing: freeing only one of `sld`/`isld` is session-only and
  restores as both independent.

## Magnetism

See the new user guide page `user-guide/magnetism.md` for the
conventions and limitations.

- `Model.guide_field_angle` (degrees, refl1d's `Aguide`, default 270: in
  the sample plane) and `Model.applied_field` (tesla, refl1d's `H`,
  default 0) set the field of the polarized calculation. Both are fixed
  parameters by default and are saved with the model; older files load
  with the defaults. A derived contrast keeps them. They are disabled
  (`enabled = False`) unless the model is magnetic and the calculator
  models magnetism; refnx ignores them.
- `Project.magnetic_sld_data_for_model_at_index` follows the model's
  field. `spin_up`/`spin_down` are now described and named as the
  nuclear SLD plus or minus the magnetic SLD _along the field_; they are
  the spin potentials only for a moment parallel to the field. New
  entries: `rho_m_perp` (the magnetic SLD across the field) and the
  model's `guide_field_angle` and `applied_field`.
  `easyreflectometry.special.calculations.field_frame_components` does
  the projection. `easyreflectometry.project.GUIDE_FIELD_ANGLE` remains
  as the default value only.
- New `MaterialMagnetic`: a `MaterialDensity` with a fittable
  `magnetic_moment` in Bohr magnetons per formula unit and a derived
  `rho_m = N * moment * p`, with `p = 2.6991e-5 angstrom`
  (`special.calculations.MAGNETIC_SCATTERING_LENGTH`). Defaults are bulk
  iron. The magnetic SLD stays derived when `sld_coupled` is off.
- New `Layer.rho_m_coupled`: the layer's `magnetism.rho_m` follows the
  material's `rho_m`, while the layer keeps its own `theta_m`. Replacing
  the material or the magnetism, removing the magnetism or
  unconstraining `rho_m` keeps the coupling consistent; uncoupling keeps
  the value and makes `rho_m` an ordinary fixed parameter again. Saved
  with the layer.
- New read-only `MaterialDensity.number_density` (formula units per
  angstrom^3), and
  `special.calculations.number_density_from_mass_density` /
  `mass_density_from_number_density`.
- ORSO model import reads `magnetic_moment` (with a mass or number
  density and a formula: a `MaterialMagnetic` with a coupled layer; with
  an SLD and a number density only: a direct `rho_m`) and
  `number_density`. Behaviour change: formula materials given by number
  density, including those orsopy resolves from its database, previously
  imported with SLD 0. An unknown density or moment unit is now ignored
  with a warning instead of being read as the default unit; a mass
  density in an unknown unit previously counted as g/cm^3.
  `relative_density`, disagreeing densities and repeated magnetic layers
  are warned about. A negative moment, or one above the default fit
  bounds, imports with its value: `MaterialMagnetic` widens the bounds
  of an explicitly given moment instead of refusing it.
- `Project.add_sample_from_orso` and `replace_models_from_orso` refuse a
  sample with magnetic layers when the calculator cannot model magnetism
  (`NotImplementedError`), before the project is changed; they used to
  add or replace the model and then fail.
- A user constraint on a coupled layer's `rho_m` now reads as
  `rho_m_coupled = False`: it is exported, saved and kept on a material
  change as the user constraint it is, instead of being taken for the
  material coupling and overwritten.
- `Project._sync_parameter_states` fixes parameters that act on nothing:
  the field of a model that is not magnetic or whose calculator cannot
  model magnetism, and the moment (and, with the nuclear SLD decoupled,
  the density) of a `MaterialMagnetic` no layer is coupled to, unless a
  user constraint refers to it. They used to stay free and enter the
  fit.
- ORSO model export writes the moment of magnetic layers on
  density-defined materials, and the manual SLD of a decoupled
  `MaterialDensity`. Losses (a magnetic SLD without a density to convert
  with, a moment direction other than 270, a non-default field in
  `Model.as_orso`) are warned about.

## Analysis

- `posterior_predictive_reflectivity` takes an optional
  `resolution_function`, so the posterior predictive band can be smeared
  with the resolution the fit used for a dataset rather than the model's
  current one. The resolution is bound to the evaluator; the model is
  not touched.

# Version 1.8.0 (18 Sept 2026)

## Project persistence

- `Project.save_as_json` now writes atomically: the file is serialized
  first, written to a temporary file in the project directory, synced
  and moved into place, so a failure while serializing or writing leaves
  a previously saved `project.json` untouched. An existing file keeps
  its permissions; a new one gets the ordinary umask-derived mode
  instead of the owner-only mode of a temporary file.
- Behaviour change: `save_as_json`, `create` and `load_from_json` raise
  instead of printing to stdout. `save_as_json` raises `FileExistsError`
  when the file exists and `overwrite` is False, `ValueError` when the
  project cannot be serialized (a `TypeError` from the encoder is
  reported as `ValueError` too) and `OSError` when the file cannot be
  written. `create` raises `FileExistsError` when the project directory
  already exists and `load_from_json` raises `FileNotFoundError` when
  there is no file at the path. Scripts that relied on these calls
  silently continuing must catch the exceptions.

## Data containers

- Removed the unused `DataStore` and `ProjectData` classes from
  `easyreflectometry.data`. Their `as_dict`/`from_dict` methods had
  never worked (the former raised a `TypeError`, the latter recursed
  into a `KeyError`) and nothing in the library, the GUI or the docs
  used them; `Project` keeps experiments in its own dictionary. Code
  that imported `ProjectData` from `easyreflectometry.data` must switch
  to `Project`.
- `Project.as_dict` now always records an experiment's name and model,
  not only when the experiment carries x-uncertainties. Previously an
  experiment with `xe` set to `None` saved without them and the project
  then failed to load.

## Data loading

- Plain text files with more than four columns now load (issue #376).
  The loader unpacked every column into `Qz, R, sR, sQz`, so a file
  carrying a fifth column (wavelength, for instance) failed with
  `ValueError: Failed to load data`. Columns are now read by position in
  the ORSO order and further **numeric** columns are ignored. A trailing
  text column, or rows of differing width, are still an error. A
  single-row file loads as well.
- The error columns of a plain text file are documented as **standard
  deviations**, matching the ORSO default; they are squared to obtain
  the stored variances. Plain text carries no convention marker, so a
  file holding variances is mis-scaled and the loader cannot detect it.
  This has always been the behaviour; it is now stated in the `load`
  docstring.
- `merge_datagroups` uses `scipp.concat` instead of `scipp.concatenate`,
  which current scipp releases no longer provide. Merging data groups
  that share a key failed with an `AttributeError`.

## Models

- `ModelCollection(interface=...)` with no models now builds its default
  model correctly. The default was passing the calculator interface
  positionally into `Model`, where it landed as the `sample` argument,
  so constructing a collection with a real calculator and no models
  failed.

## Materials

- New `MaterialDensity.sld_coupled`. A `MaterialDensity` derives `sld`
  and `isld` from its chemical formula and mass density; this property
  switches that coupling per material. Set to `False`, `sld` and `isld`
  become independent parameters that can be set and fitted directly,
  keeping their current values, while `density` and the formula stop
  affecting the reflectivity. Setting it back to `True` recomputes the
  SLDs from the current formula and density and discards the manual
  values. The state is serialized, including the manual SLDs of a
  decoupled material; project files from before this release load as
  coupled.
- Assigning `MaterialDensity.chemical_structure` now updates the
  molecular weight along with the scattering lengths. Only the
  scattering lengths were updated before, so after a formula change the
  derived SLD mixed the new scattering length with the old molecular
  weight. SLDs of materials whose formula was changed after construction
  should be recomputed.
- Behaviour change: `MaterialDensity.molecular_weight` is a read-only
  `DescriptorNumber` and no longer a `Parameter`. It is a constant of
  the formula and only `density / molecular_weight` enters the SLD, so
  freeing it alongside the density made a fit degenerate.
- Behaviour change: assigning an invalid formula to
  `MaterialDensity.chemical_structure` raises `ValueError` and leaves
  the material unchanged. An empty string, or one without any element
  symbol, used to be accepted as an empty formula with zero scattering
  length. An unknown element already raised, but only after the formula
  string had been stored, leaving the material half-updated.
- The unit metadata of a `MaterialDensity` is now dimensionally correct
  (issue #377, dimensional part). `sld` and `isld` reported the unit
  `kmol/m^5`, and `scattering_length_real`/`scattering_length_imag`
  carried the SLD unit `1/angstrom^2` although they are lengths. The
  scattering lengths are now in `angstrom` and the derived SLDs in
  `1/angstrom^2`, like those of every other material. Values are
  unchanged; only code that read the `unit` of these parameters, or the
  unit in the material's string representation, sees a difference. The
  library-wide convention that SLD _values_ are stored in units of 1e-6
  `1/angstrom^2` while the declared unit is `1/angstrom^2` is not
  changed by this fix: EasyScience strips numeric scale factors from
  units, so `1e-6/angstrom^2` cannot be declared, and storing true
  `1/angstrom^2` values would change the public API, every saved project
  and the calculator boundaries. That part of #377 stays open.
- `MaterialCollection.duplicate_material` keeps the type of the material
  it copies. It always built a plain `Material`, so duplicating a
  `MaterialDensity`, `MaterialMixture` or `MaterialSolvated` lost the
  subclass. The duplicate is also bound to the collection's calculator
  interface now.

## Calculators

- Removed the BornAgain calculator, the
  `easyreflectometry.calculators.bornagain` package. Its registration
  had long been commented out, so `CalculatorFactory` never offered it
  and no supported workflow reached it. The available engines are refnx
  and Refl1D. Code that imported from `calculators.bornagain` directly
  will fail with `ModuleNotFoundError`.

## Summary report

- The parameter table leaves the uncertainty cell empty for a parameter
  that has not been fitted. It used to print `0.0`, which read as a
  perfectly determined value.

## Dependencies

- `easyscience` is now required as `>=2.5.1,<3`. Release 1.7.0 declared
  it without bounds, which let a resolver pick the pre-2.0 series; that
  series lacks the `easyscience.variable` module this library imports
  and fails on `import easyreflectometry`.

## Parameter constraints

- New equality-constraint helpers `constrain`, `constrain_equal`,
  `unconstrain`, `constrain_to_sum` and `derived_parameter`
  (`easyreflectometry.constraints`), thin wrappers over the EasyScience
  parameter-dependency mechanism. Constraints created through these
  helpers survive project save/load; raw `make_dependent_on` calls do
  not. A standalone `derived_parameter` is session-only: it has no
  structural path and a saved project cannot reference it.
- New inequality constraints
  (`easyreflectometry.inequality_constraints`): declarative
  `InequalitySpec` objects (`t_head < t_tail`, `t1 + t2 <= 90`)
  registered on the project (`Project.add_inequality_constraint` and
  friends) and enforced as penalties on the BUMPS fit problem, including
  via `MultiFitter.for_experiments`-built fitters driven through the raw
  `easy_science_multi_fitter.fit(...)`. Engines that cannot enforce them
  (LMFit, DFO-LS) raise instead of silently dropping physics. Older
  project files without the new keys load unchanged; files saved with
  constraints keep the file format at 2 (old readers ignore the additive
  keys and lose the constraints).
- New `clamp_sum_partners` / `restore_sum_partners`: a
  `constrain_to_sum` remainder can be driven negative by a fit that
  pushes the partners past the total (a layer of negative thickness).
  `clamp_sum_partners` caps each partner's `max` at the headroom it
  leaves, sharing the slack in proportion to the current values;
  `restore_sum_partners` hands the original maxima back and is
  idempotent. The stashed maxima are persisted by structural path, so
  the round trip survives project save/load. New `is_constrained_to_sum`
  reports whether a parameter carries a `constrain_to_sum` dependency,
  including after a reload.
- New `easyreflectometry.UnitError`, raised by `check_units` for a unit
  problem in an inequality constraint. It subclasses `ValueError`, so
  existing `except ValueError` handlers keep working, but callers no
  longer have to match message substrings.
- New `Model.total_thickness`: a read-only derived parameter equal to
  the summed thickness of the layers between superphase and subphase,
  rebuilt whenever the layer structure changes. New
  `conformal_thickness` / `conformal_roughness` toggles on assemblies,
  also accepted as `Multilayer` / `RepeatingMultilayer` constructor
  arguments and serialized from the current graph state, so the ties are
  rebuilt on `from_dict`.
- Structural parameter paths (`Project.parameter_path` /
  `Project.resolve_parameter_path`) address parameters stably across
  save/load.
- `Parameter.bounds = (lo, hi)` assignments in tutorials, notebooks and
  integration tests migrated to `.min` / `.max`.
- ORSO model loading now uses the parsed `SampleModel` as-is, so named
  materials, sub-stacks and composits are no longer dropped (named
  materials previously read back with SLD 0).

## Polarization

All four polarization channels (pp, pm, mp, mm) are now available from
the refl1d calculator. Previously only the non-spin-flip pp channel was
returned.

- New `LayerMagnetism` sample element. `Layer` takes an optional
  `magnetism` with fittable, serialized `Parameter`s `rho_m` (magnetic
  SLD) and `theta_m` (in-plane moment angle). Adding a magnetic layer
  turns on `include_magnetism` on the calculator, or raises
  `NotImplementedError` if the backend cannot do magnetism. Removing the
  last magnetic layer turns it off again. `Model.has_magnetism`,
  `CalculatorBase.supports_magnetism` and
  `Project.calculator_supports_magnetism` report the current state.
- New `PolarizedDataSet` groups per-channel `DataSet1D` objects (one
  file per channel; NSF experiments use 'pp'/'mm' only, spin-flip
  channels are optional) into one experiment that shares a single model.
  `Project.load_polarized_experiment(paths)` loads from an explicit
  channel-to-file mapping.
  `Project.suggest_polarized_channel_assignment(paths)` fills that
  mapping from the ORSO header polarization (`pp`/`mm`/`pm`/`mp` only).
  Partially analysed observables such as `po`/`mo` (channel sums) and
  `op`/`om`/`unpolarized` are left for the user. For plain text files
  the mapping comes from filename tokens (`_uu`/`_up`/`_pp` → pp,
  `_dd`/`_down`/`_mm` → mm, `_ud`/`_pm` → pm, `_du`/`_mp` → mp).
- Experiment and model accessors are channel-aware.
  `Project.experimental_data_for_model_at_index(index, channel=...)`
  returns the `DataSet1D` of one spin channel. `channel=None` (the
  default) still returns the stored experiment.
  `Project.model_data_for_model_at_index(index, q_range, channel=...)`
  calculates one spin cross-section.
  `Project.experiment_is_polarized_at_index(index)` and
  `Project.experiment_channels_at_index(index)` report the polarization
  state. A channel that was not measured raises `KeyError`. An unknown
  channel, or any channel on an unpolarized experiment, raises
  `ValueError`.
- Summary/report figures now plot one measured series per spin channel
  of a polarized experiment, each in its channel colour, plus the
  matching calculated cross-section. Channels that cannot be calculated
  (for example spin-flip on a non-magnetic model) are shown without a
  calculated overlay. Previously a polarized experiment made the report
  figures fail on `PolarizedDataSet.x`.
- The summary experiments table lists one row per spin channel of a
  polarized experiment, named `<experiment> (<channel>)`. It previously
  raised
  `AttributeError: 'PolarizedDataSet' object has no attribute 'x'` and
  crashed anything that read the summary while a polarized experiment
  was loaded.
- New `Project.calculators_supporting_magnetism` lists the available
  calculators that can model magnetic samples, without switching the
  active one. `Project.models_have_magnetism` reports whether any model
  has a magnetic layer. Use these to pick a suitable engine, or to
  refuse one that cannot carry the sample's magnetism, instead of
  hitting an error inside the binding.
- New `Project.magnetic_sld_data_for_model_at_index(index)` returns the
  depth profiles of a magnetic model as `DataSet1D`s keyed `'sld'`,
  `'rho_m'`, `'theta_m'`, `'spin_up'` and `'spin_down'`. The last two
  are the potentials each spin state sees, rho +/- rho_m\*cos(theta_m -
  A). The guide-field angle A is the new module constant
  `GUIDE_FIELD_ANGLE` (270 degrees, refl1d's default and the only value
  the library can currently model). A non-magnetic model raises
  `ValueError`. `Project.model_has_magnetism_at_index(index)` reports
  whether the model is magnetic.
- The magnetic depth profile is now built by smoothing the two in-plane
  components of the moment and converting back, rather than smoothing
  magnitude and angle separately as refl1d does channel by channel. At
  an interface where moments differ by a few degrees across 0/360, the
  smoothed _angle_ used to take the long way around the circle, pass
  through the guide-field direction, and report the full moment as
  longitudinal. That produced a spurious spin-up/spin-down splitting
  exactly at the interface (a 2-degree difference gave the full 2*rho_m
  splitting; it is now the correct ~0.02*rho_m). Collinear samples are
  unaffected. The reported `theta_m` profile is restricted to depths
  that carry a moment (the angle of a zero-length vector is arbitrary)
  and is made continuous within each magnetic region. A profile turning
  from 359 to 1 degree is a 2 degree turn; the wrapped values would plot
  as a full sweep. If the installed refl1d does not expose the microslab
  data the component-safe profile needs, the calculator now raises
  `NotImplementedError` instead of falling back to the angle-smoothed
  profile.
- New `Project.spin_asymmetry_for_experiment_at_index(index)` returns
  the measured spin asymmetry (R++ - R--)/(R++ + R--) of a polarized
  experiment, the matching model curve when the model is magnetic, and
  the number of points dropped. `ye` holds the SA **variance**, as
  everywhere else in the library. Channels measured on different q grids
  are interpolated onto the pp grid (values with the linear weights,
  variances with their squares) only inside the q range both channels
  cover. Outside that range `np.interp` would clamp to the edge value.
  Dropped points are reported as `out_of_overlap_points`. Points where
  R++ + R-- is not above `SPIN_ASYMMETRY_SIGNIFICANCE` (3) times its own
  uncertainty are also dropped. A second, uncertainty-independent guard
  drops points whose denominator is non-positive or smaller than
  `SPIN_ASYMMETRY_CANCELLATION_FRACTION` (1e-3) of |R++| + |R--|.
  Without it, a file with no uncertainties (two columns, or a malformed
  uncertainty array) had no guard, and background-subtracted data could
  put values of +/-1e3 on the axis. Points with a non-finite
  reflectivity or a negative/non-finite variance are dropped rather than
  treated as having no uncertainty. Dropped points are reported by
  reason (`low_significance_points`, `small_denominator_points`,
  `invalid_points`).
- Both channels of a spin asymmetry are validated before use. Empty,
  length-mismatched, non-finite or duplicated q grids are rejected, and
  `experiment_supports_spin_asymmetry_at_index` reports False for them.
  A descending grid is sorted before pairing; `np.interp` silently
  returns nonsense for one.
  `Project.experiment_supports_spin_asymmetry_at_index(index)` reports
  whether both non-spin-flip channels were measured.
- New `calculate_channel(q, model, channel)` on the wrapper (and
  `reflectivity_profile_channel` on the calculator,
  `fit_func_for_channel` on `CalculatorFactory`) evaluates one explicit
  spin channel without touching the global `polarization_channel` state.
- New `MultiFitter.for_experiments(experiments)` builds a fitter with
  one fit function per dataset (one per measured spin channel for a
  polarized experiment, one for an ordinary one) across any number of
  experiments and models, and returns without running the fit.
  `fit_datasets` and `fit_channels` give the flat dataset list in
  fit-function order, so an application can prepare the data arrays and
  drive `easy_science_multi_fitter.fit(...)` from a worker thread.
- New `MultiFitter.record_fit_results(results)` adopts results from such
  a caller-driven fit, so `chi2` and `reduced_chi` describe it instead
  of reporting that no fit was performed. The classical metrics need the
  original data arrays and stay None.
- `rho_m` now takes part in the project's default-limit policy. It is
  created with `default_limits_pending`, and
  `Project._sync_parameter_states` gives it the shared SLD window (-1
  to 10) unless an explicit `Parameter` with its own bounds was passed.
  `theta_m` keeps its explicit 0-360 bounds. Previously both stayed
  unbounded.
- New `MultiFitter.fit_polarized(data)` fits all measured channels of a
  `PolarizedDataSet` simultaneously against the shared model: one fit
  function per channel, common structural parameters, magnetic
  parameters constrained by all channels at once. Returns per-channel
  `FitResults`.
- The refl1d wrapper now caches the four polarized cross-sections per
  model state and (q, dq) grid. They come from a single kernel
  evaluation, so a simultaneous N-channel fit costs about one evaluation
  per iteration instead of N.

- New `polarized_reflectivity_profiles(x_array, model_id)` on the
  calculator (and on `CalculatorFactory`) returns the reflectivity of
  all four spin channels in one calculation as a dictionary keyed
  `'pp'`, `'pm'`, `'mp'`, `'mm'` (in that order). Requires
  `include_magnetism = True`.
- New `polarization_channel` property (accepts
  `'pp'`/`'pm'`/`'mp'`/`'mm'` or the new `PolarizationChannel` enum)
  selects which channel `reflectity_profile` (and therefore fitting)
  returns, so fits can target spin-flip or mm data. Default `'pp'`;
  disabling magnetism resets it to `'pp'`. The channel belongs to the
  currently active calculator instance, not to a model or dataset. It
  affects every subsequent calculation with that calculator.
  `interface.switch(...)` constructs a fresh calculator and resets both
  this and `include_magnetism`.
- New `magnetic_sld_profile(model_id)` on the calculator (and on
  `CalculatorFactory`) returns the nuclear and magnetic scattering
  length density profiles as a tuple `z`, `sld(z)`, `rhoM(z)` (magnetic
  SLD) and `thetaM(z)` (magnetic angle). Requires
  `include_magnetism = True`; refl1d only.
- Magnetic calculations now always build all four refl1d cross-sections,
  so they may take somewhat longer than before. pp results are
  unchanged.
- Bug fix: `include_magnetism = True` on a refnx-backed calculator now
  raises `NotImplementedError`. Previously it was silently accepted (the
  guard sat on a property the calculator never called) even though refnx
  magnetism is not supported.
- Bug fix (pre-existing): disabling magnetism after layers were created
  with it enabled used to leave refl1d `Magnetism` objects on the slabs,
  and a later unpolarized calculation raised `AttributeError` inside
  refl1d. Disabling magnetism now strips the magnetic state from
  existing layers. Magnetic parameters (`rhoM`/`thetaM`) are kept in a
  per-layer store inside the wrapper, so they survive a
  disable/re-enable cycle and are re-attached when magnetism is enabled
  again. `update_layer` also accepts the magnetism keys one at a time.

## ORSO file handling

- Binary ORSO (`.orb`, NeXus/HDF5) files are read and written alongside
  `.ort` text files. The format is detected from the ORSO banner line or
  the HDF5 magic bytes, not the file extension, so a file that carries
  the banner but fails to parse now raises instead of being silently
  re-read as plain text (which dropped the whole header, polarization
  included). `.orb` support needs `h5py`, available as the new `orb`
  extra; `orsopy` is pinned to `>=1.2`.
- New ORSO export. `Project.save_experiment_as_orso(path, index=None)`
  writes an experiment (`.ort` or `.orb`), with the model, when set,
  serialized as `data_source.sample.model`. Backed by the new
  `save_orso_experiment`, `orso_datasets_from_experiment` and
  `sample_to_orso_model` in `easyreflectometry.orso_utils`. A polarized
  experiment becomes one file with one `data_set:` block per spin
  channel. `Model.as_orso` now returns the ORSO model-language
  dictionary (slab representation) rather than the internal `as_dict`.
- Repeating multilayers survive a round trip. Loading resolves the ORSO
  stack with `resolve_stack()` instead of flattening it, so a sub-stack
  keeps its repetition count and comes back as a `RepeatingMultilayer`;
  export writes it with the inline `N ( ... )` stack syntax.
- Units declared in the file are honoured: `Qz` in `1/nm`, lengths in
  `nm` (the ORSO default) and SLDs in `1/nm^2` are converted on load,
  instead of being read as angstrom-based numbers.
- Resolution and error columns are read more carefully. A column
  declared `value_is: FWHM` is converted to sigma on load, `nan` entries
  in `sQz` are filled by interpolating over the valid points, and
  partially missing error columns warn rather than propagating `nan`
  into a fit. Stored `Pointwise` resolutions remain variances, so saved
  projects round-trip without migration.
- `Project.load_polarized_experiment_from_file(path)` loads a polarized
  experiment from a single multi-dataset ORSO file, classifying each
  `data_set:` block by its own `instrument_settings.polarization`
  header. Only `pp/pm/mp/mm` are mapped; a file with an unmappable or
  duplicated channel raises rather than guessing. Supported by the new
  `channel_from_orso_polarization` and
  `detect_polarization_channels_per_dataset` in
  `easyreflectometry.data`.
- New `easyreflectometry.data.dataset_from_datagroup` builds a
  `DataSet1D` from one dataset of an already-loaded `DataGroup`, and
  keeps the parsed ORSO header on the dataset as `orso_header` so
  exporters can reuse the original provenance. `load_as_dataset` and the
  project loaders accept a pre-loaded `DataGroup`, so importing a file
  no longer parses it three or four times.

## Documentation

- The documentation is now MkDocs (Material) only. The legacy Sphinx
  tree (`docs/src`, `docs/Makefile`, `docs/make.bat`) and the
  tag-triggered `documentation-build.yml` workflow have been removed;
  the site is built and deployed by `docs.yml` from `docs/mkdocs.yml`.
- New tutorials wired into the navigation: _Constraints & Inequalities_
  and _Bayesian Fitting_.
- New API reference pages for constraints, inequality constraints,
  Bayesian analysis, calculators, parameter limits, `LayerMagnetism`,
  ORSO, summary and plotting.
- The **Open in Google Colab** button on tutorial pages works again. Its
  link assumed a flat `tutorials/<name>/` layout and had pointed at a
  missing file since the tutorials were grouped into category folders.
- The installation guide no longer tells users to set up a
  `python -m easyreflectometry` task; the library has no command-line
  interface and the command failed. It now shows how to check the
  installed version and how to download the tutorial notebooks.
- The user guide no longer lists BornAgain as a planned calculation
  engine.

# Version 1.7.0 (1 Aug 2026)

Restored the measured per-point resolution on data load (issue #368).

- Loading data through `Project` (`load_new_experiment`,
  `load_experiment_for_model_at_index`,
  `load_all_experiments_from_file`) again sets a `Pointwise` resolution
  function when the file carries per-point q-resolution (an sQz column
  in `.ort` files, or a 4th column in text files). Since PR #293 the
  loaders discarded this data and always applied a flat
  `PercentageFwhm(5.0)` — a temporary workaround that never got
  reverted. Fits of such data were smeared with 5% FWHM regardless of
  what the instrument delivered and should be re-run.
- Files without q-resolution data keep the 5% FWHM default. The pre-#293
  fallback that built a `LinearSpline` from the _reflectivity_ error
  (`sqrt(ye)`) was not restored: a reflectivity uncertainty is not a
  q-width, and that branch produced effectively zero smearing.
- Known limitation (pre-existing): the resolution function lives on the
  model, so when several experiments share one model the last-loaded
  dataset's resolution wins.

Fixed inconsistent interpretation of vector resolution functions between
the refnx and refl1d engines (issue #367).

- **Reflectivity results change for two engine / resolution
  combinations.** `LinearSpline` on refl1d previously **over-smeared by
  a factor of 2.355** (its FWHM widths were passed to refl1d's
  `probe.dQ`, which expects sigma). `Pointwise` on refnx previously
  **under-smeared by the same factor** (its sigma widths were passed to
  refnx's `x_err`, which expects FWHM). Both are now correct. Fits and
  simulations that used either combination will produce different —
  previously wrong — results and should be re-run. `PercentageFwhm` on
  either engine, `LinearSpline` on refnx, and `Pointwise` on refl1d are
  numerically unchanged.
- `ResolutionFunction.smearing()` now returns **sigma** (the Gaussian
  standard deviation) for every subclass; each engine wrapper converts
  to its backend's convention. This is a behavioural change to a public
  method. Most visibly, `PercentageFwhm.smearing(q)` used to return the
  _percentage_ itself (e.g. `5.0`) and now returns an absolute sigma
  (e.g. `0.00212` at `q=0.1`); `LinearSpline.smearing(q)` returns its
  `fwhm_values` divided by `2*sqrt(2*ln2)`. Callers relying on the old
  values need to convert. The new `SIGMA_TO_FWHM` constant is exported
  from `easyreflectometry.model.resolution_functions`.
- Constructors are **unchanged**: `PercentageFwhm(5)` still means 5%
  FWHM and `LinearSpline(q, fwhm_values)` still takes FWHM. Only the
  `smearing()` output convention moved, so existing model-building code
  needs no edits.
- `PercentageFwhm.smearing(q)` given a scalar `q` now returns a 0-d
  numpy scalar rather than a shape-`(1,)` array, matching
  `LinearSpline`. `smearing(0.1)[0]` therefore raises `IndexError` where
  it previously returned a value.

Migrated sample / model classes off the deprecated `easyscience.ObjBase`
and `easyscience.CollectionBase` pipeline.

- `BaseCore` is now built on `ModelBase`; `BaseCollection` on
  `EasyList`. `Model`, `Material`, `Layer`, `MaterialMixture`,
  `MaterialSolvated`, `LayerAreaPerMolecule`, `Multilayer`,
  `RepeatingMultilayer`, `GradientLayer`, `Bilayer`, `SurfactantLayer`,
  `BaseAssembly`, `LayerCollection`, `MaterialCollection`, `Sample`, and
  `ModelCollection` were all rewritten to use the new bases.
- Properties returning a `Parameter` (`Material.sld`-style) now expose
  the `Parameter` object directly across all sample classes, replacing
  the inconsistent legacy behaviour where `MaterialMixture.fraction`,
  `MaterialSolvated.solvent_fraction`,
  `LayerAreaPerMolecule.area_per_molecule`, and
  `LayerAreaPerMolecule.solvent_fraction` returned `float`. Read the
  value via `.value` (e.g. `material_mixture.fraction.value`). Setters
  still accept a float. `MaterialMixture.sld` / `MaterialMixture.isld`
  remain `float` — they are derived via constraints, not constructor
  arguments.
- `BaseCollection.remove(index)` (the legacy index-based helper) renamed
  to `remove_at(index)`. The standard `MutableSequence.remove(value)` is
  now inherited unmodified.
- Project files saved by previous versions cannot be read.
  `Project.as_dict` writes `file_format=2`; `Project.from_dict` raises a
  clear `ValueError` on missing or unsupported markers.
- `model.get_parameters()` / `collection.get_parameters()` still work
  (kept as compatibility shims) but new code should use
  `get_all_parameters()`.
- No more `DeprecationWarning` from `easyscience.ObjBase` /
  `CollectionBase` on construction of any sample / model object.

# Version 1.6.0 (1 May 2026)

Add Mighell-based handling of non-positive-variance points in fitting
(issue #256). Non-positive-variance data points are no longer forcibly
discarded; instead, a hybrid objective applies a Mighell substitution
for non-positive-variance points while using standard weighted least
squares for the rest. The previous masking behavior is available via
`objective='legacy_mask'`. New `objective` parameter on `MultiFitter`,
`fit()`, and `fit_single_data_set_1d()`.

# Version 1.3.3 (17 June 2025)

Added Chi^2 and fit status to fitting results. Added explicit dependency
on bumps version.
