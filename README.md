<p>
  <picture>
    <!-- light mode logo -->
    <source media='(prefers-color-scheme: light)' srcset='https://raw.githubusercontent.com/easyscience/assets-branding/refs/heads/master/easyreflectometry/logos/light.svg'>
    <!-- dark mode logo -->
    <source media='(prefers-color-scheme: dark)' srcset='https://raw.githubusercontent.com/easyscience/assets-branding/refs/heads/master/easyreflectometry/logos/dark.svg'>
    <!-- default logo == light mode logo -->
    <img src='https://raw.githubusercontent.com/easyscience/assets-branding/refs/heads/master/easyreflectometry/logos/light.svg' alt='EasyReflectometry'>
  </picture>
</p>

[![PyPI version](https://img.shields.io/pypi/v/easyreflectometry)](https://pypi.org/project/easyreflectometry/)
[![Python versions](https://img.shields.io/pypi/pyversions/easyreflectometry)](https://pypi.org/project/easyreflectometry/)
[![License](https://img.shields.io/pypi/l/easyreflectometry)](https://github.com/easyscience/reflectometry-lib/blob/master/LICENSE)
[![Tests](https://github.com/easyscience/reflectometry-lib/actions/workflows/test.yml/badge.svg?branch=develop)](https://github.com/easyscience/reflectometry-lib/actions/workflows/test.yml)
[![Docs](https://github.com/easyscience/reflectometry-lib/actions/workflows/docs.yml/badge.svg?branch=develop)](https://easyscience.github.io/reflectometry-lib/latest)
[![Coverage](https://codecov.io/gh/easyscience/reflectometry-lib/branch/develop/graph/badge.svg)](https://codecov.io/gh/easyscience/reflectometry-lib)

**EasyReflectometry** is a Python library for simulating reflectometry
profiles from layered sample models and refining their parameters
against experimental data.

<!-- HOME REPOSITORY SECTION -->

It is built on the [EasyScience framework](https://easyscience.org) and
maintained by the [European Spallation Source (ESS)](https://ess.eu).

## Features

- **Layered sample models** built from materials, layers and assemblies
  such as repeating multilayers, surfactant layers and gradients
- **Choice of calculation engine**:
  [refnx](https://refnx.readthedocs.io/) or
  [Refl1D](https://refl1d.readthedocs.io/)
- **Simultaneous fitting** of
  [multiple contrasts](https://easyscience.github.io/reflectometry-lib/latest/tutorials/advancedfitting/contrasts/)
  with shared parameters
- **[Constraints](https://easyscience.github.io/reflectometry-lib/latest/tutorials/advancedfitting/constraints/)**
  between parameters, including inequalities
- **[Magnetic samples and polarized data](https://easyscience.github.io/reflectometry-lib/latest/user-guide/magnetism/)**
  (with Refl1D)
- **[Bayesian analysis](https://easyscience.github.io/reflectometry-lib/latest/tutorials/advancedfitting/bayesian_bumps/)**
  by MCMC sampling
- **[ORSO](https://www.reflectometry.org/) support** for importing and
  exporting data and models

## Installation

**EasyReflectometry** requires Python 3.11–3.13 and is available on
PyPI:

```bash
pip install easyreflectometry
```

See the
[Installation & Setup](https://easyscience.github.io/reflectometry-lib/latest/installation-and-setup)
guide for the recommended Pixi-based setup and for running the
tutorials.

## Quick Start

Fit the thickness, roughness and scattering length density (SLD) of a
film on oxidised silicon, measured against D₂O:

```python
import pooch

from easyreflectometry.calculators import CalculatorFactory
from easyreflectometry.data import load
from easyreflectometry.fitting import MultiFitter
from easyreflectometry.model import Model, PercentageFwhm
from easyreflectometry.plot import plot
from easyreflectometry.sample import Layer, Material, Multilayer, Sample

# Load a measured reflectivity curve (ORSO .ort file)
data = load(
    pooch.retrieve(
        'https://raw.githubusercontent.com/easyscience/reflectometry/master/data/example.ort',
        known_hash='82d0c95c069092279a799a8131ad3710335f601d9f1080754b387f42e407dfab',
    )
)

# Describe the sample: SLD in 1e-6 Å⁻², thickness and roughness in Å
si = Layer(Material(sld=2.07, isld=0, name='Si'), thickness=0, roughness=0)
sio2 = Layer(Material(sld=3.47, isld=0, name='SiO2'), thickness=30, roughness=3)
film = Layer(Material(sld=2.0, isld=0, name='Film'), thickness=250, roughness=3)
d2o = Layer(Material(sld=6.36, isld=0, name='D2O'), thickness=0, roughness=3)
sample = Sample(Multilayer([si, sio2]), Multilayer(film), Multilayer(d2o))

# Add the instrumental effects and choose a calculation engine
model = Model(
    sample=sample,
    scale=1,
    background=1e-6,
    resolution_function=PercentageFwhm(0.02),
)
model.interface = CalculatorFactory()  # refnx by default

# Free the parameters to refine, within bounds
for parameter, low, high in [
    (film.thickness, 200, 300),
    (film.material.sld, 0.1, 3),
    (film.roughness, 1, 15),
    (sio2.thickness, 15, 50),
    (sio2.roughness, 1, 15),
    (d2o.roughness, 1, 15),
    (model.scale, 0.5, 1.5),
    (model.background, 1e-8, 1e-5),
]:
    parameter.min, parameter.max = low, high
    parameter.fixed = False

# Fit and plot the result
result = MultiFitter(model).fit(data)
print(film.thickness, result['reduced_chi'])
plot(result)
```

In a script, call `matplotlib.pyplot.show()` afterwards to display the
figure. The
[Simple Fitting tutorial](https://easyscience.github.io/reflectometry-lib/latest/tutorials/fitting/simple_fitting/)
explains each step, and the
[Tutorials](https://easyscience.github.io/reflectometry-lib/latest/tutorials)
cover simulation, multiple contrasts, polarized data and Bayesian
analysis.

## Getting Help

- Ask a question in
  [Discussions](https://github.com/easyscience/reflectometry-lib/discussions).
- Report a bug or request a feature in the
  [Issue Tracker](https://github.com/easyscience/reflectometry-lib/issues).
- Write to
  [support@easyreflectometry.org](mailto:support@easyreflectometry.org).

## Contributing

Contributions of any kind are welcome. Pull requests go to the `develop`
branch; the
[Contributing Guide](https://github.com/easyscience/reflectometry-lib/blob/master/CONTRIBUTING.md)
describes the development setup, code checks and review process.

## Citation

If you use **EasyReflectometry** in your work, please cite the
[version you used](https://github.com/easyscience/reflectometry-lib/releases),
which you can print with:

```bash
python -c "import easyreflectometry; print(easyreflectometry.__version__)"
```

Please also cite the calculation engine behind your results,
[refnx](https://refnx.readthedocs.io/) or
[Refl1D](https://refl1d.readthedocs.io/).

## License

**EasyReflectometry** is released under the
[BSD 3-Clause License](https://github.com/easyscience/reflectometry-lib/blob/master/LICENSE).

## Useful Links

### For Users

- 📖
  [Documentation](https://easyscience.github.io/reflectometry-lib/latest)
- 🚀
  [Getting Started](https://easyscience.github.io/reflectometry-lib/latest/installation-and-setup)
- 🧪
  [Tutorials](https://easyscience.github.io/reflectometry-lib/latest/tutorials)
- 💬
  [Get in Touch](https://easyscience.github.io/reflectometry-lib/latest/introduction/#get-in-touch)
- 🧾 [Citation](#citation)
- 📝
  [Release Notes](https://github.com/easyscience/reflectometry-lib/releases)

### For Contributors

- 🧑‍💻 [Source Code](https://github.com/easyscience/reflectometry-lib)
- 🐞
  [Issue Tracker](https://github.com/easyscience/reflectometry-lib/issues)
- 💡
  [Discussions](https://github.com/easyscience/reflectometry-lib/discussions)
- 🤝
  [Contributing Guide](https://github.com/easyscience/reflectometry-lib/blob/master/CONTRIBUTING.md)
- 🛡
  [Code of Conduct](https://github.com/easyscience/.github/blob/master/CODE_OF_CONDUCT.md)
