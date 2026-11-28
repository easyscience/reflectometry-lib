# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for `layer_labels`: the readable names of the layers of a set of models."""

from __future__ import annotations

import pytest
from easyscience import global_object

from easyreflectometry.model import Model
from easyreflectometry.sample import Layer
from easyreflectometry.sample import Material
from easyreflectometry.sample import Multilayer
from easyreflectometry.sample import Sample
from easyreflectometry.sample.labels import layer_labels


@pytest.fixture(autouse=True)
def _clear_registry():
    global_object.registry.clear()


def _layer(name: str) -> Layer:
    return Layer(material=Material(sld=1.0, isld=0.0, name=f'{name} material'), thickness=10, roughness=1, name=name)


def test_layer_alone_in_its_assembly_goes_by_the_assembly_name() -> None:
    layer = _layer('Si Layer')
    assembly = Multilayer([layer], name='Superphase')
    model = Model(sample=Sample(assembly))

    assert layer_labels([model])[id(layer)] == 'Superphase'
    # Renaming the assembly renames the layer's label
    assembly.name = 'Substrate'
    assert layer_labels([model])[id(layer)] == 'Substrate'


def test_layers_of_a_multilayer_go_by_their_own_names() -> None:
    oxide, film = _layer('SiO2'), _layer('Film')
    model = Model(sample=Sample(Multilayer([oxide, film], name='Oxide and film')))

    labels = layer_labels([model])

    assert labels[id(oxide)] == 'SiO2'
    assert labels[id(film)] == 'Film'


def test_layers_named_alike_go_by_assembly_and_position() -> None:
    twin_a, twin_b = _layer('Si Layer'), _layer('Si Layer')
    model = Model(sample=Sample(Multilayer([twin_a, twin_b], name='Twins')))

    labels = layer_labels([model])

    assert labels[id(twin_a)] == 'Twins layer 1'
    assert labels[id(twin_b)] == 'Twins layer 2'


def test_single_layer_assemblies_named_alike_keep_the_name() -> None:
    """Two one-layer assemblies given one name have no position to tell them apart by:
    the caller numbers what it names after them."""
    first, second = _layer('A'), _layer('B')
    model = Model(sample=Sample(Multilayer([first], name='Spare'), Multilayer([second], name='Spare')))

    labels = layer_labels([model])

    assert labels[id(first)] == labels[id(second)] == 'Spare'


def test_a_shared_layer_is_labelled_under_the_first_model() -> None:
    shared, own = _layer('Film'), _layer('Film')
    reference = Model(sample=Sample(Multilayer([shared], name='Film')), name='D2O')
    # The second model holds the shared layer and one of its own of the same name
    contrast = Model(sample=Sample(Multilayer([shared], name='Film'), Multilayer([own, _layer('Cap')], name='Top')), name='H2O')

    labels = layer_labels([reference, contrast])

    assert labels[id(shared)] == 'Film'
    # The shared layer is not counted again under the second model, so its own 'Film'
    # does not clash with it (it would be 'Top layer 1')
    assert labels[id(own)] == 'Film'
    assert len(labels) == 3
