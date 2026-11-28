# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause
"""Readable names for the layers of a set of models, e.g. to label their parameters."""

from __future__ import annotations

from collections import Counter
from typing import Iterable


def layer_labels(models: Iterable) -> dict[int, str]:
    """``{id(layer): label}`` for every layer of `models`, in model order.

    - A layer alone in its assembly goes by the assembly's name, so renaming the
      assembly renames it.
    - A layer of a multilayer (or a surfactant's head and tail) goes by its own
      name: the assembly's is the same for all of them.
    - Layers of one model that would still be named alike go by their assembly
      and position, e.g. ``Twins layer 2``.
    - A layer shared by several models is labelled under the first.

    Only ``model.sample``, ``assembly.layers`` and the ``name`` of assemblies and
    layers are read.
    """
    labels: dict[int, str] = {}
    for model in models:
        entries = []
        for assembly in getattr(model, 'sample', None) or []:
            layers = list(getattr(assembly, 'layers', None) or [])
            for position, layer in enumerate(layers, start=1):
                if id(layer) not in labels:
                    label = assembly.name if len(layers) == 1 else layer.name
                    entries.append((layer, assembly, len(layers), position, label))
        taken = Counter(label for *_, label in entries)
        for layer, assembly, layer_count, position, label in entries:
            if taken[label] > 1 and layer_count > 1:
                label = f'{assembly.name} layer {position}'
            labels[id(layer)] = label
    return labels
