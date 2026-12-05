# SPDX-FileCopyrightText: 2026 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

"""Every loaded dataset records the file(s) it came from, for reports and exports."""

import os

import numpy as np
import pytest
from easyscience import global_object

from easyreflectometry.calculators import PolarizationChannel
from easyreflectometry.data import DataSet1D
from easyreflectometry.data import merge_datasets
from easyreflectometry.project import Project

PATH_STATIC = os.path.join(os.path.dirname(__file__), '_static')
EXAMPLE = os.path.join(PATH_STATIC, 'example.ort')
POLARIZED = os.path.join(PATH_STATIC, 'polarized_2ch.ort')


@pytest.fixture(autouse=True)
def _clean_map():
    global_object.registry.clear()
    yield
    global_object.registry.clear()


@pytest.fixture
def project() -> Project:
    project = Project()
    project.default_model()
    return project


def _write(path, q):
    r = np.exp(-30 * q)
    np.savetxt(path, np.column_stack([q, r, 0.05 * r, 0.02 * q]))
    return str(path)


def test_a_dataset_not_loaded_from_a_file_has_none():
    assert DataSet1D(name='d', x=[0.1], y=[1.0]).source_files == []


def test_single_file_loaders_record_the_file(project, tmp_path):
    project.load_new_experiment(EXAMPLE)
    assert project.experiments[0].source_files == [EXAMPLE]

    other = _write(tmp_path / 'other.txt', np.linspace(0.01, 0.2, 10))
    project.load_experiment_for_model_at_index(other, 0)  # replaces experiment 0
    assert project.experiments[0].source_files == [other]


def test_a_contrast_from_several_files_records_them_all(project, tmp_path):
    low = _write(tmp_path / 'low.txt', np.linspace(0.01, 0.1, 10))
    high = _write(tmp_path / 'high.txt', np.linspace(0.08, 0.3, 12))
    extra = _write(tmp_path / 'extra.txt', np.linspace(0.2, 0.4, 5))

    index = project.load_experiment_from_files([low, high])
    assert project.experiments[index].source_files == [low, high]

    project.append_to_experiment_at_index(index, extra)
    assert project.experiments[index].source_files == [low, high, extra]


def test_merge_lists_each_file_once():
    first = DataSet1D(name='a', x=[0.1], y=[1.0], ye=[0.1], xe=[0.0])
    second = DataSet1D(name='b', x=[0.2], y=[0.5], ye=[0.1], xe=[0.0])
    first.source_files = ['a.txt']
    second.source_files = ['a.txt', 'b.txt']

    assert merge_datasets([first, second]).source_files == ['a.txt', 'b.txt']


def test_polarized_channels_record_their_files(project):
    index = project.load_polarized_experiment_from_file(POLARIZED)

    experiment = project.experiments[index]
    assert {channel: experiment[channel].source_files for channel in experiment.available_channels} == {
        channel: [POLARIZED] for channel in experiment.available_channels
    }


def test_the_files_are_saved_with_the_project(project, tmp_path):
    project.load_new_experiment(EXAMPLE)
    project.load_polarized_experiment({'pp': _write(tmp_path / 'up.txt', np.linspace(0.01, 0.2, 10))})
    data = project.as_dict()
    old_file = {key: value for key, value in data.items() if key != 'experiments_source_files'}

    global_object.registry.clear()
    restored = Project()
    restored.from_dict(data)
    assert restored.experiments[0].source_files == [EXAMPLE]
    assert restored.experiments[1][PolarizationChannel.PP].source_files == [str(tmp_path / 'up.txt')]

    # A file saved before the files were recorded loads without them.
    global_object.registry.clear()
    older = Project()
    older.from_dict(old_file)
    assert older.experiments[0].source_files == []
    assert older.experiments[1][PolarizationChannel.PP].source_files == []
