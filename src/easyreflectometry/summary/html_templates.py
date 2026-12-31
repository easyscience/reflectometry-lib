# SPDX-FileCopyrightText: 2024 EasyScience contributors <https://github.com/easyscience>
# SPDX-License-Identifier: BSD-3-Clause

HTML_TEMPLATE = """<!DOCTYPE html>

<html>

    <style>
        th, td {
            padding-right: 18px;
        }
        th {
            text-align: left;
        }
        /* Column widths for the PDF converter, which otherwise shares a
           table's width out evenly over its columns. The app's rich-text
           view ignores widths set by class and sizes the columns to fit. */
        .label-column {
            width: 35%;
        }
        .value-column {
            width: 65%;
        }
        .name-column {
            width: 58%;
        }
        .number-column {
            width: 14%;
        }
        .posterior-name-column {
            width: 34%;
        }
        .posterior-interval-column {
            width: 26%;
        }
        .posterior-number-column {
            width: 10%;
        }
    </style>

    <body>
        <!-- Each section is a table of its own, so a long cell in one (the
             project description, say) does not widen the columns of another. -->

        <h1>Summary</h1>

        <!-- Project -->
        <h3>Project information</h3>
        <table>
            project_information_section
        </table>

        <!-- Sample -->
        <h2>Sample</h2>
        <table>
            sample_section
        </table>

        <!-- Experiments -->
        <h2>Experiments</h2>
        <table>
            experiments_section
        </table>

        <!-- Analysis -->
        <h2>Refinement</h2>
        <table>
            refinement_section
        </table>

        bayesian_section

        figures_section

    </body>
</html>"""


HTML_PROJECT_INFORMATION_TEMPLATE = """
<tr>
    <th class="label-column">Title</th>
    <th class="value-column">project_title</th>
</tr>
<tr>
    <td>Description</td>
    <td>project_description</td>
</tr>
<tr>
    <td>No. of experiments</td>
    <td>num_experiments</td>
</tr>
<tr>
    <td>Report created</td>
    <td>report_created</td>
</tr>
<tr>
    <td>Software</td>
    <td>software_versions</td>
</tr>
"""

HTML_PARAMETER_HEADER_TEMPLATE = """
<tr>
    <th class="name-column">parameter_name</th>
    <th class="number-column">parameter_value</th>
    <th class="number-column">parameter_unit</th>
    <th class="number-column">parameter_error</th>
</tr>
"""

HTML_PARAMETER_TEMPLATE = """
<tr>
    <td>parameter_name</td>
    <td>parameter_value</td>
    <td>parameter_unit</td>
    <td>parameter_error</td>
</tr>
"""

HTML_DATA_COLLECTION_TEMPLATE = """
<tr>
    <th class="label-column">Experiment datablock</th>
    <th class="value-column">experiment_name</th>
</tr>
<tr>
    <td>Measured intensity range:</td>
    <td>[range_min, range_max]</td>
</tr>
<tr>
    <td>Data file(s)</td>
    <td>data_files</td>
</tr>
<tr>
    <td>No. of data points</td>
    <td>num_data_points</td>
</tr>
<tr>
    <td>Resolution function</td>
    <td>resolution_function</td>
</tr>

"""

HTML_BAYESIAN_TEMPLATE = """
        <!-- Bayesian analysis -->
        <h2>Bayesian analysis</h2>
        <table>
            run_rows
        </table>
        <table>
            <tr>
                <th class="posterior-name-column">Parameter</th>
                <th class="posterior-number-column">Median</th>
                <th class="posterior-interval-column">interval_header</th>
                <th class="posterior-number-column">R-hat</th>
                <th class="posterior-number-column">Bulk ESS</th>
                <th class="posterior-number-column">Status</th>
            </tr>
            parameter_rows
        </table>
"""

HTML_REFINEMENT_TEMPLATE = """
<tr>
    <td class="label-column">Calculation engine</td>
    <td class="value-column">calculation_engine</td>
</tr>
<tr>
    <td>Minimization engine</td>
    <td>minimization_engine</td>
</tr>
<tr>
    <td>Goodness-of-fit: reduced <i>&chi;</i><sup>2</sup></td>
    <td>goodness_of_fit</td>
</tr>
<tr>
    <td>No. of free parameters in the fit:</td>
    <td>num_fit_free_params</td>
</tr>
<tr>
    <td>No. of parameters (all models):</td>
    <td>num_total_params</td>
</tr>
<tr>
    <td>No. of free parameters (all models):</td>
    <td>num_free_params</td>
</tr>
<tr>
    <td>No. of fixed parameters (all models):</td>
    <td>num_fixed_params</td>
</tr>
<tr>
    <td>No. of constraints (all models):</td>
    <td>num_constriants</td>
</tr>
"""

HTML_FIGURES_TEMPLATE = """
<img src="path_sld_plot" alt="SLD plot" width="640" height="480">
<br>
<img src="path_fit_experiment_plot" alt="Fit experiment plot" width="640" height="480">
<br>
<img src="path_volume_fraction_plot" alt="Volume fraction plot" width="640" height="480">
"""

# Interactive figures for HTML reports. The plotly ``<div>``s carry their own
# JavaScript so the report stays interactive (zoom, pan, hover) when opened in a
# browser. The plotly.js library is embedded inline in the first figure, which
# keeps the saved report self-contained and working offline.
HTML_INTERACTIVE_FIGURES_TEMPLATE = """
sld_plot_div
<br>
fit_experiment_plot_div
<br>
volume_fraction_plot_div
"""
