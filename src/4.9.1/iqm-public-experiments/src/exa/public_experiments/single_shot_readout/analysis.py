#  ********************************************************************************
#    _____  ____ _
#   / _ \ \/ / _` |  Framework for control
#  |  __/>  < (_| |  and measurement of
#   \___/_/\_\__,_|  superconducting qubits
#
#  Copyright 2019 IQM Quantum Computers Oyj
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#  ********************************************************************************

"""Analysis of Single Shot Readout."""

from collections.abc import Iterable
import copy
import itertools
import logging
from typing import Literal

from exa.common.data import DataType, Parameter, SettingNode
from exa.core.analyze_result import AnalyzeResult, PlotDefinition, generic_plot_definition, wrap_mpl_plot
from exa.core.experiment.utils.setting_utils import (
    get_default_implementation_name,
    get_gate_node_for_locus,
)
from exa.core.experiment_definitions import ReadoutProgrammingMode
from exa.core.observation import RangeValidationRule
from exa.core.post_processing import CONTRAST
from exa.core.readout_helpers import get_measure_gate_name
from iqm.cpc.core.dataset import annotate
import iqm.cpc.core.observation.observation_parameters as oparams
from iqm.cpc.core.run_result import RunResult
from iqm.station_control.client.qon import QONCharacterization, QONGateMetric
import matplotlib as mpl
import numpy as np
from uncertainties.core import Variable
import xarray as xr

from . import helper as ssro_helper

logger = logging.getLogger(__name__)

FIDELITY = Parameter("fidelity", "Single shot readout fidelity")
"""Single shot readout fidelity."""
FIDELITY_STD = Parameter("fidelity_std", "Single shot readout fidelity standard deviation")
"""Standard deviation of single shot readout fidelity from bootstrapping."""
FIDELITY_BINOMIAL_STD = Parameter("fidelity_binomial_std", "Single shot readout fidelity binomial standard deviation")
"""Standard deviation of single shot readout fidelity from binomial distribution."""
MIXING_ERROR = Parameter("mixing_error", "Single shot readout mixing error")
"""Single shot readout mixing error."""
MIXING_ERROR_STD = Parameter("mixing_error_std", "Single shot readout mixing error standard deviation")
"""Standard deviation of single shot readout mixing error."""
QUBIT_DECAY_ERROR = Parameter("qubit_decay_error", "Single shot readout qubit decay error")
"""Single shot readout qubit decay error."""
QUBIT_DECAY_ERROR_STD = Parameter("qubit_decay_error_std", "Single shot readout qubit decay error standard deviation")
"""Standard deviation of single shot readout qubit decay error."""
OVERLAP_ERROR = Parameter("overlap_error", "Single shot readout overlap error")
"""Single shot readout overlap error."""
OVERLAP_ERROR_STD = Parameter("overlap_error_std", "Single shot readout overlap error standard deviation")
"""Standard deviation of single shot readout overlap error."""
GAUSSIAN_SNR = Parameter("gaussian_snr", "Single shot readout gaussian snr")
"""Single shot readout Gaussian snr."""
GAUSSIAN_SNR_STD = Parameter("gaussian_snr_std", "Single shot readout gaussian snr standard deviation")
"""Standard deviation of single shot readout Gaussian snr."""
FIDELITY_HISTOGRAM_FIT = Parameter("fidelity_histogram_fit", "Single shot readout fidelity extracted from fit")
"""Single shot readout fidelity extracted from histograms fit."""
FIDELITY_HISTOGRAM_FIT_STD = Parameter(
    "fidelity_histogram_fit_std", "Single shot readout fidelity extracted from fit standard deviation"
)
"""Standard deviation of single shot readout fidelity extracted from histograms fit."""
POSTSELECTED_READOUT_RESULT = Parameter(
    "postselected_readout_result",
    "Single shot readout result corrected using heralding readout",
)
"""Single shot readout result corrected using heralding readout."""
G_ERROR = Parameter("g_error", "G state error")
"Probability of measuring 1 if the ground state was prepared."
G_ERROR_STD = Parameter("g_error_std", "G state error standard deviation")
"Standard deviation of probability of measuring 1 if the ground state was prepared."
E_ERROR = Parameter("e_error", "E state error")
"Probability of measuring 0 if the excited state was prepared."
E_ERROR_STD = Parameter("e_error_std", "E state error standard deviation")
"Standard deviation of probability of measuring 0 if the excited state was prepared."
PHASE = Parameter("phase", "Inverted PCA rotation angle for zero readout pulse phase", "rad")
"""The readout pulse phase necessary for thresholded readout."""
INTEGRATION_THRESHOLD = Parameter("integration_threshold", "Integration threshold for threshold mode")
"""Integration threshold for threshold mode."""
QUBIT_TEMPERATURE = Parameter("qubit_temperature", "Qubit temperature", "K")
"""Qubit temperature extracted from the differences of the total and
post-selected ground state readout errors - only in heralded."""
QUBIT_TEMPERATURE_STD = Parameter("qubit_temperature_std", "Qubit temperature standard deviation", "K")
"""Standard deviation of qubit temperature extracted from the differences of the total and
post-selected ground state readout errors - only in heralded."""
QUBIT_TEMPERATURE_UPPER_LIMIT = Parameter("qubit_temperature_upper_limit", "Qubit temperature upper limit", "K")
"""Qubit temperature extracted from the ground state readout error in non heralded RO
- only in non heralded."""
QUBIT_TEMPERATURE_UPPER_LIMIT_STD = Parameter(
    "qubit_temperature_upper_limit_std", "Qubit temperature upper limit standard deviation", "K"
)
"""Standard deviation of qubit temperature extracted from the ground state readout error in non heralded RO
- only in non heralded."""
INIT_ERROR = Parameter("init_error", "Single shot readout initialization error")
"""Difference between the preselected and postselected mixing errors - only in heralded."""
INIT_ERROR_STD = Parameter("init_error_std", "Single shot readout initialization error standard deviation")
"""Standard deviation of the single shot readout initialization error."""
REPETITIONS = Parameter("repetitions", "Number of single shot readout events", "", DataType.INT)
"""Number of single shot readout events"""


def analyze_one_qubit(  # noqa: PLR0915, PLR0913, PLR0912
    group: tuple[str, ...],
    run_result: RunResult,
    settings: SettingNode,
    use_herald: bool = True,
    training: bool = True,
    classifier: Literal["LDA", "PCA"] = "LDA",
    thresholding_cdf: bool = True,
    scale_binwidth_factor: float = 1,
) -> AnalyzeResult:
    """Calculates the contrast, fidelity and error budget for one qubit in the single shot readout experiment.

    This function calculates the contrasts, fidelities, error budget, and
    estimated qubit temperature for n-dimensional sweep. The result is
    appended to the dataset of `result`.

    Args:
        group: Contains the qubit for which single shot fidelity is tested.
        run_result: RunResult instance whose dataset is read and extended with the computed arrays.
        settings: Settings tree used in the run.
        use_herald: If heralded readout was performed, the analysis is performed for post-selected data.
            If one wants to analyze the original data, this flag can be set to `False`.
        training: run a training analysis (True) which saves threshold,phase and fidelity as observations or testing
            (False) which uses previously saved phase, threshold and calculates fidelity based on those
        classifier: classifier to use, either "LDA" (linear discriminant analysis) or
            "PCA" (principal component analysis)
        thresholding_cdf: if True, picking optimal threshold is based on difference of cumulative distribution
            functions of g and e states; if False, divides the distance between g and e blob centers into 1000,
            calculates errors at every point and picks the threshold which gives the lowest readout error
        scale_binwidth_factor: Float that scales binwidth after automatic sizing
            if needed for better fit. By default, equals unity.

    Returns:
        AnalyzeResult containing the observations and plots computed for this qubit.

    """
    qubit: str = group[0]
    analyze_result = AnalyzeResult(run_result=run_result)
    dataset = run_result.dataset
    options = run_result.run_definition.options
    measure_gate_name = get_measure_gate_name(options)
    use_herald = use_herald and options.get("readout_programming_mode") == ReadoutProgrammingMode.HERALDING.value
    target_name = f"{qubit}_readout_single_shot"
    gate_node = get_gate_node_for_locus(qubit, settings, measure_gate_name)
    if use_herald:
        stored_threshold = None if training else gate_node.integration_threshold.value
        stored_phase = None if training else gate_node.phase.value
        analyze_result.run_result.dataset = _calculate_postselected_readout_result(
            dataset,
            settings,
            target_name,
            qubit,
            classifier,
            thresholding_cdf,
            stored_threshold=stored_threshold,
            stored_phase=stored_phase,
            gate_phase=gate_node.phase.value,
        )
        target_name_preselected = copy.copy(target_name)
        target_name = f"{qubit}_{POSTSELECTED_READOUT_RESULT.name}"
        qb_temp_1d = []
        qb_temp_1d_std = []
        init_error_1d = []
        init_error_1d_std = []
        error_dicts_postselected_1d: list[dict[str, float | Variable]] = []
        center_and_rotate_params: tuple[complex, int] | None = (0j, 0)
    else:
        center_and_rotate_params = None

    qb_temp_upper_limit_1d = []
    qb_temp_upper_limit_1d_std = []

    contrasts_1d = []
    fidelities_1d = []
    fidelities_1d_binomial_std = []
    errors_1d: list[dict[str, float | Variable]] = []
    g_error_1d: list[float] = []
    e_error_1d: list[float] = []
    qubit_freq = float(settings.controllers[qubit].drive.frequency.value)
    phase_1d = []
    ithreshold_1d = []

    fidelities_1d_std = []
    g_error_1d_std = []
    e_error_1d_std = []
    target: xr.DataArray = dataset[target_name]
    for target_data in _data_selector(target):
        if use_herald:
            target_data_preselected = dataset[target_name_preselected].reindex_like(target_data)
            preselected_params = None
            if not training:
                preselected_params = (
                    np.nanmean(target_data_preselected.values),
                    gate_node.phase.value - stored_phase,
                )
            data_g_pre, data_e_pre, (center_pre, rot_pre) = ssro_helper.format_g_and_e_data(
                target_data_preselected,
                classifier,
                center_and_rotate_params=preselected_params,
            )
            rotated_center_pre = np.real(center_pre * np.exp(-1j * rot_pre))
            if training:
                if thresholding_cdf:
                    preselected_threshold = ssro_helper.find_threshold_cdf(np.array([data_g_pre, data_e_pre]))
                else:
                    preselected_threshold = ssro_helper.find_threshold(data_g_pre, data_e_pre)
                # New absolute hardware phase to program, derived from raw preselected data.
                preselected_phase = rot_pre - gate_node.phase.value
                preselected_phase = -((preselected_phase + np.pi) % (2 * np.pi) - np.pi)
            else:
                preselected_threshold = gate_node.integration_threshold.value - rotated_center_pre
                preselected_phase = gate_node.phase.value

        if training:
            data_g, data_e, (center, rot) = ssro_helper.format_g_and_e_data(
                target_data, classifier, center_and_rotate_params=center_and_rotate_params
            )
            if use_herald:
                threshold = preselected_threshold
                angle = preselected_phase
            else:
                # New absolute hardware phase to program, not a delta from the current setting.
                angle = rot - gate_node.phase.value
                angle = -((angle + np.pi) % (2 * np.pi) - np.pi)
        else:
            # Postselected data is already in the preselected rotated frame, so it must not be re-centered.
            testing_center_and_rotate_params = (0j, 0) if use_herald else (np.nanmean(target_data.values), 0)
            data_g, data_e, (center, rot) = ssro_helper.format_g_and_e_data(
                target_data, classifier, center_and_rotate_params=testing_center_and_rotate_params
            )
            angle = None

        center_rotated = np.real(center * np.exp(-1j * rot))
        # Postselected data was re-centered to zero, so its true hardware offset must be restored.
        response_center = rotated_center_pre if use_herald else center_rotated
        g_center = data_g.real.mean() + response_center
        e_center = data_e.real.mean() + response_center
        g_stderr = data_g.real.std() / len(data_g) ** 0.5
        e_stderr = data_e.real.std() / len(data_e) ** 0.5
        if training and not use_herald:
            if thresholding_cdf:
                threshold = ssro_helper.find_threshold_cdf(np.array([data_g, data_e]))
            else:
                threshold = ssro_helper.find_threshold(data_g, data_e)
        elif not training:
            threshold = preselected_threshold if use_herald else gate_node.integration_threshold.value - center_rotated
        phase_1d.append(angle if angle is not None else np.nan)
        threshold_to_save = threshold + center_rotated
        if use_herald:
            threshold_to_save = preselected_threshold + rotated_center_pre
        ithreshold_1d.append(threshold_to_save)
        summary_data, summary_str = ssro_helper.calculate_error(
            data_g,
            data_e,
            threshold=threshold,
        )
        contrasts_1d.append(np.abs(g_center - e_center))
        fidelities_1d.append(summary_data["fidelity"])
        g_error_1d.append(summary_data["g_error"])
        e_error_1d.append(summary_data["e_error"])
        fidelities_1d_binomial_std.append(summary_data["fidelity_binomial_std"])

        fidelities_1d_std.append(summary_data["fidelity_std"])
        g_error_1d_std.append(summary_data["g_error_std"])
        e_error_1d_std.append(summary_data["e_error_std"])
        if use_herald:
            # Reuse the preselected data's bins and std so both histograms share a common x-axis.
            reference_binning = ssro_helper.compute_histogram_binning(
                data_g_pre, data_e_pre, scale_binwidth_factor=scale_binwidth_factor
            )
            hist_dict_pre, fit_dict_pre, error_dict_pre, _ = ssro_helper.process_and_fit_histogram(
                data_g_pre,
                data_e_pre,
                rotated_center_pre,
                scale_binwidth_factor=scale_binwidth_factor,
                reference_binning=reference_binning,
            )
            hist_dict, fit_dict, errors, _ = ssro_helper.process_and_fit_histogram(
                data_g,
                data_e,
                rotated_center=0,
                scale_binwidth_factor=scale_binwidth_factor,
                reference_binning=reference_binning,
            )
            postselected_mixing_error = errors[MIXING_ERROR.name]
            mixing_error = error_dict_pre[MIXING_ERROR.name]
            qubit_temperature = ssro_helper.model_for_qubit_population(
                qubit_freq, mixing_error - postselected_mixing_error
            )
            qb_temp_1d.append(getattr(qubit_temperature, "n", qubit_temperature))
            qb_temp_1d_std.append(getattr(qubit_temperature, "s", 0))

            init_error_diff = mixing_error - postselected_mixing_error
            init_error_1d.append(getattr(init_error_diff, "n", init_error_diff))
            init_error_1d_std.append(getattr(init_error_diff, "s", 0))

            error_dicts_postselected_1d.append(errors)
            errors_1d.append(error_dict_pre)
        else:
            hist_dict, fit_dict, errors, _ = ssro_helper.process_and_fit_histogram(
                data_g, data_e, center_rotated, scale_binwidth_factor=scale_binwidth_factor
            )
            hist_dict_pre = None
            fit_dict_pre = None
            mixing_error = errors[MIXING_ERROR.name]
            errors_1d.append(errors)

        qubit_temperature_upper = ssro_helper.model_for_qubit_population(qubit_freq, mixing_error)
        qb_temp_upper_limit_1d.append(getattr(qubit_temperature_upper, "n", qubit_temperature_upper))
        qb_temp_upper_limit_1d_std.append(getattr(qubit_temperature_upper, "s", 0))

    new_arrays = []
    if use_herald:
        new_arrays.append(_reshape_for_dataset(target, QUBIT_TEMPERATURE, np.array(qb_temp_1d), qubit))
        new_arrays.append(_reshape_for_dataset(target, QUBIT_TEMPERATURE_STD, np.array(qb_temp_1d_std), qubit))
        # A negative init_error is unphysical (failed or noisy fit); store it as NaN instead.
        init_error_arr = np.array(init_error_1d)
        init_error_arr[init_error_arr < 0] = np.nan
        new_arrays.append(_reshape_for_dataset(target, INIT_ERROR, init_error_arr, qubit))
        new_arrays.append(_reshape_for_dataset(target, INIT_ERROR_STD, np.array(init_error_1d_std), qubit))

    new_arrays.append(
        _reshape_for_dataset(target, QUBIT_TEMPERATURE_UPPER_LIMIT, np.array(qb_temp_upper_limit_1d), qubit)
    )
    new_arrays.append(
        _reshape_for_dataset(target, QUBIT_TEMPERATURE_UPPER_LIMIT_STD, np.array(qb_temp_upper_limit_1d_std), qubit)
    )

    new_arrays.append(_reshape_for_dataset(target, CONTRAST, np.array(contrasts_1d), qubit))
    new_arrays.append(_reshape_for_dataset(target, G_ERROR, np.array(g_error_1d), qubit))
    new_arrays.append(_reshape_for_dataset(target, E_ERROR, np.array(e_error_1d), qubit))

    fidelities = _reshape_for_dataset(target, FIDELITY, np.array(fidelities_1d), qubit)
    new_arrays.append(fidelities)

    new_arrays.append(_reshape_for_dataset(target, G_ERROR_STD, np.array(g_error_1d_std), qubit))
    new_arrays.append(_reshape_for_dataset(target, E_ERROR_STD, np.array(e_error_1d_std), qubit))
    new_arrays.append(_reshape_for_dataset(target, FIDELITY_STD, np.array(fidelities_1d_std), qubit))

    new_arrays.append(_reshape_for_dataset(target, FIDELITY_BINOMIAL_STD, np.array(fidelities_1d_binomial_std), qubit))

    param_list = [MIXING_ERROR, QUBIT_DECAY_ERROR, OVERLAP_ERROR, GAUSSIAN_SNR, FIDELITY_HISTOGRAM_FIT]
    param_std_list = [
        MIXING_ERROR_STD,
        QUBIT_DECAY_ERROR_STD,
        OVERLAP_ERROR_STD,
        GAUSSIAN_SNR_STD,
        FIDELITY_HISTOGRAM_FIT_STD,
    ]
    for param, param_std in zip(param_list, param_std_list):
        if use_herald:
            values = [getattr(errors[param.name], "n", errors[param.name]) for errors in error_dicts_postselected_1d]
            stds = [getattr(errors[param.name], "s", 0) for errors in error_dicts_postselected_1d]
        else:
            values = [getattr(errors[param.name], "n", errors[param.name]) for errors in errors_1d]
            stds = [getattr(errors[param.name], "s", 0) for errors in errors_1d]
        new_arrays.append(_reshape_for_dataset(target, param, np.array(values), qubit))
        new_arrays.append(_reshape_for_dataset(target, param_std, np.array(stds), qubit))

    if len(fidelities.dims) == 0:
        analyze_result.plots.update(
            _define_plots(
                qubit,
                target_name,
                data_g,
                data_e,
                threshold,
                use_herald,
                center,
                rot,
                training,
                classifier,
                hist_dict,
                fit_dict or {},
                summary_str,
                hist_dict_pre,
                fit_dict_pre,
            )
        )

        _make_observations(
            analyze_result,
            qubit,
            use_herald=use_herald,
            ssro_mu_g=Variable(
                getattr(errors_1d[0]["mu_g"], "n", errors_1d[0]["mu_g"]), getattr(errors_1d[0]["mu_g"], "s", 0)
            ),
            ssro_mu_e=Variable(
                getattr(errors_1d[0]["mu_e"], "n", errors_1d[0]["mu_e"]), getattr(errors_1d[0]["mu_e"], "s", 0)
            ),
            fidelity=fidelities.mean().item(),
            g_error=g_error_1d[0],
            e_error=e_error_1d[0],
            phase=angle,
            integration_threshold=threshold_to_save,
            center_values=(g_center, e_center, g_stderr, e_stderr),
            training=training,
            qubit_temperature=qb_temp_1d[0] if use_herald else None,
            qubit_temperature_std=qb_temp_1d_std[0] if use_herald else None,
            qubit_temperature_upper_limit=qb_temp_upper_limit_1d[0],
            qubit_temperature_upper_limit_std=qb_temp_upper_limit_1d_std[0],
            fidelity_std=np.sqrt(np.mean(np.array(fidelities_1d_std) ** 2)),
            g_error_std=np.sqrt(np.mean(np.array(g_error_1d_std) ** 2)),
            e_error_std=np.sqrt(np.mean(np.array(e_error_1d_std) ** 2)),
            init_error=init_error_1d[0] if use_herald else None,
            init_error_std=init_error_1d_std[0] if use_herald else None,
        )
    else:
        analyze_result.plots[qubit] = generic_plot_definition(str(fidelities.name))
        new_arrays.append(_reshape_for_dataset(target, INTEGRATION_THRESHOLD, np.array(ithreshold_1d), qubit))
        new_arrays.append(_reshape_for_dataset(target, PHASE, np.array(phase_1d), qubit))

    analyze_result.add_arrays(*new_arrays)
    return analyze_result


def plot_iq_raw(  # noqa: D417
    run_result: RunResult,
    qubit: str,
    training: bool,
    readout_result_key: str,
    center: float,
    rot: float,
    classifier: str,
) -> mpl.figure.Figure:
    """Plots raw readout data on IQ plane.

    Args:
        run_result: The run result containing the full dataset and run data.
        qubit: Qubit to display in the title.
        training: flag, training or testing analysis.
        readout_result_key: Key to the array to plot.
        center, rot: center and rotational parameters
        classifier: classifier used in analysis
    Returns:
        Matplotlib figure object.

    """
    title = f"Training: {training}. {qubit}, run {run_result.run_definition.run_id}"
    fig = ssro_helper.create_iq_clouds_plot(
        dataset=run_result.dataset[readout_result_key],
        title=title,
        cent_rot_params=(center, rot),
        classifier=classifier,
    )
    return fig


def plot_iq_clouds(
    run_result: RunResult,
    qubit: str,
    training: bool,
    data_g: np.ndarray,
    data_e: np.ndarray,
    threshold: float,
    summary_str: str,
    use_herald: bool,
) -> mpl.figure.Figure:
    """Plot single shots in IQ space.

    This function performs the PCA and based on its result rotates the data
    on IQ plane. Then it finds the threshold that defines the boundary
    between the ground and excited states of a qubit. Performs readout
    error analysis based on the location of a single shot readout result
    point on a phase (IQ) plane relatively to the threshold. Plots single
    shot readout results on IQ plane, with error analysis results alongside.

    Args:
        run_result: The run result containing the full dataset and run data.
        qubit: A qubit for which single shot fidelity is tested.
        training: flag; training (True) or testing (False)
        data_g: g state data
        data_e: e state data
        threshold: threshold extracted from data
        summary_str: string containing main results
        use_herald: If heralded readout was performed, by default plot the
            post-selected data. If one wants to plot original data, this
            flag can be set to `False`.

    Returns:
        Matplotlib figure object.

    """
    settings = run_result.run_definition.sweep_definition.settings
    options = run_result.run_definition.options
    data_id = f"run {run_result.run_definition.run_id}"
    if "used_measure_operations" in options:
        measure_gate = options["used_measure_operations"]["terminal"]
        impl = settings.gate_definitions[measure_gate].default_implementation.value
    else:
        measure_gate = "unknown"
        impl = "unknown"

    title_appendix = f" Training: {training}. {qubit}, {measure_gate}.{impl}\n{data_id}"

    title = "Original data." + title_appendix if not use_herald else "Postselected data." + title_appendix

    fig = ssro_helper.create_iq_clouds_plot(
        data_g=data_g,
        data_e=data_e,
        threshold=threshold,
        summary_str=summary_str,
        title=title,
    )
    return fig


def plot_histograms(
    run_result: RunResult,
    qubit: str,
    training: bool,
    hist_dict: dict,
    fit_dict: dict,
    hist_dict_pre: dict | None,
    fit_dict_pre: dict | None,
    use_herald: bool = True,
) -> mpl.figure.Figure:
    """Plot histograms for a qubit, optionally overlaying preselected and postselected data.

    Args:
        run_result: The run result containing the full dataset and run data.
        qubit: A qubit for which single shot fidelity is tested.
        training: flag, training or testing analysis.
        hist_dict: Scaled histogram dictionary for the analyzed data.
        fit_dict: Double Gaussian fit dictionary for the analyzed data.
        hist_dict_pre: Scaled histogram dictionary for the preselected data,
            or None if heralding was not used.
        fit_dict_pre: Double Gaussian fit dictionary for the preselected data,
            or None if heralding was not used.
        use_herald: If heralded readout was performed, by default plot the
            post-selected data overlaid with the preselected data. If one
            wants to plot original data, this flag can be set to `False`.

    Returns:
        List of matplotlib figure objects.

    """
    data_id = f"{qubit}, run {run_result.run_definition.run_id}"

    if use_herald and hist_dict_pre is not None:
        fig = ssro_helper.plot_two_histograms(
            hist_dict=(hist_dict_pre, hist_dict),
            fit_dict=(fit_dict_pre, fit_dict),
            plot_title="Postselected data. " + data_id + f" Training: {training}",
            scale="log",
        )
    else:
        fig = ssro_helper.plot_histograms(
            hist_dict=hist_dict,
            fit_dict=fit_dict,
            all_separate=False,
            plot_title=data_id + f" Training: {training}",
            scale="log",
        )

    return fig


def _define_plots(  # noqa: PLR0913
    qubit: str,
    readout_result_key: str,
    data_g,  # noqa: ANN001
    data_e,  # noqa: ANN001
    threshold: float,
    use_herald: bool,
    center,  # noqa: ANN001
    rot,  # noqa: ANN001
    training: bool,
    classifier: str,
    hist_dict: dict,
    fit_dict: dict,
    summary_str: str,
    hist_dict_pre: dict | None = None,
    fit_dict_pre: dict | None = None,
) -> dict[str, PlotDefinition]:
    """Build the IQ cloud, histogram, and raw IQ plot definitions for a qubit.

    Args:
        qubit: Qubit for which the plots are built.
        readout_result_key: Key of the raw IQ dataset used for the IQ raw plot.
        data_g: Ground state IQ data used for the IQ cloud plot.
        data_e: Excited state IQ data used for the IQ cloud plot.
        threshold: Threshold separating ground and excited states.
        use_herald: If heralded readout was performed.
        center: Center parameter used to rotate the data in the IQ plane.
        rot: Rotation parameter used to rotate the data in the IQ plane.
        training: flag, training or testing analysis.
        classifier: classifier used in analysis, either "LDA" or "PCA".
        hist_dict: Scaled histogram dictionary for the analyzed data.
        fit_dict: Double Gaussian fit dictionary for the analyzed data.
        summary_str: String summarizing the fidelity analysis results.
        hist_dict_pre: Scaled histogram dictionary for the preselected data.
        fit_dict_pre: Double Gaussian fit dictionary for the preselected data.

    Returns:
        Dictionary mapping plot names to their `PlotDefinition`.

    """
    default_kwargs = {"qubit": qubit, "training": training}
    plots = {
        qubit: PlotDefinition(
            function=wrap_mpl_plot(plot_iq_clouds),
            default_kwargs=default_kwargs
            | {
                "data_g": data_g,
                "data_e": data_e,
                "threshold": threshold,
                "summary_str": summary_str,
                "use_herald": use_herald,
            },
        ),
        f"{qubit} histogram": PlotDefinition(
            function=wrap_mpl_plot(plot_histograms),
            default_kwargs=default_kwargs
            | {
                "hist_dict": hist_dict,
                "fit_dict": fit_dict,
                "hist_dict_pre": hist_dict_pre,
                "fit_dict_pre": fit_dict_pre,
            },
        ),
    }
    if training:
        plots.update(
            {
                f"{qubit} IQ raw": PlotDefinition(
                    function=wrap_mpl_plot(plot_iq_raw),
                    default_kwargs=default_kwargs
                    | {
                        "readout_result_key": readout_result_key,
                        "center": center,
                        "rot": rot,
                        "classifier": classifier,
                    },
                ),
            }
        )
    return plots


def _make_observations(  # noqa: PLR0913
    analyze_result: AnalyzeResult,
    qubit: str,
    use_herald: bool,
    ssro_mu_g: Variable,
    ssro_mu_e: Variable,
    fidelity: float,
    g_error: float,
    e_error: float,
    fidelity_std: float | None,
    g_error_std: float | None,
    e_error_std: float | None,
    phase: float | None,
    integration_threshold: float,
    center_values: tuple,
    training: bool,
    qubit_temperature: float | None,
    qubit_temperature_std: float | None,
    qubit_temperature_upper_limit: float | None,
    qubit_temperature_upper_limit_std: float | None,
    init_error: float | None,
    init_error_std: float | None,
) -> None:
    """Save single shot readout analysis results as observations and settings.

    Args:
        analyze_result: AnalyzeResult instance to which observations are added.
        qubit: Qubit for which the observations are saved.
        use_herald: If True, tag the fidelity, assignment error, and
            initialization error metric names with the herald pulse info.
            Whether `qubit_temperature`/`init_error` are actually recorded is
            controlled independently by the caller passing `None` for them.
        ssro_mu_g: Ground state IQ center extracted from histogram fit.
        ssro_mu_e: Excited state IQ center extracted from histogram fit.
        fidelity: Single shot readout fidelity.
        g_error: Probability of measuring 1 if ground state was prepared.
        e_error: Probability of measuring 0 if excited state was prepared.
        fidelity_std: Standard deviation of the fidelity.
        g_error_std: Standard deviation of `g_error`.
        e_error_std: Standard deviation of `e_error`.
        phase: Readout pulse phase to save, only used if `training` is True.
        integration_threshold: Integration threshold to save, only used if
            `training` is True.
        center_values: Tuple of (g_center, e_center, g_stderr, e_stderr).
        training: If True, save phase and threshold as settings observations.
        qubit_temperature: Qubit temperature estimated from heralded data,
            or None if not available.
        qubit_temperature_std: Standard deviation of `qubit_temperature`.
        qubit_temperature_upper_limit: Qubit temperature upper limit estimated
            from non-heralded data.
        qubit_temperature_upper_limit_std: Standard deviation of
            `qubit_temperature_upper_limit`.
        init_error: Difference between the preselected and postselected mixing
            errors extracted from the histogram fits, or None if not available.
        init_error_std: Standard deviation of `init_error`.

    """
    settings = analyze_result.run_result.run_definition.sweep_definition.settings
    options = analyze_result.run_result.run_definition.options
    measure_gate_name = get_measure_gate_name(options)
    gate_properties = settings.get_gate_properties_for_locus(measure_gate_name, qubit)
    gate_node = get_gate_node_for_locus(qubit, settings, measure_gate_name)
    implementation = get_default_implementation_name(qubit, settings, measure_gate_name)

    suffixes = {}
    if use_herald:
        herald_gate_name = get_measure_gate_name(options, measure_added_by_mqe="heralding")
        herald_implementation = get_default_implementation_name(qubit, settings, herald_gate_name)
        suffixes = {"herald": f"{herald_gate_name}.{herald_implementation}"}

    if training and phase is not None:
        # phase is not None is guaranteed by the caller when training is True
        analyze_result.add_setting_observation(
            setting=gate_node.phase,
            value=phase,
            validation_rules=[RangeValidationRule(-np.pi, np.pi)],
        )
        analyze_result.add_setting_observation(setting=gate_node.integration_threshold, value=integration_threshold)
        analyze_result.add_setting_observation(
            setting=gate_properties.average_response_phase,
            value=phase,
            validation_rules=[RangeValidationRule(-np.pi, np.pi)],
        )

    analyze_result.add_observation(
        dut_field=f"{qubit}.{oparams.SINGLE_SHOT_READOUT_G.name}",
        value=ssro_mu_g.nominal_value,
        uncertainty=ssro_mu_g.std_dev,
        unit="",
    )
    analyze_result.add_observation(
        dut_field=f"{qubit}.{oparams.SINGLE_SHOT_READOUT_E.name}",
        value=ssro_mu_e.nominal_value,
        uncertainty=ssro_mu_e.std_dev,
        unit="",
    )

    analyze_result.add_setting_observation(
        setting=gate_properties.average_response_g,
        value=center_values[0],
        uncertainty=center_values[2],
    )
    analyze_result.add_setting_observation(
        setting=gate_properties.average_response_e,
        value=center_values[1],
        uncertainty=center_values[3],
    )
    if qubit_temperature is not None:
        if np.isnan(qubit_temperature):
            logger.warning(
                "Invalid qubit temperature (%s) for qubit %s, skipping observation.", qubit_temperature, qubit
            )
        else:
            analyze_result.add_observation(
                dut_field=f"{qubit}.qubit_temperature",
                value=qubit_temperature,
                uncertainty=qubit_temperature_std,
                unit="K",
            )
    if qubit_temperature_upper_limit is not None:
        if np.isnan(qubit_temperature_upper_limit):
            logger.warning(
                "Invalid qubit temperature upper limit (%s) for qubit %s, skipping observation.",
                qubit_temperature_upper_limit,
                qubit,
            )
        else:
            analyze_result.add_observation(
                dut_field=f"{qubit}.qubit_temperature_upper_limit",
                value=qubit_temperature_upper_limit,
                uncertainty=qubit_temperature_upper_limit_std,
                unit="K",
            )

    analyze_result.add_observation_with_qon(
        qon=QONGateMetric(
            method="ssro",
            gate=measure_gate_name,
            implementation=implementation,
            locus_str=qubit,
            metric="fidelity",
            suffixes=suffixes,
        ),
        value=fidelity,
        uncertainty=fidelity_std,
        unit="",
        validation_rules=[RangeValidationRule(0, 1)],
    )
    analyze_result.add_observation_with_qon(
        qon=QONGateMetric(
            method="ssro",
            gate=measure_gate_name,
            implementation=implementation,
            locus_str=qubit,
            metric="assignment_error",
            suffixes=suffixes,
        ),
        value=1 - fidelity,
        uncertainty=fidelity_std,
        unit="",
        validation_rules=[RangeValidationRule(0, 1)],
    )

    analyze_result.add_observation_with_qon(
        qon=QONGateMetric(
            method="ssro",
            gate=measure_gate_name,
            implementation=implementation,
            locus_str=qubit,
            metric="error_0_to_1",
            suffixes=suffixes,
        ),
        value=g_error,
        uncertainty=g_error_std,
        unit="",
        validation_rules=[RangeValidationRule(0.0, 0.5)],
    )
    analyze_result.add_observation_with_qon(
        qon=QONGateMetric(
            method="ssro",
            gate=measure_gate_name,
            implementation=implementation,
            locus_str=qubit,
            metric="error_1_to_0",
            suffixes=suffixes,
        ),
        value=e_error,
        uncertainty=e_error_std,
        unit="",
        validation_rules=[RangeValidationRule(0.0, 0.5)],
    )
    analyze_result.add_setting_observation(
        setting=gate_properties.single_shot_01_error,
        value=g_error,
        uncertainty=g_error_std,
        validation_rules=[RangeValidationRule(0.0, 0.5)],
    )
    analyze_result.add_setting_observation(
        setting=gate_properties.single_shot_10_error,
        value=e_error,
        uncertainty=e_error_std,
        validation_rules=[RangeValidationRule(0.0, 0.5)],
    )
    if init_error is not None:
        if np.isnan(init_error) or init_error < 0:
            # A failed or noisy double Gaussian fit can yield a NaN or unphysical negative init_error;
            # skip the observation instead of failing the run on the range validation.
            logger.warning("Invalid init_error (%s) for qubit %s, skipping observation.", init_error, qubit)
        else:
            init_error_suffixes = suffixes | {"measure": f"{measure_gate_name}.{implementation}"}
            quantity = "init_error" + "".join(f":{key}={value}" for key, value in init_error_suffixes.items())
            analyze_result.add_observation(
                dut_field=str(QONCharacterization(component=qubit, quantity=quantity)),
                value=init_error,
                unit="",
                uncertainty=init_error_std,
                validation_rules=[RangeValidationRule(0.0, 1.0)],
            )


def _calculate_postselected_readout_result(  # noqa: PLR0913
    dataset: xr.Dataset,
    settings: SettingNode,
    readout_result_key: str,
    qubit: str,
    classifier: str,
    thresholding_cdf: bool,
    stored_threshold: float | None = None,
    stored_phase: float | None = None,
    gate_phase: float | None = None,
) -> xr.Dataset:
    """Calculates post-selected readout result.

    Calculates post-selected readout result, reshapes hardware sweeps
    into proper dimensions of the dataset and adds the post-selected
    readout result to the dataset.

    Args:
        dataset: The unprocessed raw data as it comes from the station control.
        settings: Settings that dataset was created with
        readout_result_key: The key to be used to fetch the data array
            from dataset.
        qubit: A qubit for which single shot fidelity is tested.
        classifier: classifier used in analysis, either "LDA" or "PCA".
        thresholding_cdf: If True, the herald threshold is picked based on
            difference of cumulative distribution functions of g and e states.
        stored_threshold: Previously saved hardware-frame integration
            threshold to reuse for herald filtering, or None during training.
        stored_phase: Previously saved hardware-frame readout phase
            corresponding to `stored_threshold`, or None during training.
        gate_phase: Current readout gate phase, used together with
            `stored_phase` to rotate the data into the saved frame.

    Returns:
        The processed dataset with post-selected readout result, where the shape
        is ``(len(hard_sweeps[0]), ..., len(hard_sweeps[-1]), s0, s1, ...)``,
        where s0, s1 etc. denote the dimensions of the soft sweeps. Note
        that len(hard_sweeps[0]) corresponds to the dimension of the
        default sweep parameter.

    """
    herald_key = f"{qubit}____HERALD_readout_single_shot"
    if "herald" in settings.controllers[qubit].children:
        herald_key = settings.controllers[qubit].herald.result.name

    result_data = dataset[readout_result_key]
    rotation = None
    if stored_phase is not None and gate_phase is not None:
        rotation = gate_phase - stored_phase
    readouts_1d = [
        _process_herald(
            readout_result,
            herald,
            classifier,
            thresholding_cdf,
            stored_threshold=stored_threshold,
            rotation=rotation,
        )
        for readout_result, herald in zip(_data_selector(result_data), _data_selector(dataset[herald_key]))
    ]
    shape = [result_data.coords[dim].shape[0] for dim in result_data.dims]

    new_data_array = xr.DataArray(
        data=np.reshape(np.ravel(np.array(readouts_1d)), shape, order="C"),
        dims=result_data.dims,
        coords=result_data.coords.variables.mapping,
    )
    annotate(new_data_array, POSTSELECTED_READOUT_RESULT, qubit)
    dataset.update({new_data_array.name: new_data_array})
    return dataset


def _process_herald(
    readout_result: xr.DataArray,
    herald: xr.DataArray,
    classifier: str,
    thresholding_cdf: bool,
    return_threshold: bool = False,
    stored_threshold: float | None = None,
    rotation: float | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Apply herald-based filtering to ground and excited readout shots.

    Args:
        readout_result: Main readout single shot data for one sweep point.
        herald: Heralding readout single shot data for the same sweep point.
        classifier: classifier used in analysis, either "LDA" or "PCA".
        thresholding_cdf: If True and `stored_threshold` is None, the
            threshold is picked based on difference of cumulative
            distribution functions of g and e states.
        return_threshold: If True, return the raw and filtered data together
            with the threshold instead of the concatenated filtered data.
        stored_threshold: Previously saved hardware-frame integration
            threshold to reuse instead of computing a new one.
        rotation: Rotation to apply to `readout_result` to match the frame
            in which `stored_threshold` was saved, or None to derive a new
            center and rotation from the data.

    Returns:
        Concatenated filtered ground and excited state data, or if
        `return_threshold` is True, a tuple of the raw ground and excited
        data, the filtered ground and excited data, and the threshold used.

    """
    center_and_rotate_params = None
    if rotation is not None:
        center_and_rotate_params = (np.nanmean(readout_result.values), rotation)
    data_g, data_e, cent_rot_params = ssro_helper.format_g_and_e_data(
        readout_result,
        classifier,
        center_and_rotate_params=center_and_rotate_params,
    )
    data_g_herald, data_e_herald, _ = ssro_helper.format_g_and_e_data(herald, classifier, cent_rot_params)
    if stored_threshold is not None:
        threshold = stored_threshold - np.real(cent_rot_params[0] * np.exp(-1j * cent_rot_params[1]))
    elif thresholding_cdf:
        threshold = ssro_helper.find_threshold_cdf(np.array([data_g, data_e]))
    else:
        threshold = ssro_helper.find_threshold(data_g, data_e)
    data_g_clean, data_e_clean = ssro_helper.filter_initial_excited_states(
        data_g, data_e, data_g_herald, data_e_herald, threshold
    )
    if return_threshold:
        return data_g, data_e, data_g_clean, data_e_clean, threshold
    return np.concatenate((data_g_clean, data_e_clean))


def _data_selector(dataset: xr.DataArray) -> Iterable[xr.DataArray]:
    """Iterates over the unique non-default sweep results.

    Args:
        dataset: Readout data array with repetition and sweep dimensions.

    Yields:
        The data array selected at each unique combination of sweep values.

    """
    dims = [dim for dim in dataset.dims if dim not in {REPETITIONS.name, oparams.EXCITE_PULSE.name}]
    if dims:
        for data_1d in itertools.product(*[dataset[dim] for dim in reversed(dims)]):
            select = {}
            for i, _ in enumerate(data_1d):
                select[data_1d[i].name] = data_1d[i].data
            yield dataset.sel(select)
    else:
        yield dataset


def _reshape_for_dataset(
    dims_from: xr.DataArray,
    parameter: Parameter,
    data_array: np.ndarray,
    prefix: str = "",
) -> xr.DataArray:
    """Adds calculated parameters to the dataset preserving its dimensions.

    Args:
        dims_from: Data array whose sweep dimensions and coordinates are reused.
        parameter: Parameter used to annotate the resulting data array.
        data_array: Flat array of calculated values to reshape.
        prefix: Optional qubit prefix used when annotating the data array.

    Returns:
        A new data array holding `data_array` reshaped to match `dims_from`.

    """
    data = dims_from.isel({REPETITIONS.name: 0, oparams.EXCITE_PULSE.name: 0}, drop=True)
    shape = [data.coords[dim].shape[0] for dim in data.dims]
    new_data_array = xr.DataArray(
        data=np.reshape(np.ravel(data_array), shape, order="F"),
        dims=data.dims,
        coords=data.coords.variables.mapping,
    )
    new_data_array = annotate(new_data_array, parameter, prefix)
    return new_data_array
