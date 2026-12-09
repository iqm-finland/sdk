# Copyright 2022-2026 IQM Quantum Computers Oyj
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Surface code exa analysis utils."""

from collections.abc import Callable, Sequence
from functools import partial
import logging
from typing import Any, Literal

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from pandas import MultiIndex
import stim
import xarray as xr

from exa.common.qcm_data import ChipTopology
from exa.core import (
    AnalyzeResult,
    PlotDefinition,
    RangeValidationRule,
    RunResult,
    annotate,
    wrap_mpl_plot,
)
from exa.core.util import natural_keys
from iqm.cpc.compiler.post_process import RAGGED_DATA_INDEX, TRIGGER_INDEX
from iqm.qecs.decoders import Decoder, DecoderType, get_decoder_instances
from iqm.qecs.error_model.noise_model import NoiseModel, resolve_noise_model
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.detectors import compute_detector_correlations
from iqm.qecs.experiments.analysis_helpers.exa_plots import exa_plot_code_on_qpu
from iqm.qecs.experiments.analysis_helpers.post_process import (
    POST_SELECTION_TAG,
    add_f_states,
    add_leakage_fit,
    drop_stale_decoder_arrays,
)
from iqm.qecs.experiments.analysis_helpers.stim_plots import plot_detector_correlations
from iqm.qecs.parameters import (
    CODE_DISTANCE,
    CYCLE_COUNT,
    DETECT_LEAKAGE,
    DETECTION_PROBABILITY,
    DYNAMICAL_DECOUPLING,
    EXPERIMENT_TYPE,
    INITIAL_STATE,
    RESET_ANCILLA,
    STABILIZER_TYPE,
    ResultArrays,
    get_run_option,
)
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.surface_code.circuit.noise_model import generate_noise_model
from iqm.qecs.surface_code.circuit.stim_circuit import generate_circuit
from iqm.qecs.surface_code.sc_analysis_framework import (
    SurfaceCodeAnalysisFramework,
    SurfaceCodeMemoryFramework,
    SurfaceCodeStabilityFramework,
)
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.framework import ancilla_detection_probability, surface_measurements
from iqm.qecs.surface_code.utils.leakage import (
    leakage_masked_arrays,
    leakage_survival_rate_per_cycle,
)
from iqm.qecs.surface_code.utils.plots import (
    get_ancilla_labels,
    plot_detection_probabilities,
    plot_leakage,
    plot_logical_memory_result,
    plot_memory_leakage,
    plot_stability_result,
    plot_stabilizer_product,
)
from iqm.station_control.client.qon import locus_str_to_locus
from iqm.station_control.interface.models import RunDefinition

logger = logging.getLogger(__name__)


def get_iq_data_from_dataset(dataset: xr.Dataset, components: list[str]) -> tuple[list, list]:
    """Extract IQ data from exa experiment result and reformat it into a nested list structure.

    Args:
        dataset: Full or reduced dataset from the experimental run.
        components: List of components, either all data or all ancilla qubits.

    Returns:
        The ``<qubit>_state`` data arrays (discriminated states) and the ``<qubit>_readout_single_shot`` data arrays
        (raw IQ data), each a list with one entry per component, in the order of ``components``.

    """
    state_dataset = [dataset[qubit + "_state"] for qubit in components]
    iq_dataset = [dataset[qubit + "_readout_single_shot"] for qubit in components]

    return state_dataset, iq_dataset


def _readout(data_color: xr.Dataset, qubit: str, post_select_leakage: bool) -> xr.DataArray:
    """Readout of ``qubit`` to decode: the calibrated 0/1 discrimination, with 2 where the three-state classifier read
    the F state if post-selecting on leakage.
    """
    bits = data_color[f"{qubit}_state_single_shot"]
    if not post_select_leakage:
        return bits
    return xr.where(data_color[f"{qubit}_state"] == 2, 2, bits)


def _get_dict_results(
    ancilla_results: np.ndarray,
    data_results: np.ndarray,
    ancilla_cycle: np.ndarray,
    data_cycle: np.ndarray,
) -> tuple[ResultArrays, np.ndarray]:
    """Format the ragged results into a mapping, where keys are the number of cycles and the values are tuples
    of ancilla and data results.

    Leaves out the shots in which any qubit read 2, which only a post-selecting :func:`_readout` gives, and
    calculates the number of shots remaining.

    Args:
        ancilla_results: Integer array of ancilla results of the shape ``(num_ancilla, cycle_count, repetitions)``,
            see :func:`_readout`.
        data_results: Integer array of data qubit results of the shape ``(num_data, repetitions)``.
        ancilla_cycle: Ragged cycle coordinate for ancilla, includes all measurements.
        data_cycle: Cycle index coordinate for data, equal to the number of ancilla measurements before the data
            measurement.

    Returns:
        Results mapping.
        Number of surviving shots per number of cycles.

    """
    results = {}
    number_of_shots = []
    for jdx, cycle_idx in enumerate(data_cycle):
        ancilla_partial = ancilla_results[:, ancilla_cycle == cycle_idx, :]
        data_partial = data_results[:, jdx, :]
        ancilla_partial, data_partial = leakage_masked_arrays(ancilla_partial, data_partial)
        results[int(cycle_idx)] = (ancilla_partial, data_partial)
        number_of_shots.append(data_partial.shape[1])

    return results, np.array(number_of_shots)


def get_detection_probability(
    analyze_result: AnalyzeResult,
    data_color: xr.Dataset,
    framework: SurfaceFramework,
    circuit: stim.Circuit,
    components: list[str],
    layout_id: str,
    post_select_leakage: bool,
) -> xr.DataArray:
    """Calculate the detection probability and add to the analysis result.

    Uses :func:`~iqm.qecs.surface_code.utils.framework.ancilla_detection_probability` to get the detection
    probability per ancilla and cycle from the experimental shots and the detectors of ``circuit``.

    In case of the F state detection also calculates the total leakage from ancilla and data qubits as well as the
    total survival rate per cycle, from all shots.

    Args:
        analyze_result: Full result.
        data_color: Reduced dataset corresponding to results for one layout only.
        framework: Engine to calculate the detection probability.
        circuit: Stim circuit of the experiment, defining the detectors.
        components: List of physical qubits in order.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        post_select_leakage: Whether to leave out every shot in which any qubit read the F state from the detection
            probability and correlations.

    Returns:
        Detection probability array.

    Raises:
        ValueError: If ``post_select_leakage`` is set but the run did not detect leakage.

    """
    num_ancilla = framework.number_ancilla()
    options = analyze_result.run_result.run_definition.options or {}

    n_cycles = options[CYCLE_COUNT.name]
    detect_leakage = get_run_option(options, DETECT_LEAKAGE.name)
    if post_select_leakage and not detect_leakage:
        raise ValueError("Leakage post-selection needs the F-state readout, from a run with detect_leakage.")
    ancilla_qubits = components[:num_ancilla]
    data_qubits = components[num_ancilla:]

    ancilla = analyze_result.dataset[f"{layout_id}_ancilla"]
    data = analyze_result.dataset[f"{layout_id}_data"]

    def stack(readout: Callable[[str], xr.DataArray]) -> tuple[xr.DataArray, xr.DataArray]:
        """Stack a readout of the ancillas and of the data qubits."""
        ancillas = [readout(qubit).rename({f"{qubit}_readout_slot": "cycle"}) for qubit in ancilla_qubits]
        return xr.concat(ancillas, ancilla), xr.concat([readout(qubit) for qubit in data_qubits], data)

    ancilla_dataset, data_qubit_dataset = stack(lambda qubit: _readout(data_color, qubit, post_select_leakage))
    # without detect_leakage there are no states; the results stand in, unused
    ancilla_states, data_states = (
        stack(lambda qubit: data_color[f"{qubit}_state"]) if detect_leakage else (ancilla_dataset, data_qubit_dataset)
    )

    cycle_array = np.arange(n_cycles + 1)
    cycle_da = CYCLE_COUNT.build_data_array(cycle_array)
    analyze_result.add_arrays(cycle_da)

    def _get_detection(
        ancilla_results: np.ndarray, data_results: np.ndarray, ancilla_states: np.ndarray, data_states: np.ndarray
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Calculate detection probability per ancilla, and the leakage from the three-state ``states``."""
        if post_select_leakage:
            ancilla_kept, data_kept = leakage_masked_arrays(ancilla_results, data_results)
        else:
            ancilla_kept = ancilla_results.astype(bool)
            data_kept = data_results.astype(bool)

        detection_events = circuit.compile_m2d_converter().convert(
            measurements=surface_measurements(ancilla_kept, data_kept),
            append_observables=False,
        )
        detection_probability = ancilla_detection_probability(circuit, detection_events, num_ancilla, n_cycles)
        corr_mat = compute_detector_correlations(detection_events)

        if not detect_leakage:
            return detection_probability, corr_mat

        ancilla_leakage = np.pad(np.mean(ancilla_states == 2, axis=2), [(0, 0), (0, 1)])
        data_qubit_leakage = np.mean(data_states == 2, axis=1)

        survival_rate = leakage_survival_rate_per_cycle(
            ancilla_results=ancilla_states,
            data_results=data_states,
        )
        return (
            detection_probability,
            ancilla_leakage,
            data_qubit_leakage,
            survival_rate,
            corr_mat,
        )

    output_dims = (
        [[f"{layout_id}_ancilla", cycle_da.name], ["node_i", "node_j"]]
        if not detect_leakage
        else [
            [f"{layout_id}_ancilla", cycle_da.name],
            [f"{layout_id}_ancilla", cycle_da.name],
            [f"{layout_id}_data"],
            [cycle_da.name],
            ["node_i", "node_j"],
        ]
    )

    all_arrays = xr.apply_ufunc(
        _get_detection,
        ancilla_dataset,
        data_qubit_dataset,
        ancilla_states,
        data_states,
        input_core_dims=[
            [f"{layout_id}_ancilla", "cycle", "repetitions"],
            [f"{layout_id}_data", "repetitions"],
            [f"{layout_id}_ancilla", "cycle", "repetitions"],
            [f"{layout_id}_data", "repetitions"],
        ],
        # ignore mypy error due to cycle_da.name being of type 'Hashable | None'
        output_core_dims=output_dims,  # type:ignore[arg-type]
        vectorize=True,
    )

    # if I make the output of `_get_detection` a tuple with one thing in it, tests fail; so instead put if-else here
    detection_prob = annotate(all_arrays[0], DETECTION_PROBABILITY.name, prefix=layout_id)
    corr_mat = annotate(all_arrays[-1], "correlation_matrix", prefix=layout_id)
    analyze_result.add_arrays(detection_prob)
    analyze_result.add_arrays(corr_mat)

    if detect_leakage:
        ancilla_leakage_da = annotate(all_arrays[1], "ancilla_leakage", prefix=layout_id)
        data_leakage_da = annotate(all_arrays[2], "data_leakage", prefix=layout_id)
        survival_rate_da = annotate(all_arrays[3], "survival_rate", prefix=layout_id)
        analyze_result.add_arrays(ancilla_leakage_da, data_leakage_da, survival_rate_da)
        add_leakage_fit(analyze_result, ancilla_leakage_da, analyze_result.dataset["cycle_count"], layout_id)

    return analyze_result.dataset[f"{layout_id}_{DETECTION_PROBABILITY.name}"]


def analyze_exa_surface_code(
    group: Sequence[str], run_result: RunResult, data_color: xr.Dataset, *, post_select_leakage: bool = False
) -> AnalyzeResult:
    """Analyze the surface code experiment.

    Calculate detection probability on ancillas.

    Args:
        group: Layout components, ancilla qubits followed by data qubits.
        run_result: The exa run result containing the full dataset and run data.
        data_color: Reduced dataset corresponding to results for one layout only.
        post_select_leakage: Whether to leave out every shot in which any qubit read the F state from the detection
            probability. Needs a run with ``detect_leakage``. The detection probability observations then end with
            ``:post_selected=leakage``.

    Returns:
        Data object for the result of the analysis.

    Raises:
        ValueError: If ``post_select_leakage`` is set for a run without ``detect_leakage``.

    """
    detect_leakage = get_run_option(run_result.run_definition.options, DETECT_LEAKAGE.name)
    distance = run_result.run_definition.options[CODE_DISTANCE.name]
    n_cycles = run_result.run_definition.options[CYCLE_COUNT.name]
    components = list(group)
    analyze_result = AnalyzeResult(run_result=run_result, observations=[])

    if detect_leakage:
        data_color = add_f_states(group, run_result)

    framework = get_surface_framework_for_run(run_result.run_definition)
    layout_map = get_layout_map(components, framework)  # regenerate layout for parallel analysis
    ancilla_qubits = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]
    layout_id = "__".join([layout_map["A_0"], layout_map["D_0"], layout_map["D_1"]])

    circuit = generate_circuit(framework, n_cycles, reset_ancilla=run_result.run_definition.options[RESET_ANCILLA.name])

    ancilla = xr.DataArray(
        np.array(ancilla_qubits),
        dims=[f"{layout_id}_ancilla"],
        name=f"{layout_id}_ancilla",
    )
    data = xr.DataArray(np.array(data_qubits), dims=[f"{layout_id}_data"], name=f"{layout_id}_data")
    analyze_result.add_arrays(ancilla, data)

    detection_probability = get_detection_probability(
        analyze_result,
        data_color,
        framework,
        circuit,
        components,
        layout_id,
        post_select_leakage,
    )

    if len(detection_probability.dims) > 2:
        return analyze_result

    post_selection_tag = POST_SELECTION_TAG if post_select_leakage else ""
    for index, qubit in enumerate(ancilla_qubits):
        det_avg = detection_probability.sel({f"{layout_id}_ancilla": qubit}, drop=True).mean(CYCLE_COUNT.name).item()
        analyze_result.add_observation(
            dut_field=(
                f"metrics.surface_code.{qubit}.{layout_id}.detection_probability:d={distance}:n={n_cycles}"
                f"{post_selection_tag}"
            ),
            value=det_avg,
            unit="",
            uncertainty=None,
            validation_rules=[RangeValidationRule(0, 1)],
        )
        if detect_leakage:
            initial_leakage_rate = analyze_result.dataset[f"{layout_id}_initial_leakage_rate"].values[index]
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code.{qubit}.{layout_id}.initial_leakage_rate:d={distance}:n={n_cycles}",
                value=initial_leakage_rate,
                unit="",
                uncertainty=None,
                validation_rules=[RangeValidationRule(0, 1)],
            )

            initial_leakage_rate = analyze_result.dataset[f"{layout_id}_leakage_saturation"].values[index]
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code.{qubit}.{layout_id}_leakage_saturation:d={distance}:n={n_cycles}",
                value=initial_leakage_rate,
                unit="",
                uncertainty=None,
                validation_rules=[RangeValidationRule(0, 1)],
            )

    det_avg = detection_probability.mean([CYCLE_COUNT.name, f"{layout_id}_ancilla"]).item()
    analyze_result.add_observation(
        dut_field=(
            f"metrics.surface_code.average.{layout_id}.detection_probability:d={distance}:n={n_cycles}"
            f"{post_selection_tag}"
        ),
        value=det_avg,
        unit="",
        uncertainty=None,
        validation_rules=[RangeValidationRule(0, 1)],
    )

    analyze_result.plots[f"{layout_id} Detection probability"] = PlotDefinition(
        function=_plot_exa_surface_code_detection,
        default_kwargs={
            "layout_id": layout_id,
            "framework": framework,
            "layout_map": layout_map,
        },
    )

    analyze_result.plots[f"{layout_id} Correlation matrix"] = PlotDefinition(
        function=_plot_exa_surface_code_correlations,
        default_kwargs={
            "layout_id": layout_id,
            "circuit": circuit,
            "layout_map": layout_map,
        },
    )

    if not detect_leakage:
        return analyze_result

    analyze_result.plots[f"{layout_id} Leakage post-selection results"] = PlotDefinition(
        function=_plot_exa_surface_code_ancilla_leakage,
        default_kwargs={
            "components": components,
            "layout_id": layout_id,
            "framework": framework,
        },
    )

    return analyze_result


def get_surface_framework_for_run(run_definition: RunDefinition) -> SurfaceFramework:
    """The surface code of a run, from its options.

    Args:
        run_definition: Run definition of an :class:`~iqm.qecs.surface_code.exa_sc_experiment.EXASurfaceCode` run.

    Returns:
        Surface framework of the run.

    """
    options = run_definition.options
    return SurfaceFramework(
        distance=options[CODE_DISTANCE.name],
        initial_state=options[INITIAL_STATE.name],
        stabilizer_type=options.get(STABILIZER_TYPE.name, "CSS"),
        experiment=options.get(EXPERIMENT_TYPE.name),
    )


def get_logical_error_rate_memory(
    analyze_result: AnalyzeResult,
    ancilla_dataset: xr.DataArray,
    data_qubit_dataset: xr.DataArray,
    memory_framework: SurfaceCodeMemoryFramework,
    layout_id: str,
    layout: CircuitLayout,
    noise_model: NoiseModel,
    decoders: dict[str, Decoder],
) -> tuple[xr.DataArray, xr.DataArray]:
    """Decode and fit logical error rates per sweep point.

    Calls :meth:`SurfaceCodeMemoryFramework.analyze` inside a function vectorized with :func:`xarray.apply_ufunc`. Add
    all the fits and parameters to the dataset.

    Args:
        analyze_result: Full result.
        ancilla_dataset: All ancilla qubit results.
        data_qubit_dataset: All data qubit results.
        memory_framework: Framework object to do the heavy lifting.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        layout: Full circuit layout.
        noise_model: Noise model used to inject noise into stim circuits.
        decoders: Mapping from name to decoder, each decoding the results along a ``"decoder"`` dimension.

    Returns:
        Logical error rate and its uncertainty. Adds everything else to the dataset.

    """
    options = analyze_result.run_result.run_definition.options
    reset_ancilla = options[RESET_ANCILLA.name]

    cycle_da = data_qubit_dataset.cycle_count
    ancilla_cycle_da = ancilla_dataset.ancilla_cycle_count

    def _get_fits(
        ancilla_results: np.ndarray,
        data_results: np.ndarray,
        decoder_name: str,
    ) -> tuple[
        float,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        int,
        np.ndarray,
        np.ndarray,
        np.ndarray,
    ]:
        results, number_of_shots = _get_dict_results(
            ancilla_results,
            data_results,
            ancilla_cycle_da.values,
            cycle_da.values,
        )

        memory_framework.analyze(
            results=results,
            layout=layout,
            reset_ancilla=reset_ancilla,
            noise_model=noise_model,
            decoder=decoders[decoder_name],
        )

        return (
            memory_framework.fitted_simple_ler,
            memory_framework.fitted_simple_ler_stderr,
            np.array(memory_framework.fitted_ler),
            np.array(memory_framework.error_probability),
            np.array(memory_framework.error_probability_stderr),
            np.array(memory_framework.fitted_error_probability),
            np.array(memory_framework.fitted_simple_error_probability),
            np.array(memory_framework.fit_params),
            np.array(memory_framework.experimental_ler),
            np.array(memory_framework.experimental_ler_stderr),
            memory_framework.relevant_index_for_error_rate,
            number_of_shots,
            memory_framework.detection_probability,
            memory_framework.correlation_matrix,
        )

    all_arrays = xr.apply_ufunc(
        _get_fits,
        ancilla_dataset,
        data_qubit_dataset,
        xr.DataArray(list(decoders), dims="decoder", coords={"decoder": list(decoders)}),
        input_core_dims=[
            [f"{layout_id}_ancilla", "ragged_cycle", "repetitions"],
            [f"{layout_id}_data", "cycle_count", "repetitions"],
            [],
        ],
        output_core_dims=[
            [],
            [],
            [cycle_da.name],
            [cycle_da.name],
            [cycle_da.name],
            [cycle_da.name],
            [cycle_da.name],
            ["fit_params"],
            [cycle_da.name],
            [cycle_da.name],
            [],
            [cycle_da.name],
            [f"{layout_id}_ancilla", "cycle_index"],
            ["node_i", "node_j"],
        ],
        vectorize=True,
    )

    simple_error_rate_da = annotate(all_arrays[0], "fitted_simple_ler", prefix=layout_id)
    simple_error_rate_stderr_da = annotate(all_arrays[1], "fitted_simple_ler_stderr", prefix=layout_id)
    error_rate_da = annotate(all_arrays[2], "fitted_ler", prefix=layout_id)
    error_probability_da = annotate(all_arrays[3], "error_probability", prefix=layout_id)
    error_probability_stderr_da = annotate(all_arrays[4], "error_probability_stderr", prefix=layout_id)
    fidelity_da = annotate(1 - 2 * error_probability_da, "fidelity", prefix=layout_id)
    fidelity_stderr_da = annotate(2 * error_probability_stderr_da, "fidelity_stderr", prefix=layout_id)
    fitted_probability_da = annotate(all_arrays[5], "fitted_error_probability", prefix=layout_id)
    fitted_simple_probability_da = annotate(all_arrays[6], "fitted_simple_error_probability", prefix=layout_id)
    fit_params_da = annotate(all_arrays[7], "fit_params", prefix=layout_id)
    experimental_ler_da = annotate(all_arrays[8], "experimental_ler", prefix=layout_id)
    experimental_ler_stderr_da = annotate(all_arrays[9], "experimental_ler_stderr", prefix=layout_id)
    index_for_error_rate_da = annotate(all_arrays[10], "relevant_index_for_error_rate", prefix=layout_id)
    number_of_shots_da = annotate(all_arrays[11].isel(decoder=0, drop=True), "number_of_shots", prefix=layout_id)
    detection_probability_da = annotate(
        all_arrays[12].isel(decoder=0, drop=True), "detection_probability", prefix=layout_id
    )
    correlation_matrix_da = annotate(all_arrays[13].isel(decoder=0, drop=True), "correlation_matrix", prefix=layout_id)

    analyze_result.add_arrays(
        simple_error_rate_da,
        simple_error_rate_stderr_da,
        error_rate_da,
        error_probability_da,
        error_probability_stderr_da,
        fidelity_da,
        fidelity_stderr_da,
        fitted_probability_da,
        fitted_simple_probability_da,
        fit_params_da,
        experimental_ler_da,
        experimental_ler_stderr_da,
        index_for_error_rate_da,
        number_of_shots_da,
        detection_probability_da,
        correlation_matrix_da,
    )

    return simple_error_rate_da, simple_error_rate_stderr_da


def get_suppression_rate_stability(
    analyze_result: AnalyzeResult,
    ancilla_dataset: xr.DataArray,
    data_qubit_dataset: xr.DataArray,
    stability_framework: SurfaceCodeStabilityFramework,
    layout_id: str,
    layout: CircuitLayout,
    noise_model: NoiseModel,
    decoders: dict[str, Decoder],
) -> tuple[
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
]:
    """Decode and fit the stability suppression rates per sweep point.

    Calls :meth:`SurfaceCodeStabilityFramework.analyze` inside a function vectorized with :func:`xarray.apply_ufunc`.
    Adds all the fits and parameters to the dataset.

    Args:
        analyze_result: Full result.
        ancilla_dataset: All ancilla qubit results.
        data_qubit_dataset: All data qubit results.
        stability_framework: Framework object to do the heavy lifting.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        layout: Full circuit layout.
        noise_model: Noise model of the noisy circuits the decoder is built from.
        decoders: Mapping from name to decoder, each decoding the results along a ``"decoder"`` dimension.

    Returns:
        The double exponential fit parameters ``rate_1``, ``A1``, ``rate_2`` and ``A2`` of
        :meth:`SurfaceCodeStabilityFramework.fit`, each followed by its standard error. Adds everything else to the
        dataset.

    """
    options = analyze_result.run_result.run_definition.options
    reset_ancilla = options[RESET_ANCILLA.name]

    cycle_da = data_qubit_dataset.cycle_count
    ancilla_cycle_da = ancilla_dataset.ancilla_cycle_count

    def _get_fits(
        ancilla_results: np.ndarray,
        data_results: np.ndarray,
        decoder_name: str,
    ) -> tuple[
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        float,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        np.ndarray,
        int,
        np.ndarray,
        np.ndarray,
    ]:
        results, number_of_shots = _get_dict_results(
            ancilla_results,
            data_results,
            ancilla_cycle_da.values,
            cycle_da.values,
        )

        stability_framework.analyze(
            results=results,
            layout=layout,
            reset_ancilla=reset_ancilla,
            noise_model=noise_model,
            decoder=decoders[decoder_name],
        )

        flip_prob = np.array([np.pad(p, (1, 0)) for p in stability_framework.flip_probability.values()])
        return (
            stability_framework.fitted_ler1,
            stability_framework.fitted_ler1_stderr,
            stability_framework.fitted_a1,
            stability_framework.fitted_a1_stderr,
            stability_framework.fitted_ler2,
            stability_framework.fitted_ler2_stderr,
            stability_framework.fitted_a2,
            stability_framework.fitted_a2_stderr,
            np.array(stability_framework.error_probability),
            np.array(stability_framework.error_probability_stderr),
            np.array(stability_framework.fitted_error_probability),
            np.array(stability_framework.fitted_error_probability_err),
            stability_framework.fit_result.aic,  # type: ignore[union-attr]
            flip_prob,
            stability_framework.relevant_index_for_error_rate,
            np.array(number_of_shots),
            stability_framework.detection_probability,
        )

    all_arrays = xr.apply_ufunc(
        _get_fits,
        ancilla_dataset,
        data_qubit_dataset,
        xr.DataArray(list(decoders), dims="decoder", coords={"decoder": list(decoders)}),
        input_core_dims=[
            [f"{layout_id}_ancilla", "ragged_cycle", "repetitions"],
            [f"{layout_id}_data", "cycle_count", "repetitions"],
            [],
        ],
        output_core_dims=[
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [cycle_da.name],
            [cycle_da.name],
            [cycle_da.name],
            [cycle_da.name],
            [],
            ["basis", "cycle_index"],
            [],
            [cycle_da.name],
            [
                f"{layout_id}_ancilla",
                "cycle_index",
            ],
        ],
        vectorize=True,
    )

    error_rate_1_da = annotate(all_arrays[0], "fitted_rate_1", prefix=layout_id)
    error_rate_1_stderr_da = annotate(all_arrays[1], "fitted_rate_1_stderr", prefix=layout_id)
    a1_da = annotate(all_arrays[2], "fitted_A1", prefix=layout_id)
    a1_stderr_da = annotate(all_arrays[3], "fitted_A1_stderr", prefix=layout_id)
    error_rate_2_da = annotate(all_arrays[4], "fitted_rate_2", prefix=layout_id)
    error_rate_2_stderr_da = annotate(all_arrays[5], "fitted_rate_2_stderr", prefix=layout_id)
    a2_da = annotate(all_arrays[6], "fitted_A2", prefix=layout_id)
    a2_stderr_da = annotate(all_arrays[7], "fitted_A2_stderr", prefix=layout_id)

    error_probability_da = annotate(all_arrays[8], "error_probability", prefix=layout_id)
    error_probability_stderr_da = annotate(all_arrays[9], "error_probability_stderr", prefix=layout_id)
    fidelity_da = annotate(1 - 2 * error_probability_da, "fidelity", prefix=layout_id)
    fidelity_stderr_da = annotate(2 * error_probability_stderr_da, "fidelity_stderr", prefix=layout_id)

    fitted_probability_da = annotate(all_arrays[10], "fitted_error_probability", prefix=layout_id)
    fitted_probability_err_da = annotate(all_arrays[11], "fitted_error_probability_err", prefix=layout_id)

    aic_da = annotate(all_arrays[12], "fit_aic", prefix=layout_id)

    flip_probability_da = annotate(
        all_arrays[13].isel(decoder=0, drop=True), "flip_probability", prefix=layout_id
    ).assign_coords({"basis": np.array(stability_framework.surface_framework.basis)})
    index_for_error_rate_da = annotate(all_arrays[14], "relevant_index_for_error_rate", prefix=layout_id)
    number_of_shots_da = annotate(all_arrays[15].isel(decoder=0, drop=True), "number_of_shots", prefix=layout_id)
    detection_probability_da = annotate(
        all_arrays[16].isel(decoder=0, drop=True), "detection_probability", prefix=layout_id
    )

    analyze_result.add_arrays(
        error_rate_1_da,
        error_rate_1_stderr_da,
        a1_da,
        a1_stderr_da,
        error_rate_2_da,
        error_rate_2_stderr_da,
        a2_da,
        a2_stderr_da,
        error_probability_da,
        error_probability_stderr_da,
        fidelity_da,
        fidelity_stderr_da,
        fitted_probability_da,
        fitted_probability_err_da,
        aic_da,
        flip_probability_da,
        index_for_error_rate_da,
        number_of_shots_da,
        detection_probability_da,
    )

    return (
        error_rate_1_da,
        error_rate_1_stderr_da,
        a1_da,
        a1_stderr_da,
        error_rate_2_da,
        error_rate_2_stderr_da,
        a2_da,
        a2_stderr_da,
    )


def _fix_data_color(data_color: xr.Dataset, data_qubits: Sequence[str]) -> xr.Dataset:
    """Attempt to fix the data color if it is broken by running in sequential mode and ragged datasets.

    Check if any of the data qubits have "cycle_count" dimension as ragged. If yes, attempt to unrag it. If there is
    more coordinates in the index other than "cycle_count" and "trigger_index", this means an extra hard sweep
    has been added and that is not supported.

    Args:
        data_color: Current data color.
        data_qubits: Data qubits.

    Returns:
        Fixed data color or raises an error if it is impossible to fix.

    """
    ragged = []
    all_non_ragged = True
    for qb in data_qubits:
        if f"{qb}::{CYCLE_COUNT.name}" in data_color:
            all_non_ragged = False
            ragged.append(qb)

    if all_non_ragged:
        return data_color

    # TODO This check has to be lifted to allow extra hard sweeps.
    for qb in ragged:
        if len(data_color[f"{qb}_{RAGGED_DATA_INDEX.name}"].coords) != 3:
            raise ValueError("Hard sweeps in this experiment are not supported in the analysis.")

    cycle_count_vals = data_color[f"{ragged[0]}::{CYCLE_COUNT.name}"].values
    coords_to_drop = []
    main_coords = []
    for qb in ragged:
        main_coords.append(f"{qb}_{RAGGED_DATA_INDEX.name}")
        coords_to_drop.append(f"{qb}_{RAGGED_DATA_INDEX.name}")
        coords_to_drop.append(f"{qb}::{TRIGGER_INDEX.name}")
        coords_to_drop.append(f"{qb}::{CYCLE_COUNT.name}")

    if CYCLE_COUNT.name not in data_color:
        data_color = data_color.assign_coords({CYCLE_COUNT.name: cycle_count_vals})

    return data_color.drop_vars(coords_to_drop).rename(dict.fromkeys(main_coords, CYCLE_COUNT.name))


def prepare_surface_code_analysis(
    group: Sequence[str],
    analyze_result: AnalyzeResult,
    data_color: xr.Dataset,
    chip_topology: ChipTopology,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
    post_select_leakage: bool = False,
) -> tuple[
    str,
    CircuitLayout,
    dict[str, str],
    NoiseModel,
    SurfaceFramework,
    SurfaceCodeAnalysisFramework,
    xr.DataArray,
    xr.DataArray,
]:
    """Prepare for the analysis of memory or stability experiment.

    Extract the layout information, create the analysis framework and gather the readout per qubit.

    Args:
        group: Sequence of qubits mappable to the layout graph.
        analyze_result: Partial analyze result.
        data_color: Slice of the dataset corresponding to just this layout.
        chip_topology: Full topology of the chip.
        error_metrics: Optionally, custom error metrics overwriting noise model fetched from device. Exclusive
            with ``noise_model`` argument.
        noise_model: Optionally, custom noise model. Exclusive with ``error_metrics`` argument. If neither is
            given, the noise model is built from the calibration in the setting tree attached to the experimental run.
            A built noise model idles with ``t2_echo_time`` if the run set ``dynamical_decoupling``.
        post_select_leakage: Whether the analysis post-selects on leakage, which needs a run with ``detect_leakage``.

    Returns:
        Layout ID in the format {ancilla_0}__{data_0}__{data_1}, circuit layout, layout map from framework qubit label
        (``A_<i>`` or ``D_<i>``) to physical qubit name, noise model, surface framework, analysis framework, and the
        ancilla and data qubit readout data arrays (see :func:`_readout`).

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or if ``post_select_leakage`` is set
            for a run without ``detect_leakage``.

    """
    run_definition = analyze_result.run_result.run_definition
    settings = run_definition.sweep_definition.settings
    detect_leakage = get_run_option(run_definition.options, DETECT_LEAKAGE.name)
    if post_select_leakage and not detect_leakage:
        raise ValueError("Leakage post-selection needs the F-state readout, from a run with detect_leakage.")
    components = list(group)

    if detect_leakage:
        data_color = add_f_states(group, analyze_result.run_result)

    framework = get_surface_framework_for_run(run_definition)
    layout_map = get_layout_map(components, framework)  # regenerate layout for parallel analysis
    layout_id = "__".join([layout_map["A_0"], layout_map["D_0"], layout_map["D_1"]])

    layout = CircuitLayout.from_component_names(component_names=components)
    if error_metrics is None and noise_model is None:
        error_metrics = ErrorMetrics.from_settings(settings=settings, layout=layout, chip_topology=chip_topology)
    use_t2_echo = get_run_option(run_definition.options, DYNAMICAL_DECOUPLING.name, False)
    noise_model = resolve_noise_model(
        error_metrics, noise_model, partial(generate_noise_model, use_t2_echo_for_idling=use_t2_echo)
    )

    analysis_framework = SurfaceCodeAnalysisFramework.for_surface_framework(framework)

    ancilla_qubits = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]
    ancilla = xr.DataArray(
        np.array(ancilla_qubits),
        dims=[f"{layout_id}_ancilla"],
        name=f"{layout_id}_ancilla",
    )
    data = xr.DataArray(np.array(data_qubits), dims=[f"{layout_id}_data"], name=f"{layout_id}_data")
    analyze_result.add_arrays(ancilla, data)

    data_color = _fix_data_color(data_color, data_qubits)

    ancilla_cycle_count = data_color[f"{ancilla_qubits[0]}::{CYCLE_COUNT.name}"].values

    coords_assignment = {
        "ragged_cycle": (
            "ragged_cycle",
            MultiIndex.from_arrays(
                [ancilla_cycle_count, np.arange(len(ancilla_cycle_count))],
                names=("ancilla_cycle_count", TRIGGER_INDEX.name),
            ),
        )
    }

    ancilla_dataset = xr.concat(
        [
            _readout(data_color, qubit, post_select_leakage)
            .drop_vars(
                [
                    f"{qubit}_{RAGGED_DATA_INDEX.name}",
                    f"{qubit}::cycle_count",
                    f"{qubit}::{TRIGGER_INDEX.name}",
                ]
            )
            .rename(
                {
                    f"{qubit}_{RAGGED_DATA_INDEX.name}": "ragged_cycle",
                }
            )
            .assign_coords(coords_assignment)
            for qubit in ancilla_qubits
        ],
        ancilla,
    )
    data_qubit_dataset = xr.concat([_readout(data_color, qubit, post_select_leakage) for qubit in data_qubits], data)

    return (
        layout_id,
        layout,
        layout_map,
        noise_model,
        framework,
        analysis_framework,
        ancilla_dataset,
        data_qubit_dataset,
    )


def analyze_exa_logical_memory(  # noqa: PLR0913
    group: Sequence[str],
    run_result: RunResult,
    data_color: xr.Dataset,
    chip_topology: ChipTopology,
    decoders: Sequence[str | DecoderType] = (DecoderType.PYMATCHING,),
    custom_decoders: dict[str, Decoder] | None = None,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
    post_select_leakage: bool = False,
) -> AnalyzeResult:
    """Analyze surface code logical memory experiment.

    ``error_metrics`` and ``noise_model`` are indexed by the qubits of one layout, and apply to every analyzed
    layout. For a run over several layouts, analyze one layout at a time, with the ``components`` argument of
    ``analyze``.

    Args:
        group: Sequence of qubits mappable to the layout graph.
        run_result: The exa run result containing the full dataset and run data.
        data_color: Slice of the dataset corresponding to just this layout.
        chip_topology: Full topology of the chip.
        decoders: Sequence of decoder name strings or :class:`~iqm.qecs.decoders.DecoderType` enum members, at least
            one. Names are resolved against ``custom_decoders`` first, then against built-in decoders. Each decoder is
            used for decoding and the results are stacked along a ``"decoder"`` dimension in the resulting dataset.
            Observations are only added for a single decoder, as they are ambiguous otherwise.
        custom_decoders: Optional dict mapping decoder name to :class:`~iqm.qecs.decoders.Decoder` instances
            providing custom decoder implementations.
        error_metrics: Optionally, custom error metrics, to build the decoding noise model from.
            Exclusive with ``noise_model`` argument. If neither is given, the noise model is built from the calibration
            in the setting tree attached to the experimental run.
        noise_model: Optionally, custom noise model to decode with. Exclusive with ``error_metrics`` argument.
        post_select_leakage: Whether to leave out every shot in which any qubit read the F state from the decoding.
            Observations then end with ``:post_selected=leakage``.

    Returns:
        Data object for the result of the analysis.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or if ``post_select_leakage`` is set
            for a run without ``detect_leakage``.

    """
    if not decoders:
        raise ValueError("The surface code analysis needs at least one decoder.")
    distance = run_result.run_definition.options[CODE_DISTANCE.name]
    n_cycles = run_result.run_definition.options[CYCLE_COUNT.name]
    initial_state = run_result.run_definition.options[INITIAL_STATE.name]
    analyze_result = AnalyzeResult(run_result=run_result, observations=[])

    (
        layout_id,
        layout,
        layout_map,
        noise_model,
        framework,
        memory_framework,
        ancilla_dataset,
        data_qubit_dataset,
    ) = prepare_surface_code_analysis(
        group,
        analyze_result,
        data_color,
        chip_topology,
        error_metrics=error_metrics,
        noise_model=noise_model,
        post_select_leakage=post_select_leakage,
    )
    resolved_decoders = get_decoder_instances(decoders, custom_decoders)
    drop_stale_decoder_arrays(analyze_result.dataset, list(resolved_decoders))

    error_rate, error_rate_stderr = get_logical_error_rate_memory(
        analyze_result,
        ancilla_dataset,
        data_qubit_dataset,
        memory_framework,  # type: ignore[arg-type]
        layout_id,
        layout,
        noise_model,
        resolved_decoders,
    )

    components = list(group)
    ancilla_qubits = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]

    post_selection_tag = POST_SELECTION_TAG if post_select_leakage else ""
    if error_rate.dims == ("decoder",):
        if error_rate.sizes["decoder"] == 1:
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code_memory.{layout_id}.logical_error_rate:d={distance}:n={n_cycles}:state={initial_state}{post_selection_tag}",
                value=error_rate.item(),
                unit="",
                uncertainty=error_rate_stderr.item(),
                validation_rules=[RangeValidationRule(0, 0.5)],
            )

        analyze_result.plots[f"{layout_id} Detection probability"] = PlotDefinition(
            function=_plot_exa_surface_code_detection,
            default_kwargs={
                "layout_id": layout_id,
                "framework": framework,
                "layout_map": layout_map,
            },
        )

        analyze_result.plots[f"{layout_id} Correlation matrix"] = PlotDefinition(
            function=_plot_exa_surface_code_correlations,
            default_kwargs={
                "layout_id": layout_id,
                "circuit": memory_framework.stim_circuits[memory_framework.cycles[-1]],
                "layout_map": layout_map,
            },
        )

        for decoder in resolved_decoders:
            analyze_result.plots[f"{layout_id} Logical error rate {decoder}"] = PlotDefinition(
                function=_plot_exa_surface_code_logical_error_rate,
                default_kwargs={"layout_id": layout_id, "decoder": str(decoder)},
            )

    analyze_result.plots[f"{layout_id} Code on QPU"] = PlotDefinition(
        exa_plot_code_on_qpu, get_code_on_qpu_kwargs(framework, layout_map)
    )

    if get_run_option(run_result.run_definition.options, DETECT_LEAKAGE.name):
        analyze_memory_leakage(
            run_result, ancilla_qubits, data_qubits, n_cycles, analyze_result, layout_id, post_select_leakage
        )

    return analyze_result


def analyze_exa_logical_stability(  # noqa: PLR0913
    group: Sequence[str],
    run_result: RunResult,
    data_color: xr.Dataset,
    chip_topology: ChipTopology,
    decoders: Sequence[str | DecoderType] = (DecoderType.PYMATCHING,),
    custom_decoders: dict[str, Decoder] | None = None,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
    post_select_leakage: bool = False,
) -> AnalyzeResult:
    """Analyze surface code logical stability experiment.

    ``error_metrics`` and ``noise_model`` are indexed by the qubits of one layout, and apply to every analyzed
    layout. For a run over several layouts, analyze one layout at a time, with the ``components`` argument of
    ``analyze``.

    Args:
        group: Sequence of qubits mappable to the layout graph.
        run_result: The exa run result containing the full dataset and run data.
        data_color: Slice of the dataset corresponding to just this layout.
        chip_topology: Full topology of the chip.
        decoders: Sequence of decoder name strings or :class:`~iqm.qecs.decoders.DecoderType` enum members, at least
            one. Names are resolved against ``custom_decoders`` first, then against built-in decoders. Each decoder is
            used for decoding and the results are stacked along a ``"decoder"`` dimension in the resulting dataset.
            Observations are only added for a single decoder, as they are ambiguous otherwise.
        custom_decoders: Optional dict mapping decoder name to :class:`~iqm.qecs.decoders.Decoder` instances
            providing custom decoder implementations.
        error_metrics: Optionally, error metrics prepared by hand, to build the decoding noise model from.
            Exclusive with ``noise_model``. If neither is given, the noise model is built from the calibration in the
            setting tree attached to the experimental run.
        noise_model: Optionally, noise model prepared by hand to decode with. Exclusive with ``error_metrics``.
        post_select_leakage: Whether to leave out every shot in which any qubit read the F state from the decoding.
            Observations then end with ``:post_selected=leakage``.

    Returns:
        Data object for the result of the analysis.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or if ``post_select_leakage`` is set
            for a run without ``detect_leakage``.

    """
    if not decoders:
        raise ValueError("The surface code analysis needs at least one decoder.")
    distance = run_result.run_definition.options[CODE_DISTANCE.name]
    n_cycles = run_result.run_definition.options[CYCLE_COUNT.name]
    initial_state = run_result.run_definition.options[INITIAL_STATE.name]
    analyze_result = AnalyzeResult(run_result=run_result, observations=[])
    (
        layout_id,
        layout,
        layout_map,
        noise_model,
        framework,
        stability_framework,
        ancilla_dataset,
        data_qubit_dataset,
    ) = prepare_surface_code_analysis(
        group,
        analyze_result,
        data_color,
        chip_topology,
        error_metrics=error_metrics,
        noise_model=noise_model,
        post_select_leakage=post_select_leakage,
    )
    resolved_decoders = get_decoder_instances(decoders, custom_decoders)
    drop_stale_decoder_arrays(analyze_result.dataset, list(resolved_decoders))

    (
        suppression_rate_1,
        suppression_rate_1_stderr,
        a1,
        a1_stderr,
        suppression_rate_2,
        suppression_rate_2_stderr,
        a2,
        a2_stderr,
    ) = get_suppression_rate_stability(
        analyze_result,
        ancilla_dataset,
        data_qubit_dataset,
        stability_framework,  # type: ignore[arg-type]
        layout_id,
        layout,
        noise_model,
        resolved_decoders,
    )

    components = list(group)
    ancilla_qubits = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]

    post_selection_tag = POST_SELECTION_TAG if post_select_leakage else ""
    if suppression_rate_1.dims == ("decoder",):
        if suppression_rate_1.sizes["decoder"] == 1:
            exp_name = framework.experiment.value
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code_{exp_name}.{layout_id}.suppression_rate_1:d={distance}:n={n_cycles}:state={initial_state}{post_selection_tag}",
                value=suppression_rate_1.item(),
                unit="",
                uncertainty=suppression_rate_1_stderr.item(),
                validation_rules=[RangeValidationRule(0, 10)],
            )
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code_{exp_name}.{layout_id}.A1:d={distance}:n={n_cycles}:state={initial_state}{post_selection_tag}",
                value=a1.item(),
                unit="",
                uncertainty=a1_stderr.item(),
                validation_rules=[RangeValidationRule(0, 1)],
            )
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code_{exp_name}.{layout_id}.suppression_rate_2:d={distance}:n={n_cycles}:state={initial_state}{post_selection_tag}",
                value=suppression_rate_2.item(),
                unit="",
                uncertainty=suppression_rate_2_stderr.item(),
                validation_rules=[RangeValidationRule(0, 10)],
            )
            analyze_result.add_observation(
                dut_field=f"metrics.surface_code_{exp_name}.{layout_id}.A2:d={distance}:n={n_cycles}:state={initial_state}{post_selection_tag}",
                value=a2.item(),
                unit="",
                uncertainty=a2_stderr.item(),
                validation_rules=[RangeValidationRule(0, 1)],
            )

        analyze_result.plots[f"{layout_id}_detection_probability"] = PlotDefinition(
            function=_plot_exa_surface_code_detection,
            default_kwargs={
                "layout_id": layout_id,
                "framework": framework,
                "layout_map": layout_map,
            },
        )

        analyze_result.plots[f"{layout_id}_flip_probability"] = PlotDefinition(
            function=_plot_exa_surface_code_stability_flip_probability,
            default_kwargs={"layout_id": layout_id},
        )

        for decoder in resolved_decoders:
            analyze_result.plots[f"{layout_id}_suppression_rate_{decoder}"] = PlotDefinition(
                function=_plot_exa_surface_code_suppression_rate_stability,
                default_kwargs={"layout_id": layout_id, "decoder": str(decoder)},
            )

    analyze_result.plots[f"{layout_id}_code_on_qpu"] = PlotDefinition(
        exa_plot_code_on_qpu, get_code_on_qpu_kwargs(framework, layout_map)
    )

    if get_run_option(run_result.run_definition.options, DETECT_LEAKAGE.name):
        analyze_memory_leakage(
            run_result, ancilla_qubits, data_qubits, n_cycles, analyze_result, layout_id, post_select_leakage
        )

    return analyze_result


def get_code_on_qpu_kwargs(framework: SurfaceFramework, layout_map: dict[str, str]) -> dict[str, Any]:
    """Arguments of :func:`.plot_code_on_qpu` for a surface code layout.

    Args:
        framework: Surface code framework.
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.

    Returns:
        Keyword arguments ``data_qubits``, ``ancilla_qubits``, ``qubit_pairs`` and ``label``.

    """
    graph, _ = framework.get_connection_graph()
    return {
        "data_qubits": [layout_map[f"D_{i}"] for i in framework.data_index_to_coords],
        "ancilla_qubits": [layout_map[f"A_{i}"] for i in framework.syndrome_index_to_coords],
        "qubit_pairs": [(layout_map[u], layout_map[v]) for u, v in graph.edges()],
        "label": (
            f"Surface code {framework.experiment.value}, d={framework.distance}, "
            f"initial state $|{framework.initial_state}\\rangle$"
        ),
    }


@wrap_mpl_plot
def _plot_exa_surface_code_detection(
    run_result: RunResult,
    framework: SurfaceFramework,
    layout_map: dict[str, str],
    layout_id: str,
) -> Figure:
    """Plot surface code detection probability results.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        framework: Instance of the surface code framework.
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.

    Returns:
        Matplotlib figure.

    """
    options = run_result.run_definition.options or {}
    initial_state = options[INITIAL_STATE.name]
    detection = run_result.dataset[f"{layout_id}_detection_probability"].values
    title = (
        f"{run_result.run_definition.experiment_label} Initial State |{initial_state}$_L\\rangle$; "
        f" Layout {locus_str_to_locus(layout_id)}; "
        f"{str(run_result.run_definition.run_id)}"
    )
    return plot_detection_probabilities(framework, detection_probability=detection, layout_map=layout_map, title=title)


@wrap_mpl_plot
def _plot_exa_surface_code_correlations(
    run_result: RunResult,
    circuit: stim.Circuit,
    layout_id: str,
    layout_map: dict[str, str],
    node_ordering: Literal["space-first", "time-first"] = "time-first",
    **kwargs: Any,
) -> Figure:
    """Plot surface code correlation matrix.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        circuit: Stim circuit of the experiment, defining the detectors.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.
        node_ordering: Plot correlation matrix in 'time-first' or 'space-first' ordering.

    Returns:
        Matplotlib figure.

    """
    options = run_result.run_definition.options or {}
    initial_state = options[INITIAL_STATE.name]
    corr_mat = run_result.dataset[f"{layout_id}_correlation_matrix"].values
    num_ancillas = len(run_result.dataset.coords[f"{layout_id}_ancilla"])
    fig = plot_detector_correlations(
        circuit,
        corr_mat,
        node_ordering=node_ordering,
        qubit_names=get_ancilla_labels(num_ancillas, layout_map),
        **kwargs,
    )
    fig.suptitle(
        f"{run_result.run_definition.experiment_label} Initial State |{initial_state}$_L\\rangle$,"
        f" Layout {locus_str_to_locus(layout_id)}; "
        f"{str(run_result.run_definition.run_id)}"
    )
    plt.tight_layout()
    return fig


@wrap_mpl_plot
def _plot_exa_surface_code_ancilla_leakage(
    run_result: RunResult,
    components: list[str],
    framework: SurfaceFramework,
    layout_id: str,
) -> Figure:
    """Plot surface code leakage post selection results.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        components: Ancilla qubits followed by data qubits.
        framework: Instance of the surface code framework to be used for plotting.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.

    Returns:
        Matplotlib figure.

    """
    options = run_result.run_definition.options or {}
    initial_state = options[INITIAL_STATE.name]
    repetitions = run_result.dataset.sizes["repetitions"]
    ancilla_qubits = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]

    ancilla_leakage: np.ndarray[Any, np.dtype[np.float64]] = run_result.dataset[f"{layout_id}_ancilla_leakage"].values
    data_qubit_leakage: np.ndarray[Any, np.dtype[np.float64]] = run_result.dataset[f"{layout_id}_data_leakage"].values
    fit_ancilla_leakage: np.ndarray[Any, np.dtype[np.float64]] = run_result.dataset[
        f"{layout_id}_leakage_probability_fit"
    ].values
    survival_rate: np.ndarray = run_result.dataset[f"{layout_id}_survival_rate"].values

    fig = plot_leakage(
        framework,
        repetitions,
        ancilla_leakage,
        data_qubit_leakage,
        fit_ancilla_leakage,
        survival_rate,
        ancilla_qubits,
        data_qubits,
    )
    fig.suptitle(
        "Leakage summary \n"
        f"{run_result.run_definition.experiment_label} Initial State |{initial_state}$_L\\rangle$;"
        f" {str(run_result.run_definition.run_id)}"
    )

    return fig


@wrap_mpl_plot
def _plot_exa_surface_code_logical_error_rate(
    run_result: RunResult,
    layout_id: str,
    decoder: str,
) -> Figure:
    """Plot surface code logical error rate.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        decoder: Name of the decoder to plot the results of.

    Returns:
        Matplotlib figure.

    """
    dataset = run_result.dataset.sel(decoder=decoder)
    options = run_result.run_definition.options or {}
    initial_state = options[INITIAL_STATE.name]

    fig = plot_logical_memory_result(
        dataset.cycle_count.values,
        dataset[f"{layout_id}_fitted_simple_ler"].item(),
        dataset[f"{layout_id}_error_probability"].values.tolist(),
        dataset[f"{layout_id}_error_probability_stderr"].values.tolist(),
        dataset[f"{layout_id}_fitted_error_probability"].values,
        dataset[f"{layout_id}_fitted_simple_error_probability"].values,
        dataset[f"{layout_id}_fit_params"].values.tolist(),
        dataset[f"{layout_id}_experimental_ler"].values.tolist(),
        dataset[f"{layout_id}_experimental_ler_stderr"].values.tolist(),
        dataset[f"{layout_id}_fitted_ler"].values.tolist(),
        dataset[f"{layout_id}_relevant_index_for_error_rate"].item(),
    )
    suptext = fig._suptitle.get_text()  # type: ignore[attr-defined]
    fig.suptitle(
        f"{suptext} \n {run_result.run_definition.experiment_label} "
        f"Initial State |{initial_state}$_L\\rangle$,"
        f" Layout {locus_str_to_locus(layout_id)}; Decoder {decoder};"
        f" {str(run_result.run_definition.run_id)}"
    )
    plt.tight_layout()
    return fig


@wrap_mpl_plot
def _plot_exa_surface_code_stability_flip_probability(
    run_result: RunResult,
    layout_id: str,
) -> Figure:
    """Plot surface code stabilizer product flip for stability experiment.

    Plots the product of all stabilizers of the same kind evolving over the number of cycles.
    One of these product is a global invariant = 1, so flipping signalizes a measurement error.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.

    Returns:
        Matplotlib figure.

    """
    dataset = run_result.dataset
    options = run_result.run_definition.options or {}
    initial_state = options[INITIAL_STATE.name]
    flip_probability_da = dataset[f"{layout_id}_flip_probability"]
    flip_probability = {str(b): flip_probability_da.sel(basis=b)[1:].values for b in flip_probability_da.basis.values}

    fig = plot_stabilizer_product(flip_probability)
    fig.suptitle(
        f"Flip Probability \n {run_result.run_definition.experiment_label} "
        f"Initial State |{initial_state}$_L\\rangle$; {str(run_result.run_definition.run_id)}"
    )
    plt.tight_layout()
    return fig


@wrap_mpl_plot
def _plot_exa_surface_code_suppression_rate_stability(
    run_result: RunResult,
    layout_id: str,
    decoder: str,
) -> Figure:
    """Plot surface code logical suppression rate per cycle for stability experiment.

    Plot the logical error per cycle with a fit parametrized by the suppression rate.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        decoder: Name of the decoder to plot the results of.

    Returns:
        Matplotlib figure.

    """
    dataset = run_result.dataset.sel(decoder=decoder)
    options = run_result.run_definition.options or {}
    initial_state = options[INITIAL_STATE.name]

    fig = plot_stability_result(
        dataset.cycle_count.values,
        dataset[f"{layout_id}_error_probability"].values.tolist(),
        dataset[f"{layout_id}_error_probability_stderr"].values.tolist(),
        dataset[f"{layout_id}_fitted_rate_1"].item(),
        dataset[f"{layout_id}_fitted_rate_1_stderr"].item(),
        dataset[f"{layout_id}_fitted_A1"].item(),
        dataset[f"{layout_id}_fitted_A1_stderr"].item(),
        dataset[f"{layout_id}_fitted_rate_2"].item(),
        dataset[f"{layout_id}_fitted_rate_2_stderr"].item(),
        dataset[f"{layout_id}_fitted_A2"].item(),
        dataset[f"{layout_id}_fitted_A2_stderr"].item(),
        dataset[f"{layout_id}_fitted_error_probability"].values,
        dataset[f"{layout_id}_fitted_error_probability_err"].values,
    )
    suptext = fig._suptitle.get_text()  # type: ignore[attr-defined]
    fig.suptitle(
        f"{suptext} \n {run_result.run_definition.experiment_label} "
        f"Initial State |{initial_state}$_L\\rangle$,"
        f" Layout {locus_str_to_locus(layout_id)}; Decoder {decoder};"
        f" {str(run_result.run_definition.run_id)}"
    )
    plt.tight_layout()
    return fig


def create_meta(run_result: RunResult, logical_error_rate: float) -> dict[str, Any]:
    """Construct a metadata from all relevant runtime details.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        logical_error_rate: Logical error rate.

    Returns:
        A dictionary containing metadata.

    """
    run_definition = run_result.run_definition
    meta_data = {
        "circuit_type": "exa",
        "layout_map": run_definition.additional_run_properties["layout_map"],
        "run_id": str(run_definition.run_id),
        "max cycle count": run_definition.options[CYCLE_COUNT.name],
        "num_of_shots": run_result.dataset.sizes["repetitions"],
        "distance": run_definition.options[CODE_DISTANCE.name],
        "reset": run_definition.options[RESET_ANCILLA.name],
        "initial_state": run_definition.options[INITIAL_STATE.name],
        "Leakage detection": get_run_option(run_definition.options, DETECT_LEAKAGE.name),
        "cz_layers": run_definition.additional_run_properties["cz_layers"],
        "stabilizer_string": run_definition.additional_run_properties["stabilizer_string"],
        "data_qubit_connections": run_definition.additional_run_properties["data_qubit_connections"],
        "logical_error_rate": logical_error_rate,
    }

    return meta_data


def add_layout_additional_run_properties(run_definition: RunDefinition) -> None:
    """Add additional run properties to the run results.

    Args:
        run_definition: Exa run definition.

    """
    properties = run_definition.additional_run_properties or {}
    framework = get_surface_framework_for_run(run_definition)
    components = properties["components"]
    layout_map = get_layout_map(components[0][0], framework)

    properties["layout_map"] = layout_map

    cz_layers = get_cz_layers(
        components[0][0],
        framework,
    )
    properties["cz_layers"] = cz_layers
    data_connection = get_ancilla_to_data_qubit_connection(layout_map, framework)
    properties["data_qubit_connections"] = data_connection

    properties["stabilizer_string"] = framework.get_ancilla_to_stabilizer_map()


def get_layout_map(components: list[str], framework: SurfaceFramework) -> dict[str, str]:
    """Get the map from framework qubit label to physical qubit.

    Args:
        components: Component name.
        framework: Surface code framework.

    Returns:
        Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.

    """
    _, positions = framework.get_connection_graph()
    return dict(zip(positions, components))


def get_cz_layers(components: list[str], framework: SurfaceFramework) -> dict[str, dict[str, list[list[str]]]]:
    """Get qubit pairs for parallel CZ execution.

    Args:
        components: Component name.
        framework: Surface code framework.

    Returns:
        A dictionary containing layer name and corresponding CZ gate pairs and idling qubit pairs.

    """
    cz_index = framework.cz_generation_func()
    ancilla = components[: framework.number_ancilla()]
    data = components[framework.number_ancilla() :]
    run_layers: dict = {}

    for idx, indices in enumerate(cz_index):
        cz_pairs = []
        idle_component = set(components)
        for ancilla_index, data_index in indices:
            sorted_pair = sorted([ancilla[ancilla_index], data[data_index]], key=natural_keys)
            cz_pairs.append(list(sorted_pair))
            idle_component.difference_update(set(sorted_pair))
        run_layers[f"layer_{idx + 1}"] = {"cz_pairs": cz_pairs}
        run_layers[f"layer_{idx + 1}"]["idle_qubits"] = list(idle_component)

    return run_layers


def get_ancilla_to_data_qubit_connection(
    layout_map: dict[str, str],
    framework: SurfaceFramework,
) -> dict[str, list[str]]:
    """Get connected data qubits for all ancilla qubits.

    Args:
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.
        framework: Surface code framework.

    Returns:
        A dictionary containing ancilla names and connected data qubits.

    """
    framework_indexed_ancilla_connections = framework.data_connection
    ancilla_connections = {}

    for ancilla_index, data_index_list in framework_indexed_ancilla_connections.items():
        ancilla_connections[layout_map[f"A_{ancilla_index}"]] = [
            layout_map[f"D_{data_index}"] for data_index in data_index_list
        ]

    return ancilla_connections


def convert_logical_memory_iq_data(
    run_result: RunResult,
) -> tuple[
    dict[int, list],
    dict[int, list],
    dict[int, list],
    dict[int, list],
]:
    """Convert logical memory data to qiskit output standard.

    Args:
        run_result: The exa run result containing the full dataset and run data.

    Returns:
        Tuple of (ancilla_iq, ancilla_states, data_iq, data_states), where ``ancilla_iq`` and ``data_iq`` hold
        the IQ data and ``ancilla_states`` and ``data_states`` the classified data.

    """
    dataset = run_result.dataset
    settings = run_result.run_definition.sweep_definition.settings
    distance = settings.characterization.circuit[CODE_DISTANCE.name].value
    initial_state = settings.characterization.circuit[INITIAL_STATE.name].value
    experiment_type = settings.characterization.circuit[EXPERIMENT_TYPE.name].value
    framework = SurfaceFramework(distance=distance, initial_state=initial_state, experiment=experiment_type)
    components = run_result.run_definition.additional_run_properties["components"].copy()
    cycle_count = settings.characterization.circuit[CYCLE_COUNT.name].value
    ragged_sweep = np.linspace(2, cycle_count, cycle_count - 1).astype(int)

    ancilla_qubits = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]
    ragged_data_index = dataset[ancilla_qubits[0] + "_ragged_data_index"].values

    ancilla_state_dataset = [dataset[qubit + "_state"].values for qubit in ancilla_qubits]
    ancilla_iq_dataset = [dataset[qubit + "_readout_single_shot"].values for qubit in ancilla_qubits]
    data_state_dataset = [dataset[qubit + "_state"].values for qubit in data_qubits]
    data_iq_dataset = [dataset[qubit + "_readout_single_shot"].values for qubit in data_qubits]

    ancilla_iq: dict = {index: [] for index in ragged_sweep}
    ancilla_states: dict = {index: [] for index in ragged_sweep}
    data_iq: dict = {index: [] for index in ragged_sweep}
    data_states: dict = {index: [] for index in ragged_sweep}

    for cycle_key, ragged_index in ragged_data_index:
        ancilla_iq[cycle_key].append(np.array([data[ragged_index] for data in ancilla_iq_dataset]))
        ancilla_states[cycle_key].append(np.array([data[ragged_index] for data in ancilla_state_dataset]))

    for index, cycle_key in enumerate(ancilla_iq.keys()):
        data_iq[cycle_key] = np.array([data[index] for data in data_iq_dataset])
        data_states[cycle_key] = np.array([data[index] for data in data_state_dataset])

        ancilla_iq[cycle_key] = np.transpose(
            ancilla_iq[cycle_key], (2, 0, 1)
        )  # agreed format [repetition,  cycle index, qubit]
        ancilla_states[cycle_key] = np.transpose(
            ancilla_states[cycle_key], (2, 0, 1)
        )  # agreed format [repetition,  cycle index, qubit]

        data_iq[cycle_key] = np.transpose(data_iq[cycle_key])  # agreed format [repetition, qubit]
        data_states[cycle_key] = np.transpose(data_states[cycle_key])  # agreed format [repetition, qubit]

    return ancilla_iq, ancilla_states, data_iq, data_states


def analyze_memory_leakage(
    run_result: RunResult,
    ancilla_qubits: list[str],
    data_qubits: list[str],
    n_cycles: int,
    analyze_result: AnalyzeResult,
    layout_id: str,
    post_select_leakage: bool = False,
) -> None:
    """Analyze and plot the leakage of every qubit per QEC cycle.

    Fit the leakage probability with ``a * (1 - exp(-x * b)) + offset``, where ``x`` is the cycle index, and save the
    observations ``initial_leakage_rate`` (``a * b``) and ``leakage_saturation`` (``a``).

    Args:
        run_result: The exa run result containing the full dataset and run data.
        ancilla_qubits: Ancilla qubits list.
        data_qubits: Data qubits list.
        n_cycles: Max number of QEC cycles.
        analyze_result:  Full result.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        post_select_leakage: Whether the analysis post-selected on leakage, which adds the survival rate panel.

    """
    distance = run_result.run_definition.options[CODE_DISTANCE.name]

    for qb in ancilla_qubits + data_qubits:
        if qb in ancilla_qubits:
            leakage = _ancilla_leakage_per_cycle(run_result.dataset, qb)
            cycles = leakage[f"{qb}::cycle"]
        else:
            leakage = run_result.dataset[f"{qb}_uncorrected_f_state_probability"]
            cycles = run_result.dataset[CYCLE_COUNT.name]

        initial_leakage_rate, leakage_saturation = add_leakage_fit(analyze_result, leakage, cycles, qb)

        analyze_result.add_observation(
            dut_field=f"metrics.surface_code.{qb}.{layout_id}.initial_leakage_rate:d={distance}:n={n_cycles}",
            value=float(initial_leakage_rate),
            unit="",
            uncertainty=None,
            validation_rules=[RangeValidationRule(0, 1)],
        )

        analyze_result.add_observation(
            dut_field=f"metrics.surface_code.{qb}.{layout_id}_leakage_saturation:d={distance}:n={n_cycles}",
            value=float(leakage_saturation),
            unit="",
            uncertainty=None,
            validation_rules=[RangeValidationRule(0, 1)],
        )

    analyze_result.plots[f"{layout_id} Leakage results"] = PlotDefinition(
        function=_plot_exa_memory_leakage,
        default_kwargs={
            "ancilla_qubits": ancilla_qubits,
            "data_qubits": data_qubits,
            "layout_id": layout_id,
            "post_select_leakage": post_select_leakage,
        },
    )


@wrap_mpl_plot
def _plot_exa_memory_leakage(
    run_result: RunResult,
    data_qubits: Sequence[str],
    ancilla_qubits: Sequence[str],
    layout_id: str,
    post_select_leakage: bool = False,
) -> Figure:
    """Plot leakage of data qubits and ancilla qubits for every QEC cycle, with its fit.

    Args:
        run_result: The exa run result containing the full dataset and run data.
        data_qubits: Data qubits list.
        ancilla_qubits:  Ancilla qubits list.
        layout_id: ID of the layout in the format {ancilla_0}__{data_0}__{data_1}.
        post_select_leakage: Whether the analysis post-selected on leakage, which adds the survival rate panel.

    Returns:
        Matplotlib figure.

    """
    dataset = run_result.dataset
    data_qubit_leakage: dict[str, dict] = {}
    for qubit in data_qubits:
        prefix = qubit
        data_qubit_leakage[qubit] = {}
        data_qubit_leakage[qubit]["leakage_probability"] = dataset[prefix + "_uncorrected_f_state_probability"].values
        data_qubit_leakage[qubit]["leakage_probability_fit"] = dataset[prefix + "_leakage_probability_fit"].values

    ancilla_qubit_leakage: dict[str, dict] = {}
    for qubit in ancilla_qubits:
        leakage = _ancilla_leakage_per_cycle(dataset, qubit)
        ancilla_qubit_leakage[qubit] = {
            "leakage_probability": leakage.values,
            "leakage_probability_fit": dataset[qubit + "_leakage_probability_fit"].values,
        }
    # every ancilla is read once per cycle of the same longest run
    ancilla_cycles = leakage[f"{qubit}::cycle"].values
    survival_rate = (
        dataset[f"{layout_id}_number_of_shots"].values / dataset.sizes["repetitions"] if post_select_leakage else None
    )
    fig = plot_memory_leakage(
        dataset.cycle_count.values, ancilla_cycles, data_qubit_leakage, ancilla_qubit_leakage, survival_rate
    )
    return fig


def _ancilla_leakage_per_cycle(dataset: xr.Dataset, qubit: str) -> xr.DataArray:
    """F-state probability of an ancilla in each cycle of the longest swept run, along ``{qubit}::cycle`` from 1.

    The ancilla is read once per cycle, so the run with the most cycles gives the longest trace, whatever the
    ``cycle_start`` and ``cycle_step`` of the sweep.
    """
    longest_run = dataset[f"{qubit}_uncorrected_f_state_probability"].sel(
        {f"{qubit}::{CYCLE_COUNT.name}": int(dataset[CYCLE_COUNT.name].max())}
    )
    trigger_dim = f"{qubit}::{TRIGGER_INDEX.name}"
    cycle_dim = f"{qubit}::cycle"
    return (
        longest_run.drop_vars(f"{qubit}::{CYCLE_COUNT.name}")
        .rename({trigger_dim: cycle_dim})
        .assign_coords({cycle_dim: np.arange(1, longest_run.sizes[trigger_dim] + 1)})
    )
