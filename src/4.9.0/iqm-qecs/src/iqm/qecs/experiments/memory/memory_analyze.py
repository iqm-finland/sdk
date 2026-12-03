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

"""Analysis methods for memory experiments sweeping over QEC cycles."""

from collections.abc import Sequence
from typing import Any

import networkx as nx
import numpy as np
import stim
import xarray as xr

from exa.common.qcm_data import ChipTopology
from exa.core import AnalyzeResult, PlotDefinition, RangeValidationRule
from iqm.cpc.core.dataset import annotate
from iqm.cpc.core.run_result import RunResult
from iqm.qecs.codes import (
    RepetitionCode,
    SurfaceCode,
    SurfaceCodeStability,
)
from iqm.qecs.codes.default_logical_op_table import default_logical_op_table
from iqm.qecs.core import StabilizerCode, sorted_complex
from iqm.qecs.decoders import Decoder, DecoderType, get_decoder_instances
from iqm.qecs.enums import LogicalOpSymbol
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.calibration import get_run_noise_model
from iqm.qecs.experiments.analysis_helpers.detectors import get_detector_bulk_average, remap_detectors_to_qubit_time
from iqm.qecs.experiments.analysis_helpers.exa_plots import (
    _get_circuit_label,
    exa_plot_code_on_qpu,
    exa_plot_detection_heatmap,
    exa_plot_detection_probabilities,
    exa_plot_detector_autocorrelations,
    exa_plot_detector_correlations,
    exa_plot_leakage_probability,
    exa_plot_logical_error_rate,
)
from iqm.qecs.experiments.analysis_helpers.fitting import (
    CYCLE_COUNT_DIM,
    LOGICAL_ERROR_RATE_FIT,
    LOGICAL_ERROR_RATE_FIT_OFFSET,
    LOGICAL_ERROR_RATE_FIT_STDERR,
    simple_logical_memory_fit,
)
from iqm.qecs.experiments.analysis_helpers.post_process import (
    DETECTION_PROBABILITY,
    LOGICAL_ERROR_PROBABILITY,
    LOGICAL_ERRORS,
    POST_SELECTION_TAG,
    RAGGED_OBSERVABLE_INDEX,
    add_detections_and_logical_errors,
    add_f_states,
    add_logical_error_probability,
    flatten_and_convert_stages_settings,
    get_locus_prefix,
)
from iqm.qecs.parameters import CYCLE_COUNT, DETECT_LEAKAGE, INITIAL_STATE

CODE_CONFIG_KEY = "code_config"
"""Key used in ``additional_run_properties`` to store the code configuration."""

CODE_REGISTRY: dict[str, type[StabilizerCode]] = {
    "RepetitionCode": RepetitionCode,
    "SurfaceCode": SurfaceCode,
    "SurfaceCodeStability": SurfaceCodeStability,
}
"""Mapping from code name strings to their classes for reconstruction.

Packages defining further codes add them here.
"""


def get_code_instance_from_run_result(run_result: RunResult) -> StabilizerCode | None:
    """Instantiate the ``StabilizerCode`` used by ``run_result``, if its configuration is present and valid.

    Args:
        run_result: Full run result, whose ``additional_run_properties`` may contain a ``code_config``
            dictionary with ``"name"`` and ``"args"`` keys.

    Returns:
        The reconstructed ``StabilizerCode`` instance, or ``None`` if no configuration is stored, the code
        name is unknown, or reconstruction fails.

    """
    code_config = run_result.run_definition.additional_run_properties.get(CODE_CONFIG_KEY)
    if code_config is None:
        return None

    name = code_config["name"]
    if name not in CODE_REGISTRY:
        return None

    cls = CODE_REGISTRY[name]
    args = dict(code_config.get("args", {}))
    try:
        return cls(**cls.options.model_validate(args).model_dump())
    except (ValueError, TypeError, KeyError):
        return None


def _stim_qubit_index(code: StabilizerCode) -> dict[complex, int]:
    """Stim qubit index of each code qubit; stimflow numbers the memory circuit's qubits by sorted coordinate."""
    return {q: i for i, q in enumerate(sorted_complex(code.used_set))}


def get_cycle_graph(code: StabilizerCode) -> nx.Graph:
    """Connectivity graph of one cycle of the code's cycle primitive, with stim qubit indices as nodes.

    Args:
        code: Stabilizer code.

    Returns:
        Graph with a node per qubit of the code and an edge per two-qubit gate.

    """
    index = _stim_qubit_index(code)
    # We add "Z" as tracked basis. The cycle's gates do not depend on it but we have to set it.
    cycle = default_logical_op_table().lookup(type(code), LogicalOpSymbol.CYCLE).to_primitive(code, "Z")
    graph: nx.Graph = nx.Graph()
    graph.add_nodes_from(range(len(index)))
    graph.add_edges_from(
        {
            (index[a], index[b])
            for layer in cycle.layers
            for name, targets in layer.ops.items()
            if stim.gate_data(name).is_two_qubit_gate
            for a, b in zip(targets[::2], targets[1::2])
        }
    )
    return graph


def get_code_on_qpu_kwargs(code: StabilizerCode, group: Sequence[str]) -> dict[str, Any]:
    """Arguments of :func:`.plot_code_on_qpu` for a code on a group, from one cycle of its cycle primitive.

    Args:
        code: Stabilizer code.
        group: Physical qubits, where ``group[i]`` is the physical name of stim qubit index ``i``.

    Returns:
        Keyword arguments ``data_qubits``, ``ancilla_qubits`` (the measure qubits) and ``qubit_pairs``.

    """
    index = _stim_qubit_index(code)
    assert len(group) == len(index), f"group has {len(group)} qubits, code has {len(index)}"
    return {
        "data_qubits": sorted(group[index[q]] for q in code.data_set),
        "ancilla_qubits": sorted(
            group[index[tile.measure_qubit]] for tile in code.tiles if tile.measure_qubit is not None
        ),
        "qubit_pairs": sorted((group[u], group[v]) for u, v in get_cycle_graph(code).edges()),
    }


def add_logical_error_rate(analyze_result: AnalyzeResult, locus_prefix: str) -> None:
    """Compute and store LER fits from the cycle-count sweep in the analyze result.

    Reads the logical-error-probability and its CI interval from the dataset, fits a
    simple exponential model per (decoder, observable) combination, and stores the
    fitted LER, its standard error and an offset back into the dataset.

    Args:
        analyze_result: The analyze result whose dataset is mutated in-place.
        locus_prefix: Locus string prefix used for extract group data in the dataset.

    """
    lep_key = f"{locus_prefix}_{LOGICAL_ERROR_PROBABILITY.name}"
    lep_interval_key = f"{lep_key}_interval"

    if lep_key not in analyze_result.dataset or lep_interval_key not in analyze_result.dataset:
        return

    # Unstacking resolves the ragged_observable_index. Without extra sweep we get
    # ('ragged_observable_index', 'decoder') -> ('decoder', 'observable_index', 'observable_cycle_count')
    # where `ragged_observable_index` multi-index is decomposed into 'observable_index', 'observable_cycle_count'.
    # Rename 'observable_index'/'observable_initial_state' dimensions as they are used for MultiIndex levels
    # so keeping them as standalone dimensions on the fitted arrays would conflict when merged back via add_arrays.
    lep_da = analyze_result.dataset[lep_key]
    observable_multi_index = lep_da.indexes.get(RAGGED_OBSERVABLE_INDEX.name)
    rename_map = (
        {n: f"ler_{n}" for n in observable_multi_index.names if n != CYCLE_COUNT_DIM}
        if observable_multi_index is not None
        else {}
    )

    lep_unstacked = lep_da.unstack().rename(rename_map)
    lep_interval_unstacked = analyze_result.dataset[lep_interval_key].unstack().rename(rename_map)

    if CYCLE_COUNT_DIM not in lep_unstacked.dims:
        # No cycle-count sweep: a single circuit was run at the configured cycle count. Add the
        # cycle count back as a length-1 dimension so the single-point LER estimate can be made.
        n_cycles = analyze_result.run_result.run_definition.options.get(CYCLE_COUNT.name)
        if n_cycles is None:
            return
        expand = {CYCLE_COUNT_DIM: [int(n_cycles)]}
        lep_unstacked = lep_unstacked.expand_dims(expand)
        lep_interval_unstacked = lep_interval_unstacked.expand_dims(expand)

    lep_stderr = (lep_interval_unstacked.sel(interval="low") + lep_interval_unstacked.sel(interval="high")) / 2
    fitted_ler, fitted_ler_stderr, fitted_ler_offset = xr.apply_ufunc(
        simple_logical_memory_fit,
        lep_unstacked,
        lep_stderr,
        lep_unstacked[CYCLE_COUNT_DIM],
        input_core_dims=[[CYCLE_COUNT_DIM], [CYCLE_COUNT_DIM], [CYCLE_COUNT_DIM]],
        output_core_dims=[[], [], []],
        vectorize=True,
        output_dtypes=[float, float, float],
    )

    analyze_result.add_arrays(
        annotate(fitted_ler, LOGICAL_ERROR_RATE_FIT, prefix=locus_prefix),
        annotate(fitted_ler_stderr, LOGICAL_ERROR_RATE_FIT_STDERR, prefix=locus_prefix),
        annotate(fitted_ler_offset, LOGICAL_ERROR_RATE_FIT_OFFSET, prefix=locus_prefix),
    )


def _add_memory_observations(
    analyze_result: AnalyzeResult,
    group: Sequence[str],
    distance: int,
    locus_prefix: str,
    post_select_leakage: bool,
) -> None:
    """Adds the logical-error-rate observation using the fitted LER computed by
    :func:`add_logical_error_rate`, plus detection-event-fraction observations (overall average and per
    ancilla qubit, bulk-averaged over the interior QEC cycles) per sweep point.

    No observations are added if the experiment swept any hard sweep other than cycle count
    or initial state (e.g. ``remove_reset``), since the sweep point to observation name mapping would be ambiguous.

    Args:
        analyze_result: The analyze result to append observations to.
        group: Physical qubits.
        distance: Distance of the stabilizer code used in this experiment.
        locus_prefix: Locus string prefix used to extract group data in the dataset.
        post_select_leakage: Whether the analysis post-selected on leakage, which tags every observation name with
            ``:post_selected=leakage`` so it does not overwrite the observation of the full data.

    """
    run_definition = analyze_result.run_result.run_definition
    dataset = analyze_result.dataset

    # do not add observations when any hard sweep other than cycle count or initial state is present
    hard_sweeps = set(run_definition.additional_run_properties.get("ragged_hard_sweeps", []))
    if hard_sweeps - {CYCLE_COUNT.name, INITIAL_STATE.name}:
        return

    experiment_name = run_definition.experiment_name.removesuffix("_experiment")
    default_initial_state = run_definition.options[INITIAL_STATE.name]
    post_selection_tag = POST_SELECTION_TAG if post_select_leakage else ""

    # detector_cycle_count only exists when the cycle count was swept; without a sweep every
    # circuit ran at the configured cycle count
    cycle_count_dim = f"detector_{CYCLE_COUNT.name}"
    n_cycles = (
        int(dataset[cycle_count_dim].max())
        if cycle_count_dim in dataset
        else int(run_definition.options[CYCLE_COUNT.name])
    )

    ler_key = f"{locus_prefix}_{LOGICAL_ERROR_RATE_FIT.name}"
    ler_stderr_key = f"{locus_prefix}_{LOGICAL_ERROR_RATE_FIT_STDERR.name}"
    # skip LER observations if decoder dimension present as it makes observations ambiguous
    if ler_key in dataset and dataset.sizes["decoder"] == 1:
        ler_da = dataset[ler_key].squeeze(drop=True)
        ler_stderr_da = dataset[ler_stderr_key].squeeze(drop=True)
        state_dim = "ler_observable_initial_state"
        state_values = ler_da.coords[state_dim].values if state_dim in ler_da.coords else [default_initial_state]
        for state in state_values:
            index_sel = {state_dim: state} if state_dim in ler_da.dims else {}
            ler_value = ler_da.sel(index_sel).item()
            if not np.isfinite(ler_value):
                continue
            analyze_result.add_observation(
                dut_field=(
                    f"metrics.{experiment_name}.logical_error_rate:d={distance}:n={n_cycles}:state={state}"
                    f"{post_selection_tag}"
                ),
                value=ler_value,
                unit="",
                uncertainty=ler_stderr_da.sel(index_sel).item(),
                validation_rules=[RangeValidationRule(0, 1)],
            )

    # collect the circuit for each initial state that ran for n_cycles QEC cycles
    longest_circuit_per_state: dict[str, int] = {}
    for index_str, spot in run_definition.additional_run_properties["sweep_spot_dict"].items():
        settings = flatten_and_convert_stages_settings(spot)
        # without a cycle sweep the spot carries no cycle count, and the single circuit is the one
        # at the configured cycle count
        if settings.get(CYCLE_COUNT.name, n_cycles) == n_cycles:
            longest_circuit_per_state[settings.get(INITIAL_STATE.name, default_initial_state)] = int(index_str)

    initial_state_swept = INITIAL_STATE.name in hard_sweeps
    det_prob_da = dataset[f"{locus_prefix}_{DETECTION_PROBABILITY.name}"]
    for initial_state, longest_index in longest_circuit_per_state.items():
        circuit = stim.Circuit(run_definition.additional_run_properties["noiseless_circuit"][str(longest_index)])
        index_sel_det: dict[str, int | str] = {cycle_count_dim: n_cycles} if cycle_count_dim in dataset else {}
        if initial_state_swept:
            index_sel_det["detector_initial_state"] = initial_state
        values = det_prob_da.sel(index_sel_det, drop=True).to_numpy()
        det_prob = remap_detectors_to_qubit_time(values, circuit)
        det_prob = det_prob.assign_coords(qubit=[group[int(i)] for i in det_prob.qubit.values])
        ancilla_avg = get_detector_bulk_average(det_prob)

        if ancilla_avg:
            analyze_result.add_observation(
                dut_field=(
                    f"metrics.{experiment_name}.average.{DETECTION_PROBABILITY.name}:d={distance}:n={n_cycles}"
                    f":state={initial_state}{post_selection_tag}"
                ),
                value=float(np.mean(list(ancilla_avg.values()))),
                unit="",
                uncertainty=None,
                validation_rules=[RangeValidationRule(0, 1)],
            )

        for qubit, avg in ancilla_avg.items():
            analyze_result.add_observation(
                dut_field=(
                    f"metrics.{experiment_name}.{qubit}.{DETECTION_PROBABILITY.name}:d={distance}:n={n_cycles}"
                    f":state={initial_state}{post_selection_tag}"
                ),
                value=avg,
                unit="",
                uncertainty=None,
                validation_rules=[RangeValidationRule(0, 1)],
            )


def analyze_memory_experiment(  # noqa: PLR0913
    group: Sequence[str],
    run_result: RunResult,
    data_color: xr.Dataset,
    chip_topology: ChipTopology,
    decoders: Sequence[str | DecoderType] = (DecoderType.PYMATCHING,),
    custom_decoders: dict[str, Decoder] | None = None,
    confidence: float = 0.95,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
    post_select_leakage: bool = False,
) -> AnalyzeResult:
    """Run the default QEC analysis and append memory-experiment-specific plots.

    These include the code on top of the QPU topology and a heatmap of the average detection event fractions.

    Args:
        group: Physical qubits.
        run_result: Full run result.
        data_color: Dataset with data corresponding only to the group selected.
        chip_topology: Topology of the chip, for the calibration of the run, see
            :meth:`.ErrorMetrics.from_run_definition`.
        decoders: Sequence of decoder name strings or :class:`~iqm.qecs.decoders.DecoderType`
            enum members. Names are resolved against ``custom_decoders`` first, then against built-in
            decoders (:class:`~iqm.qecs.decoders.DecoderType`).
            Defaults to ``(DecoderType.PYMATCHING,)``.  Each decoder is used for decoding and
            the results are stacked along a ``"decoder"`` dimension in the resulting dataset.
            Pass an empty sequence (e.g. ``[]``) to skip decoding entirely.
        custom_decoders: Optional dict mapping decoder name to :class:`~iqm.qecs.decoders.Decoder` instances
            providing custom decoder implementations.  A decoder name in ``decoders`` is first
            looked up as a key in this dict; if not found, it is resolved as a built-in decoder.
        confidence: Size of the confidence interval for the posterior distribution for the logical error probability
            given the data, used to calculate low and high error bars.
        error_metrics: Error metrics to build the noise model of the circuits from, applied to every group.
            Exclusive with ``noise_model``. If neither is given, the noise
            model is built from the calibration in the settings of the run, see :func:`.get_run_noise_model`.
        noise_model: Noise model of the circuits, applied to every group. Exclusive with ``error_metrics``.
        post_select_leakage: Whether to leave out every shot in which any qubit read the F state from the detection
            event fractions and logical error probabilities. Needs a run with ``detect_leakage`` on hardware.

    Returns:
        Full analyze result with additional memory-specific plots.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or either for a run recorded before
            the layer durations were stored.

    """
    analyze_result = AnalyzeResult(run_result=run_result)

    prefix = get_locus_prefix(group, run_result)
    resolved_decoders = get_decoder_instances(decoders, custom_decoders)
    code = get_code_instance_from_run_result(run_result)

    decoded: bool = resolved_decoders != {}
    simulated: bool = "simulator" in run_result.run_definition.additional_run_properties
    hard_sweeps = run_result.run_definition.additional_run_properties.get("ragged_hard_sweeps", [])
    cycle_count_swept: bool = CYCLE_COUNT.name in hard_sweeps
    detect_leakage: bool = bool(run_result.run_definition.options.get(DETECT_LEAKAGE.name, False))
    if detect_leakage and not simulated:
        data_color = add_f_states(group, run_result)

    noise_model = get_run_noise_model(
        run_result.run_definition, group, chip_topology, error_metrics=error_metrics, noise_model=noise_model
    )
    add_detections_and_logical_errors(
        tuple(group),
        run_result,
        data_color,
        resolved_decoders,
        prefix,
        analyze_result,
        noise_model,
        post_select_leakage,
    )
    add_logical_error_probability(analyze_result, prefix, confidence)
    add_logical_error_rate(analyze_result, prefix)

    analyze_result.plots[f"{prefix}_{DETECTION_PROBABILITY.name}"] = PlotDefinition(
        exa_plot_detection_probabilities, {"group": group, "locus_string": prefix, "code": code}
    )
    # the logical error curve needs a cycle sweep to plot against; a single cycle count is one point
    if len(hard_sweeps) < 3 and decoded and cycle_count_swept:
        analyze_result.plots[f"{prefix}_{LOGICAL_ERRORS.name}"] = PlotDefinition(
            exa_plot_logical_error_rate, {"locus_string": prefix, "code": code}
        )
    if detect_leakage and not simulated:
        analyze_result.plots[f"{prefix}_leakage_probability"] = PlotDefinition(
            exa_plot_leakage_probability,
            {"group": group, "locus_string": prefix, "code": code, "post_select_leakage": post_select_leakage},
        )
    analyze_result.plots[f"{prefix}_detector_correlations"] = PlotDefinition(
        exa_plot_detector_correlations,
        {"group": group, "locus_string": prefix, "code": code},
    )
    analyze_result.plots[f"{prefix}_detector_autocorrelations"] = PlotDefinition(
        exa_plot_detector_autocorrelations,
        {"locus_string": prefix, "code": code},
    )
    analyze_result.plots[f"{prefix}_detection_heatmap"] = PlotDefinition(
        exa_plot_detection_heatmap,
        {"group": group, "locus_string": prefix, "code": code},
    )
    if code is not None:
        last_index = len(run_result.run_definition.additional_run_properties["noiseless_circuit"]) - 1
        analyze_result.plots[f"{prefix}_code_on_qpu"] = PlotDefinition(
            exa_plot_code_on_qpu,
            {**get_code_on_qpu_kwargs(code, group), "label": _get_circuit_label(run_result, last_index, code)},
        )
        _add_memory_observations(analyze_result, group, code.distance, prefix, post_select_leakage)

    return analyze_result
