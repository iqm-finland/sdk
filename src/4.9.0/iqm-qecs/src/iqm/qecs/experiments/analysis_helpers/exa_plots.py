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

"""EXA experiments plots. Whenever possible the methods extract data from EXA ``RunResult``
objects and delegate plotting to the generic plots in :mod:`iqm.qecs.experiments.analysis_helpers.stim_plots`.
"""

from collections.abc import Sequence
from typing import Literal

from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
import numpy as np
import stim

from exa.common.data import SettingNode
from exa.common.errors import UnknownSettingError
from exa.core import wrap_mpl_plot
from exa.core.observation import LocalObservation
from exa.core.plotting import QPUPlot
from iqm.cpc.compiler._utils.stages import RAGGED_DATA_INDEX
from iqm.cpc.compiler.post_process import TRIGGER_INDEX
from iqm.cpc.core.run_result import RunResult
from iqm.qecs.core import StabilizerCode
from iqm.qecs.experiments.analysis_helpers.detectors import (
    compute_detector_correlations,
    compute_space_averaged_detector_autocorrelations,
    get_detector_index_to_position_time_map,
)
from iqm.qecs.experiments.analysis_helpers.fitting import (
    CYCLE_COUNT_DIM,
    LOGICAL_ERROR_RATE_FIT,
    LOGICAL_ERROR_RATE_FIT_OFFSET,
    LOGICAL_ERROR_RATE_FIT_STDERR,
)
from iqm.qecs.experiments.analysis_helpers.post_process import (
    DETECTION_EVENTS,
    LEAKED_SHOTS,
    LOGICAL_ERROR_PROBABILITY,
    OBSERVABLE_INDEX,
    flatten_and_convert_stages_settings,
    flatten_dict,
    get_detector_qubits,
    ragged_sel,
)
from iqm.qecs.experiments.analysis_helpers.stim_plots import (
    plot_2d_detection_probabilities,
    plot_detection_heatmap,
    plot_detection_probabilities,
    plot_detector_autocorrelations,
    plot_detector_correlations,
)
from iqm.qecs.parameters import INITIAL_STATE


def _get_detection_samples(
    run_result: RunResult,
    locus_string: str,
    circuit_index: int = -1,
) -> tuple[stim.Circuit, np.ndarray, int]:
    """Retrieve the stim circuit and raw detection-event samples for a given circuit index.

    Leaves out the shots of :data:`.LEAKED_SHOTS`, if the analysis post-selected on leakage.

    Args:
        run_result: Full run result.
        locus_string: Locus string identifying this group.

    Returns:
        Tuple of (stim circuit, detection samples array of shape (shots, n_detectors), resolved circuit index).

    """
    circuits = run_result.run_definition.additional_run_properties["noiseless_circuit"]
    n_sweep = len(circuits)
    circuit_index = n_sweep + circuit_index if circuit_index < 0 else circuit_index

    detection_events_key = locus_string + "_" + DETECTION_EVENTS.name
    detection_array = run_result.dataset[detection_events_key]
    leaked = run_result.dataset.get(f"{locus_string}_{LEAKED_SHOTS.name}")

    if n_sweep == 1:
        circuit = stim.Circuit(circuits["0"])
    else:
        circuit = stim.Circuit(circuits[str(circuit_index)])
        sweep_spots = run_result.run_definition.additional_run_properties["sweep_spot_dict"]
        sweep_spot_flat = flatten_and_convert_stages_settings(sweep_spots[str(circuit_index)])
        detection_array = detection_array.sel({"detector_" + key: v for key, v in sweep_spot_flat.items()}, drop=True)
        if leaked is not None:
            leaked = leaked.sel({"observable_" + key: v for key, v in sweep_spot_flat.items()}, drop=True)

    samples = detection_array.to_numpy().T
    if leaked is not None:
        # every observable of a sweep spot carries the same per-shot mask
        samples = samples[~leaked.to_numpy()[0]]
    return circuit, samples, circuit_index


def _get_circuit_label(run_result: RunResult, circuit_index: int, code: StabilizerCode | None = None) -> str:
    """Build a human-readable label for a circuit from its code name, distance and initial state.

    The initial state is read from the circuit's sweep spot, falling back to the experiment options.
    Falls back to ``"circuit <index>"`` when neither the code nor the initial state is known.

    Args:
        run_result: Full run result.
        circuit_index: Non-negative index of the circuit.
        code: Optional ``StabilizerCode`` used in the experiment.

    Returns:
        Label such as ``"SurfaceCode, d=3, initial state |0>"``.

    """
    run_definition = run_result.run_definition
    sweep_spots = run_definition.additional_run_properties.get("sweep_spot_dict", {})
    spot = flatten_and_convert_stages_settings(sweep_spots.get(str(circuit_index), {}))
    initial_state = spot.get(INITIAL_STATE.name, run_definition.options.get(INITIAL_STATE.name))
    return _get_code_label(code, initial_state) or f"circuit {circuit_index}"


def _get_code_label(code: StabilizerCode | None, initial_state: str | None) -> str:
    """Join the code name, distance and initial state that are known into a label, empty if none is."""
    return ", ".join(
        [
            *([type(code).__name__, f"d={code.distance}"] if code is not None else []),
            *([f"initial state $|{initial_state}\\rangle$"] if initial_state is not None else []),
        ]
    )


def _get_param_label_from(settings: SettingNode, name: str) -> str:
    """Infer the parameter label from the name."""
    name = name.replace("observable_", "")
    try:
        label = settings[name].label
    except UnknownSettingError:
        stage_name_to_label = {s.name.split(".")[-1]: s.label for s in settings.stages.all_settings}
        label = stage_name_to_label[name] if name in stage_name_to_label else name.replace("_", " ").capitalize()

    return label


def plot_code_on_qpu(
    chip_label: str,
    data_qubits: Sequence[str],
    ancilla_qubits: Sequence[str],
    qubit_pairs: Sequence[tuple[str, str]],
    label: str,
    components: Sequence[str] = (),
) -> Figure:
    """Plot the qubits and couplers of a code on the QPU topology.

    Data qubits and couplers are drawn dark gray, ancilla qubits lighter, and other ``components`` light gray.

    Args:
        chip_label: DUT label of the chip.
        data_qubits: Physical data qubits of this code instance.
        ancilla_qubits: Physical ancilla qubits of this code instance.
        qubit_pairs: Physical qubit pairs coupled by two-qubit gates; their couplers are highlighted.
        label: Line appended to the plot title, e.g. the code name and initial state.
        components: Further components to draw as not part of the code, e.g. all run components.

    Returns:
        Matplotlib figure.

    """
    qpu_plot = QPUPlot(chip_label)
    qpu_plot.tc_colormap = ListedColormap(["lightgray", "gray"])
    couplers = [qpu_plot.chip_topology.get_coupler_for(*pair) for pair in qubit_pairs]
    involved_set = set(data_qubits) | set(couplers)
    ancilla_set = set(ancilla_qubits)

    for component in dict.fromkeys([*components, *data_qubits, *ancilla_qubits, *couplers]):
        if component in ancilla_set:
            value = 0.5
        elif component in involved_set:
            value = 1.0
        else:
            value = 0.0
        qpu_plot.add_observations(LocalObservation.create(dut_field=f"{component}.code_mapping", value=value, unit=""))

    figures = qpu_plot.draw_topology(close_fig=True, show_colorbar=False, write_values=False)
    fig = next(iter(figures.values()))
    title = fig.axes[0].title
    title.set_text(f"{title.get_text()}\n{label}")
    return fig


@wrap_mpl_plot
def exa_plot_code_on_qpu(
    run_result: RunResult,
    data_qubits: Sequence[str],
    ancilla_qubits: Sequence[str],
    qubit_pairs: Sequence[tuple[str, str]],
    label: str,
) -> Figure:
    """Plot the code on the QPU of a run, with the other run components in light gray.

    Args:
        run_result: Full run result, providing the DUT label and the run components.
        data_qubits: Physical data qubits of this code instance.
        ancilla_qubits: Physical ancilla qubits of this code instance.
        qubit_pairs: Physical qubit pairs coupled by two-qubit gates; their couplers are highlighted.
        label: Line appended to the plot title, e.g. the code name and initial state.

    Returns:
        Matplotlib figure.

    """
    run_definition = run_result.run_definition
    return plot_code_on_qpu(
        run_definition.sweep_definition.dut_label,
        data_qubits,
        ancilla_qubits,
        qubit_pairs,
        label,
        components=run_definition.components,
    )


@wrap_mpl_plot
def exa_plot_detection_probabilities(
    run_result: RunResult,
    group: Sequence[str],
    locus_string: str,
    code: StabilizerCode | None = None,
    circuit_index: int = -1,
    plot_2d: bool = False,
    by_basis: bool = True,
    hue: Literal["auto", "qubit", "weight"] = "auto",
) -> Figure:
    """Plot detection-event fractions for each detector over QEC cycles.

    Extracts raw detection samples from ``RunResult`` and delegates to
    :func:`iqm.qecs.experiments.analysis_helpers.stim_plots.plot_detection_probabilities`, or to
    :func:`iqm.qecs.experiments.analysis_helpers.stim_plots.plot_2d_detection_probabilities` when
    ``plot_2d`` is set.

    Args:
        run_result: Full run result.
        group: Physical qubits.
        locus_string: Locus string identifying this group.
        code: Optional ``StabilizerCode`` for weight/basis grouping.
        circuit_index: Index of the circuit to plot; negative indices count from the end.
        plot_2d: When ``True`` render a 2-D heatmap instead of line plots.
        by_basis: When ``True`` (default) and a code is given, split into one subplot per
            stabilizer basis.
        hue: Coloring mode for 1-D line plots. Ignored for 2-D heatmap plots.
            ``"qubit"`` assigns a unique color per qubit. ``"weight"`` assigns one color per
            stabilizer weight, draws individual qubit traces faintly, and overlays the per-weight
            mean in bold.  ``"auto"`` (default) picks between them based on the qubit count.

    Returns:
        Matplotlib figure.

    """
    circuit, detection_samples, circuit_index = _get_detection_samples(run_result, locus_string, circuit_index)
    title = (
        f"Detection event fraction, {_get_circuit_label(run_result, circuit_index, code)}\n"
        f"({run_result.run_definition.run_id})"
    )

    if plot_2d:
        return plot_2d_detection_probabilities(
            circuit,
            detection_samples,
            code=code,
            qubit_names=group,
            by_basis=by_basis,
            title=title,
        )

    return plot_detection_probabilities(
        circuit,
        detection_samples,
        code=code,
        qubit_names=group,
        by_basis=by_basis,
        hue=hue,
        title=title,
    )


def _ler_label(label: str, ler_val: float, ler_se_val: float) -> str:
    if not np.isfinite(ler_val):
        return label
    ler_pct = ler_val * 100
    if np.isfinite(ler_se_val) and ler_se_val > 0:
        se_pct = ler_se_val * 100
        decimals = max(0, -int(np.floor(np.log10(se_pct))) + 1)
        return f"{label} ($\\varepsilon_d$ = {ler_pct:.{decimals}f} ± {se_pct:.{decimals}f}%)"
    return f"{label} ($\\varepsilon_d$ = {ler_pct:.3f}%)"


@wrap_mpl_plot
def exa_plot_logical_error_rate(  # noqa: PLR0915
    run_result: RunResult,
    locus_string: str,
    observable_index: int = 0,
    code: StabilizerCode | None = None,
) -> Figure:
    """Plot logical error probability and logical fidelity vs QEC cycle count.

    Produces two side-by-side subplots: the first panel shows the logical error
    probability and the second panel shows the logical fidelity ``F = 1 - 2p_L``
    (log scale).  When a fitted LER is available in the dataset, a fitted curve
    is overlaid on each panel and the fitted LER value is included in the legend.

    One extra sweep dimension beyond the cycle count is supported: one series is
    drawn per ``(decoder, extra_dim_value)`` combination.  When two or more extra
    dimensions are present the function returns an empty figure.

    Args:
        run_result: Full run result.
        locus_string: String fully identifying this particular group, usually consisting of three qubits.
        observable_index: Index of the observable to plot, 0 by default.
        code: Optional ``StabilizerCode`` used to label the plot.

    Returns:
        Matplotlib figure with two subfigures.

    """
    dataset = run_result.dataset.unstack()
    n_observables = dataset.sizes.get(OBSERVABLE_INDEX.name, 1)
    dataset = dataset.isel(observable_index=observable_index, ler_observable_index=observable_index, drop=True)

    lep_key = locus_string + "_" + LOGICAL_ERROR_PROBABILITY.name
    lep_da = dataset[lep_key]
    lep_da_interval = dataset[lep_key + "_interval"]
    ler_fit_da = dataset.get(f"{locus_string}_{LOGICAL_ERROR_RATE_FIT.name}")
    ler_fit_se_da = dataset.get(f"{locus_string}_{LOGICAL_ERROR_RATE_FIT_STDERR.name}")
    ler_fit_offset_da = dataset.get(f"{locus_string}_{LOGICAL_ERROR_RATE_FIT_OFFSET.name}")

    non_decoder_dims = [d for d in lep_da.dims if d != "decoder"]
    n_dims = len(non_decoder_dims)

    if n_dims > 2:
        return plt.Figure()

    # Identify the cycle dimension and any single extra sweep dimension.
    extra_dim: str | None = None
    extra_dim_values: list = [None]
    if n_dims == 2:
        extra_dim = str(next(d for d in non_decoder_dims if d != CYCLE_COUNT_DIM))
        extra_dim_values = list(lep_da[extra_dim].values)

    settings = run_result.run_definition.sweep_definition.settings
    dim_label = _get_param_label_from(settings, CYCLE_COUNT_DIM)
    sweep_title = _get_param_label_from(settings, str(extra_dim)) if extra_dim is not None else "QEC cycles"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    obs_label = f", observable {observable_index}" if n_observables > 1 else ""
    initial_state_swept = extra_dim is not None and extra_dim.endswith(INITIAL_STATE.name)
    initial_state = None if initial_state_swept else run_result.run_definition.options.get(INITIAL_STATE.name)
    code_label = _get_code_label(code, initial_state)
    code_label = f"\n{code_label}" if code_label else ""
    fig.suptitle(f"Logical performance vs. {sweep_title}{obs_label}{code_label} ({run_result.run_definition.run_id})")

    decoder_names: list[str] = dataset["decoder"].values.tolist()
    n_series = len(decoder_names) * len(extra_dim_values)
    tab10 = colormaps["tab10"]
    colors = [tab10(i % tab10.N) for i in range(max(n_series, 1))]

    legend_handles = []
    legend_labels = []
    series_idx = 0
    for dec_name in decoder_names:
        # if only cycle_count than extra_dim_values = [None]
        for extra_val in extra_dim_values:
            sel = {"decoder": dec_name} | ({extra_dim: extra_val} if extra_dim else {})
            prob = lep_da.sel(sel)
            interval = lep_da_interval.sel(sel)

            # The fitted LER arrays keep 'decoder' as-is but prefix every other dimension with
            # 'ler_' (see add_logical_error_rate), to avoid colliding with lep's own ragged-index level names.
            ler_sel = {"decoder": dec_name} | ({f"ler_{extra_dim}": extra_val} if extra_dim else {})
            ler_val = float(ler_fit_da.sel(ler_sel)) if ler_fit_da is not None else float("nan")
            ler_se_val = float(ler_fit_se_da.sel(ler_sel)) if ler_fit_se_da is not None else float("nan")
            raw_offset = float(ler_fit_offset_da.sel(ler_sel)) if ler_fit_offset_da is not None else float("nan")
            offset_val = raw_offset if np.isfinite(raw_offset) else 0.0

            color = colors[series_idx]
            series_idx += 1

            eb = axes[0].errorbar(
                prob[CYCLE_COUNT_DIM],
                prob,
                yerr=interval,
                capsize=2,
                marker="o",
                linestyle="",
                color=color,
            )
            axes[1].errorbar(
                prob[CYCLE_COUNT_DIM],
                1 - 2 * prob,
                yerr=2 * interval,
                capsize=2,
                marker="o",
                linestyle="",
                color=color,
            )

            if np.isfinite(ler_val):
                cycle_values = np.asarray(prob[CYCLE_COUNT_DIM].values, dtype=float)
                fitted_fidelity = np.exp(offset_val) * (1 - 2 * ler_val) ** cycle_values
                axes[0].plot(cycle_values, 0.5 * (1 - fitted_fidelity), "-", color=color, alpha=0.8)
                axes[1].plot(cycle_values, fitted_fidelity, "-", color=color, alpha=0.8)

            parts: list[str] = []
            if len(decoder_names) > 1:
                parts.append(dec_name)
            if extra_val is not None:
                parts.append(f"{_get_param_label_from(settings, str(extra_dim))}={extra_val}")
            label_base = ", ".join(parts) if parts else dec_name

            legend_handles.append(eb)
            legend_labels.append(_ler_label(label_base, ler_val, ler_se_val))

    axes[0].set_ylabel("Logical error probability, $p_L$")
    axes[0].set_xlabel(dim_label)
    axes[0].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[0].grid()

    axes[1].set_ylabel(r"Logical fidelity, $F = 1 - 2p_L$")
    axes[1].set_xlabel(dim_label)
    axes[1].set_yscale("log")
    axes[1].xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    axes[1].grid()

    axes[0].legend(legend_handles, legend_labels, loc="lower right", ncols=1)
    fig.tight_layout()
    return fig


@wrap_mpl_plot
def exa_plot_detection_heatmap(
    run_result: RunResult,
    group: Sequence[str],
    locus_string: str,
    code: StabilizerCode,
    circuit_index: int = -1,
) -> Figure:
    """Plot the code lattice with tiles colored by their mean bulk detection-event fraction.

    This is the EXA-specific wrapper that extracts raw detection samples from a
    ``RunResult`` and delegates to
    :func:`iqm.qecs.experiments.analysis_helpers.stim_plots.plot_detection_heatmap`.

    Args:
        run_result: Full run result.
        group: Physical qubits.
        locus_string: Locus string identifying this group.
        code: Pre-reconstructed ``StabilizerCode`` from experiment.
        circuit_index: Index of the circuit to plot; negative indices count from the end.

    Returns:
        Matplotlib figure showing tile-level detection heatmap.

    """
    circuit, detection_samples, circuit_index = _get_detection_samples(run_result, locus_string, circuit_index)

    return plot_detection_heatmap(
        circuit,
        detection_samples,
        code,
        qubit_names=group,
        title=(
            f"Detection heatmap, {_get_circuit_label(run_result, circuit_index, code)}\n"
            f"({run_result.run_definition.run_id})"
        ),
    )


@wrap_mpl_plot
def exa_plot_detector_correlations(
    run_result: RunResult,
    group: Sequence[str],
    locus_string: str,
    circuit_index: int = -1,
    node_ordering: Literal["space-first", "time-first"] = "time-first",
    exclude_terminal_cycles: bool = True,
    code: StabilizerCode | None = None,
) -> Figure:
    """Plot the detector event correlation matrix.

    Extracts raw detection samples from ``RunResult``, computes the detector correlation
    matrix, and delegates to
    :func:`iqm.qecs.experiments.analysis_helpers.stim_plots.plot_detector_correlations`.

    Args:
        run_result: Full run result.
        group: Physical qubits.
        locus_string: Locus string identifying this group.
        circuit_index: Index of the circuit to plot; negative indices count from the end.
        node_ordering: ``'time-first'`` (default) groups by ancilla; ``'space-first'``
            groups by QEC round.
        exclude_terminal_cycles: When ``True`` (default) strip the first and last round
            from the matrix before plotting.
        code: Optional ``StabilizerCode`` used to label the plot.

    Returns:
        Matplotlib figure.

    """
    circuit, detection_samples, circuit_index = _get_detection_samples(run_result, locus_string, circuit_index)
    corr_mat = compute_detector_correlations(detection_samples)

    return plot_detector_correlations(
        circuit,
        corr_mat,
        node_ordering=node_ordering,
        qubit_names=dict(enumerate(group)),
        exclude_terminal_cycles=exclude_terminal_cycles,
        title=(
            f"Detector correlations, {_get_circuit_label(run_result, circuit_index, code)}\n"
            f"({run_result.run_definition.run_id})"
        ),
    )


@wrap_mpl_plot
def exa_plot_detector_autocorrelations(
    run_result: RunResult,
    locus_string: str,
    circuit_index: int = -1,
    code: StabilizerCode | None = None,
) -> Figure:
    """Plot the detector autocorrelations.

    Extracts the detection samples from ``run_result``, computes the space-averaged detector autocorrelations
    (skipping cycle 0), then calls :func:`.plot_detector_autocorrelations` to plot the autocorrelations and a fitted
    exponential decay. Plots and fits only the cycle gaps of at least 3 if the circuit has more than 5 QEC cycles
    (otherwise at least 1), and below the index of the last QEC cycle.

    Args:
        run_result: Full run result.
        locus_string: Locus string identifying this group.
        circuit_index: Index of the circuit to plot; negative indices count from the end.
        code: Optional ``StabilizerCode`` used to label the plot.

    Returns:
        Matplotlib figure.

    """
    circuit, detection_samples, circuit_index = _get_detection_samples(run_result, locus_string, circuit_index)
    dem = circuit.detector_error_model()
    # The plotted circuit may be one point of a cycle sweep, so read its cycle count off the detector times.
    num_qec_cycles = max(time for _, time in get_detector_index_to_position_time_map(dem).values())
    start_tau = 3 if num_qec_cycles > 5 else 1
    autocorrelations = compute_space_averaged_detector_autocorrelations(
        detection_samples,
        dem,
        cycle_gaps=list(range(1, num_qec_cycles)),
        start_cycle=1,
    )

    return plot_detector_autocorrelations(
        autocorrelations,
        start_tau=start_tau,
        end_tau=num_qec_cycles - 1,
        title=(
            f"Detector autocorrelations, {_get_circuit_label(run_result, circuit_index, code)}\n"
            f"({run_result.run_definition.run_id})"
        ),
    )


@wrap_mpl_plot
def exa_plot_logical_error_probabilities(
    run_result: RunResult,
    locus_string: str,
    observable_index: int = 0,
) -> Figure:
    """Plot logical error probability vs extra sweep.

    Plot the logical error probability of one observable against the swept dimensions, either in 1D with error bars or
    in 2D as a color map. The ``decoder`` dimension is treated separately rather than being folded into the swept
    dimensions: in 1D, one series is drawn per decoder. 2D supports a single decoder only; with more than one decoder,
    or with more than two swept dimensions, an empty figure is returned.

    Args:
        run_result: Full run result.
        locus_string: String fully identifying this particular group, usually consisting of three qubits.
        observable_index: Index of the observable to plot, if many.

    Returns:
        Matplotlib figure.

    """
    settings = run_result.run_definition.sweep_definition.settings
    logical_error_prob = (
        run_result.dataset[locus_string + "_" + LOGICAL_ERROR_PROBABILITY.name]
        .unstack()
        .sel(observable_index=observable_index)
    )
    logical_error_prob_interval = (
        run_result.dataset[locus_string + "_" + LOGICAL_ERROR_PROBABILITY.name + "_interval"]
        .unstack()
        .sel(observable_index=observable_index)
    )

    decoder_names: list[str] = logical_error_prob["decoder"].values.tolist()
    non_decoder_dims = [d for d in logical_error_prob.dims if d != "decoder"]
    n_dims = len(non_decoder_dims)
    dim_labels = [_get_param_label_from(settings, str(name)) for name in non_decoder_dims]

    fig, ax = plt.subplots(figsize=(10, 8))
    plt.sca(ax)
    plt.grid()

    if n_dims == 1:
        for dec_name in decoder_names:
            prob = logical_error_prob.sel(decoder=dec_name)
            interval = logical_error_prob_interval.sel(decoder=dec_name)
            plt.errorbar(
                prob[non_decoder_dims[0]],
                prob,
                yerr=interval,
                capsize=2,
                marker="o",
                label=dec_name,
            )
        plt.ylabel("Logical error probability")
        plt.xlabel(dim_labels[0])
        if len(decoder_names) > 1:
            plt.legend()

    elif n_dims == 2:
        if len(decoder_names) > 1:
            return plt.Figure()
        logical_error_prob.sel(decoder=decoder_names[0]).plot()  # type: ignore[call-arg]
        plt.ylabel(dim_labels[0])
        plt.xlabel(dim_labels[1])
    else:
        return plt.Figure()

    plt.title(f"LER vs. extra sweep, observable {observable_index} ({run_result.run_definition.run_id})")
    return fig


def _plot_survival_rate(ax: Axes, ancilla_leaked_shots: list[np.ndarray], data_leaked_shots: list[np.ndarray]) -> None:
    """Plot the fraction of shots without an F-state readout up to each QEC cycle and the final data readout."""
    # rows: QEC cycles, then the final data qubit readout; post-selection needs every qubit's F-state readout
    leaked_per_cycle = np.concatenate([np.any(ancilla_leaked_shots, axis=0), [np.any(data_leaked_shots, axis=0)]])
    survival_rate = 1 - np.logical_or.accumulate(leaked_per_cycle, axis=0).mean(axis=1)
    ax.plot(np.arange(len(survival_rate)), survival_rate, marker="o")
    ax.set_xlabel("QEC cycle (last point includes data readout)")
    ax.set_ylabel("Shots with no F readout so far")
    ax.set_yscale("log")
    ax.set_title(f"Survival within circuit, kept: {survival_rate[-1]:.1%}")
    ax.grid(True, alpha=0.3)


@wrap_mpl_plot
def exa_plot_leakage_probability(
    run_result: RunResult,
    group: Sequence[str],
    locus_string: str,
    circuit_index: int = -1,
    code: StabilizerCode | None = None,
    post_select_leakage: bool = False,
) -> Figure:
    """Plot average leakage probability for ancilla and data qubits.

    Two side-by-side subplots: the first shows the ancilla (detector) qubits' leakage
    probability per QEC cycle, one line each. The second shows the data qubits' leakage
    probability as a histogram as they are only measured once at the end of the circuit.
    With ``post_select_leakage``, a third subplot shows the survival rate: the fraction of shots in which no qubit
    read the F state up to each QEC cycle, the last point including the final data qubit readout. That last point
    is the fraction of shots the post-selection keeps.

    Args:
        run_result: Full run result.
        group: Physical qubits.
        locus_string: Locus string identifying this group.
        circuit_index: Index of the circuit to plot; negative indices count from the end.
        code: Optional ``StabilizerCode`` used to label the plot.
        post_select_leakage: Whether the analysis post-selected on leakage, which adds the survival rate subplot.

    Returns:
        Matplotlib figure with the ancilla and data qubit leakage-probability subplots.

    """
    circuits = run_result.run_definition.additional_run_properties["noiseless_circuit"]
    n_sweep = len(circuits)
    circuit_index = n_sweep + circuit_index if circuit_index < 0 else circuit_index

    if n_sweep == 1:
        circuit = stim.Circuit(circuits["0"])
        dataset = run_result.dataset
    else:
        circuit = stim.Circuit(circuits[str(circuit_index)])
        sweep_spots = run_result.run_definition.additional_run_properties["sweep_spot_dict"]
        # FIXME A setting's Parameter is renamed to its full dotted path when attached to the SettingNode tree,
        # except for the "circuit_generation" stage. So cycle_count keeps its short name while dynamical_decoupling
        # becomes fully qualified. We therefore select both.
        spot = sweep_spots[str(circuit_index)]
        sweep_spot_flat = {**flatten_dict(spot), **flatten_and_convert_stages_settings(spot)}
        dataset = ragged_sel(run_result.dataset, sweep_spot_flat)

    ancilla_qubits = get_detector_qubits(circuit, group)
    data_qubits = [qubit for qubit in group if qubit not in ancilla_qubits]

    num_panels = 3 if post_select_leakage else 2
    fig, axs = plt.subplots(1, num_panels, figsize=(6 * num_panels, 4))
    ax_ancilla, ax_data = axs[:2]

    ancilla_leaked_shots = []
    for qubit in ancilla_qubits:
        state_var = f"{qubit}_state"
        if state_var not in dataset:
            continue
        leaked = dataset[state_var] == 2
        leakage = leaked.mean("repetitions")

        ragged_index_dim = f"{qubit}_{RAGGED_DATA_INDEX.name}"
        trigger_dim = f"{qubit}::{TRIGGER_INDEX.name}"
        surviving_dim = ragged_index_dim if ragged_index_dim in leakage.dims else trigger_dim
        shots = leaked.isel({dim: -1 for dim in leaked.dims if dim not in (surviving_dim, "repetitions")})
        ancilla_leaked_shots.append(shots.transpose(..., "repetitions").values.reshape(-1, shots.sizes["repetitions"]))
        extra_dims = [d for d in leakage.dims if d != surviving_dim]
        if extra_dims:
            leakage = leakage.isel(dict.fromkeys(extra_dims, -1))
        n_cycles = leakage.sizes[surviving_dim] if surviving_dim in leakage.dims else leakage.size
        ax_ancilla.plot(np.arange(n_cycles), np.atleast_1d(leakage.values), marker="o", label=qubit)

    ax_ancilla.set_xlabel("QEC cycle")
    ax_ancilla.set_ylabel("Leakage probability")
    ax_ancilla.set_title("Ancilla qubits")
    if ancilla_qubits:
        ax_ancilla.legend()
    ax_ancilla.grid(True, alpha=0.3)

    plotted_data_qubits = [qubit for qubit in data_qubits if f"{qubit}_state" in dataset]
    data_leakage = []
    data_leaked_shots = []
    for qubit in plotted_data_qubits:
        leaked = dataset[f"{qubit}_state"] == 2
        leaked = leaked.isel({dim: -1 for dim in leaked.dims if dim != "repetitions"})
        data_leaked_shots.append(leaked.values)
        data_leakage.append(float(leaked.mean("repetitions")))

    if data_leakage:
        ax_data.bar(plotted_data_qubits, data_leakage)
        ax_data.tick_params(axis="x", rotation=90)

    ax_data.set_xlabel("Data qubit")
    ax_data.set_ylabel("Leakage probability")
    ax_data.set_title("Data qubits (Final cycle)")
    ax_data.grid(True, alpha=0.3)

    if post_select_leakage:
        _plot_survival_rate(axs[2], ancilla_leaked_shots, data_leaked_shots)

    fig.suptitle(
        f"Leakage probability, {_get_circuit_label(run_result, circuit_index, code)}\n"
        f"{locus_string} ({run_result.run_definition.run_id})"
    )
    fig.tight_layout()
    return fig
