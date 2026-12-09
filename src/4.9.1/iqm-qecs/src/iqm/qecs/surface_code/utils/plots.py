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

"""Plots of surface code experiments."""

from typing import Any

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import xarray as xr

from iqm.qecs.enums import LogicalState
from iqm.qecs.experiments.analysis_helpers.stim_plots import detection_data_array, plot_detection_probability_panels
from iqm.qecs.surface_code.sc_framework import SurfaceFramework


def plot_connection_graph(framework: SurfaceFramework) -> Figure:
    """Plot the qubits of ``framework`` and the connections between them.

    Args:
        framework: Surface code framework.

    Returns:
        Figure with the connection graph.

    """
    graph, positions = framework.get_connection_graph()
    node_color = {f"A_{i}": "r" if parity else "c" for i, parity in framework.syndrome_index_to_parity.items()}
    node_color.update({f"D_{i}": "y" for i in framework.data_index_to_coords})
    node_labels = {node: f"${node[0]}_{{{node[2:]}}}$" for node in positions}
    fig = Figure()
    ax = fig.subplots()
    for position in range(framework.distance):
        ax.hlines(
            y=position,
            xmin=0,
            xmax=framework.distance - 1,
            colors="whitesmoke",
            linewidth=10,
        )
        ax.vlines(
            x=position,
            ymin=0,
            ymax=framework.distance - 1,
            colors="whitesmoke",
            linewidth=10,
        )
    nx.draw(graph, labels=node_labels, pos=positions, node_color=[node_color[node] for node in graph], ax=ax)
    return fig


def extract_detection_probabilities(
    framework: SurfaceFramework,
    detection_probability: np.ndarray[Any, np.dtype[np.float64]] | None,
    layout_map: dict[str, str] | None = None,
) -> xr.DataArray:
    """Extract detection probabilities and their plot metadata from a surface code framework.

    ``detection_probability`` carries the detection probabilities, the framework carries everything needed to lay
    them out: the row index of ``detection_probability`` is the ancilla index, which the framework resolves into
    the stabilizer basis it measures and the weight of that stabilizer. Entries where an ancilla has no
    detector, i.e. the first and the last cycle of the ancillas not measuring in the basis of the
    initial state, are set to NaN so they leave a gap in the plot.

    Args:
        framework: Surface code framework.
        detection_probability: Detection probability for all ancillas and all cycles, of the shape
            ``(num_ancilla, cycle_count + 1)``.
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name. When given,
            the ancillas are labeled
            with their physical qubit name in addition to their index.

    Returns:
        Detection data array, as built by
        :func:`~iqm.qecs.experiments.analysis_helpers.stim_plots.detection_data_array`, with one
        entry per ancilla and QEC cycle.

    Raises:
        ValueError: ``detection_probability`` is None, so there is nothing to plot.

    """
    if detection_probability is None:
        raise ValueError("None value encountered in detection probability. No plot is possible.")

    num_ancillas = detection_probability.shape[0]
    ancillas = range(num_ancillas)
    ancilla_labels = get_ancilla_labels(num_ancillas, layout_map)

    initial_state_is_x = LogicalState(framework.initial_state).basis == "X"
    detection_probability = np.array(detection_probability, dtype=float)
    for index in ancillas:
        if framework.syndrome_index_to_parity[index] != initial_state_is_x:
            detection_probability[index, [0, -1]] = np.nan

    return detection_data_array(
        ancilla_qubits=[ancilla_labels[index] for index in ancillas],
        stabilizer_weights=[len(framework.data_connection[index]) for index in ancillas],
        stabilizer_bases=["X" if framework.syndrome_index_to_parity[index] else "Z" for index in ancillas],
        detection_probability=detection_probability,
    )


def plot_detection_probabilities(
    framework: SurfaceFramework,
    detection_probability: np.ndarray[Any, np.dtype[np.float64]] | None,
    layout_map: dict[str, str] | None = None,
    title: str | None = None,
) -> Figure:
    """Plot detection probability of all ancilla qubits.

    The detection probability has the shape ``(num_ancilla, cycle_count + 1)``, NaN where an ancilla has no detector.

    Extracts the detection probabilities and their plot metadata with
    :func:`extract_detection_probabilities` and draws them with
    :func:`~iqm.qecs.experiments.analysis_helpers.stim_plots.plot_detection_probability_panels`, the
    same plotting function used for the detection probabilities of any other stabilizer code.

    Args:
        framework: Surface code framework.
        detection_probability: Numpy array containing detection probability for all qubits and all cycles.
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.
        title: Optional figure title.

    Returns:
        Matplotlib figure with detection probabilities.

    """
    detection_data = extract_detection_probabilities(framework, detection_probability, layout_map)
    return plot_detection_probability_panels(detection_data, title=title)


def plot_leakage(
    framework: SurfaceFramework,
    repetitions: int,
    ancilla_leakage: np.ndarray[Any, np.dtype[np.float64]] | None,
    data_qubit_leakage: np.ndarray[Any, np.dtype[np.float64]] | None,
    fit_ancilla_leakage: np.ndarray[Any, np.dtype[np.float64]] | None,
    survival_rate: np.ndarray,
    ancilla_qubits: list[str],
    data_qubits: list[str],
) -> Figure:
    """Plot the survival rate and the leakage probability of all ancilla and data qubits.

    Args:
        framework: Surface code framework.
        repetitions: Number of repetitions of the experiment.
        ancilla_leakage: Leakage probability for all ancilla qubits and all cycles.
        data_qubit_leakage: Leakage probability for all data qubits.
        fit_ancilla_leakage: Fit leakage probability for all ancilla qubits and all cycles.
        survival_rate: Overall survival rates per cycle.
        ancilla_qubits: List of ancilla qubit names.
        data_qubits: List of data qubit names.

    Returns:
        Matplotlib figure with the survival rate, the data qubit leakage and the ancilla leakage.

    Raises:
        ValueError: If any of ``ancilla_leakage``, ``data_qubit_leakage`` or ``fit_ancilla_leakage`` is None.

    """
    if ancilla_leakage is None or data_qubit_leakage is None or fit_ancilla_leakage is None:
        raise ValueError("None value encountered. No plot is possible.")

    num_of_cycles = ancilla_leakage.shape[1] - 1
    cycle_index = np.arange(0, num_of_cycles + 1)

    fig, axs = plt.subplots(2, 2, figsize=(12, 8))

    axs[0, 0].plot(cycle_index, survival_rate, "-o")
    axs[0, 0].set_ylabel("Success rate")
    axs[0, 0].set_xlabel("QEC cycle count")
    axs[0, 0].set_yscale("log")
    axs[0, 0].set_xlim(-1, num_of_cycles + 1)
    axs[0, 0].set_ylim(1 / repetitions, 1)
    axs[0, 0].grid(linestyle="dashed")

    # data qubit leakage
    data_qubits = [f"{data_qubits[index]}" for index in range(len(data_qubit_leakage))]
    axs[0, 1].bar(data_qubits, data_qubit_leakage)
    axs[0, 1].set_ylabel("Data qubit leakage probability")

    # ancilla qubit leakage
    for index in range(ancilla_leakage.shape[0]):
        ax = axs[1, int(framework.syndrome_index_to_parity[index])]
        leakage_probability = ancilla_leakage[index, :]
        fit_leakage_probability = fit_ancilla_leakage[index, :]
        ax.plot(cycle_index[:-1], leakage_probability[:-1], "o", color=f"C{index + 1}")

        connected_data_num = len(framework.data_connection[index])
        marker = "dashed" if connected_data_num == 2 else "solid"  # dash or solid if stabilizer is weight 2 or 4
        ax.plot(
            cycle_index[:-1],
            fit_leakage_probability[:-1],
            label=f"$A_{index}$ {ancilla_qubits[index]}",
            linestyle=marker,
            color=f"C{index + 1}",
        )

    axs[1, 0].legend()
    axs[1, 1].legend()

    axs[1, 0].grid(linestyle="dashed")
    axs[1, 1].grid(linestyle="dashed")

    axs[1, 0].set_ylabel("Z-type Ancilla leakage Probability")
    axs[1, 1].set_ylabel("X-type Ancilla leakage Probability")

    axs[1, 0].set_xlabel("QEC cycle count")
    axs[1, 1].set_xlabel("QEC cycle count")

    axs[1, 0].set_xticks(np.arange(0, num_of_cycles, max(round(num_of_cycles / 10), 1)))
    axs[1, 1].set_xticks(np.arange(0, num_of_cycles, max(round(num_of_cycles / 10), 1)))

    axs[1, 0].set_xlim(-1, num_of_cycles)
    axs[1, 1].set_xlim(-1, num_of_cycles)

    return fig


def get_ancilla_labels(num_ancilla: int, layout_map: dict[str, str] | None = None) -> dict[int, str]:
    """Get the plot label of every ancilla by its qubit index in the surface code stim circuit.

    Args:
        num_ancilla: Number of ancilla qubits.
        layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name. If None,
            labels the ancillas ``A_i``.

    Returns:
        Mapping from ancilla index to its label.

    """
    return {
        idx: f"{layout_map[f'A_{idx}']} ($A_{{{idx}}}$)" if layout_map else f"$A_{{{idx}}}$"
        for idx in range(num_ancilla)
    }


def plot_iq_results(qubit_state: list, iq_data: list, labels: list[str]) -> Figure:
    """Plot all qubit complex readout results discriminated for three states.

    Ancilla results are collapsed, each subplot contains results for one ancilla and all its measurements.

    Args:
        qubit_state: Array [qubit][cycle][repetition] or [qubit][repetition] containing discriminated qubit states
            ('0', '1' or '2').
        iq_data: Array [qubit][cycle][repetition] or [qubit][repetition] containing complex readout results
            corresponding to the results in "qubit_state".
        labels: List of qubit name.

    Returns:
        Matplotlib figure with complex readout results.

    """
    num_qubit = np.shape(qubit_state)[0]
    fig, axs = plt.subplots(int(np.ceil(num_qubit / 4)), 4, figsize=(12, np.ceil(num_qubit / 4) * 3))
    for qubit in range(num_qubit):
        ax = axs[int(qubit / 4), int(qubit % 4)]
        ax.set_title(labels[qubit])

        all_complex_data = np.array(iq_data[qubit]).ravel()
        state_data_array = np.array(qubit_state[qubit]).ravel()

        for state in [0, 1, 2]:
            _data = all_complex_data[state_data_array == state]
            ax.plot(_data.real, _data.imag, "o", ms=2, color=f"C{state}")

        ax.grid()
        ax.axis("equal")
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)
    return fig


def plot_logical_memory_result(  # noqa: PLR0913
    cycles: list[int],
    constant_error_rate: float,
    error_probability: list[float],
    error_probability_stderr: list[float],
    fitted_error_probability: np.ndarray,
    fitted_simple_error_probability: np.ndarray,
    fit_params: list[float],
    experimental_ler: list[float],
    experimental_ler_stderr: list[float],
    fitted_ler: list[float],
    relevant_index_for_error_rate: int,
) -> Figure:
    """Plot the logical error probability, logical fidelity and logical error rate as a function of QEC cycle count.

    Args:
        cycles: Cycle index, x-axis for experimental points.
        constant_error_rate: Error rate extracted from the regular exponential fit.
        error_probability: Logical error probability experimental results.
        error_probability_stderr: Standard error of experimental logical error probability results.
        fitted_error_probability: Variable exponential fit to the error probability.
        fitted_simple_error_probability: Constant exponential fit to the error probability.
        fit_params: Parameters of the variable exponential fit.
        experimental_ler: List of logical error rate calculated from the experimental data directly.
        experimental_ler_stderr: List of standard error of the experimental logical error rates.
        fitted_ler: Values of logical error rate from the fit at each point.
        relevant_index_for_error_rate: Index of the logical error array to print.

    Returns:
        Matplotlib figure with the three panels.

    """
    experimental_ler_spread = max(experimental_ler) - min(experimental_ler)

    fitted_simple_fidelity = 1 - 2 * fitted_simple_error_probability

    fig, axs = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"$\\epsilon$({cycles[1]}) = {experimental_ler[1]: 0.2e}, "
        f"$\\epsilon$({cycles[relevant_index_for_error_rate]}) = "
        f"{experimental_ler[relevant_index_for_error_rate]: 0.2e} | "
        f"$\\epsilon_{{const}}$ = {constant_error_rate: 0.2e} | "
        f"$\\epsilon_{{var}}(\\infty)$ = {fit_params[0]: 0.2e} "
    )

    axs[0].errorbar(
        cycles, error_probability, yerr=error_probability_stderr, color="r", marker="o", linestyle="", label="data"
    )
    axs[0].plot(cycles, fitted_simple_error_probability, "-", color="k", label="constant fit")
    axs[0].plot(cycles, fitted_error_probability, "--", color="g", label="variable fit")
    axs[0].set_xticks(np.arange(cycles[0], len(cycles) + 2, max(round(len(cycles) / 10), 1)))
    axs[0].grid(linestyle="dashed")
    axs[0].set_xlabel("QEC cycle, r")
    axs[0].set_ylabel("Logical error probability, $p_L$")
    axs[0].legend()

    axs[1].errorbar(
        cycles,
        [1 - 2 * error for error in error_probability],
        yerr=[2 * stderr for stderr in error_probability_stderr],
        color="r",
        marker="o",
        linestyle="",
        label="data",
    )
    axs[1].plot(cycles, fitted_simple_fidelity, "-", color="k", label="constant fit")
    axs[1].plot(cycles, 1 - 2 * fitted_error_probability, "--", color="g", label="variable fit")
    axs[1].set_xticks(np.arange(cycles[0], len(cycles) + 2, max(round(len(cycles) / 10), 1)))
    axs[1].grid(linestyle="dashed")
    axs[1].set_xlabel("QEC cycle, r")
    axs[1].set_ylabel(r"Logical fidelity, $F = 1 - 2p_L$")
    axs[1].set_yscale("log")
    axs[1].legend()

    axs[2].errorbar(
        cycles,
        experimental_ler,
        yerr=experimental_ler_stderr,
        mfc="y",
        mec="r",
        marker="o",
        linestyle="",
        label="calculated, experiment",
    )
    axs[2].hlines(constant_error_rate, cycles[0], cycles[-1], linestyle="-", color="k", label="constant fit")
    axs[2].plot(cycles, fitted_ler, "--", color="g", label="variable fit")
    axs[2].set_xticks(np.arange(cycles[0], len(cycles) + 2, max(round(len(cycles) / 10), 1)))
    axs[2].set_ylim(0, max(experimental_ler) + experimental_ler_spread / 10)
    axs[2].grid(linestyle="dashed")
    axs[2].set_xlabel("QEC cycle, r")
    axs[2].set_ylabel(r"Logical error rate, $\epsilon_d$")
    axs[2].legend()

    plt.tight_layout()

    return fig


def plot_stabilizer_product(stabilizer_product: dict[str, np.ndarray[Any, np.dtype[np.float64]]]) -> Figure:
    """Plot the product of all stabilizers of each basis, one panel per basis.

    Plots the product of all stabilizers of the same kind evolving over the number of cycles. For stability experiments,
    one of these product is a global invariant = 1, so flipping signalizes a measurement error.

    Args:
        stabilizer_product: Dict from stabilizer basis ("X" and/or "Z") to numpy arrays containing stabilizer
           products for all cycles.

    Returns:
        Matplotlib figure with stabilizer flip probabilities.

    """
    num_of_cycles = len(next(iter(stabilizer_product.values())))
    n_basis = len(stabilizer_product)
    fig, axs = plt.subplots(1, n_basis, figsize=(5 * n_basis, 3), sharey=True, squeeze=False)
    cycle_index = np.arange(0, num_of_cycles)

    for ax, (basis, product) in zip(axs[0], stabilizer_product.items(), strict=True):
        ax.plot(
            cycle_index,
            product,
            "o",
            linestyle="solid",
            color="black",
            label=f"{basis}-stabilizers product flips",
        )
        ax.legend()
        ax.grid(linestyle="dashed")
        ax.set_ylabel("Stabilizer product flips")
        ax.set_xlabel("QEC cycle count")
        ax.set_xticks(np.arange(0, num_of_cycles + 1, max(round(num_of_cycles / 10), 1)))
        ax.set_xlim(-1, num_of_cycles + 1)
        ax.set_ylim(0, 0.6)

    return fig


def plot_stability_result(  # noqa: PLR0913
    cycles: list[int],
    error_probability: list[float],
    error_probability_stderr: list[float],
    fitted_rate_1: float,
    fitted_rate_1_stderr: float,
    fitted_a1: float,
    fitted_a1_stderr: float,
    fitted_rate_2: float,
    fitted_rate_2_stderr: float,
    fitted_a2: float,
    fitted_a2_stderr: float,
    fitted_error_probability: np.ndarray,
    fitted_error_probability_err: np.ndarray,
) -> Figure:
    """Plot the stability logical error probability and logical fidelity as a function of QEC cycle count.

    The fit is the double exponential ``p_L(r) = a1 * rate1 ** (-r) + a2 * rate2 ** (-r)``.

    Args:
        cycles: Cycle index, x-axis for experimental points.
        error_probability: Logical error probability experimental results.
        error_probability_stderr: Standard error in error_probability.
        fitted_rate_1: Suppression rate of the first exponential of the fit.
        fitted_rate_1_stderr: Standard error in fitted_rate_1.
        fitted_a1: Amplitude of the first exponential of the fit.
        fitted_a1_stderr: Standard error in fitted_a1.
        fitted_rate_2: Suppression rate of the second exponential of the fit.
        fitted_rate_2_stderr: Standard error in fitted_rate_2.
        fitted_a2: Amplitude of the second exponential of the fit.
        fitted_a2_stderr: Standard error in fitted_a2.
        fitted_error_probability: Double exponential fit to the error probability.
        fitted_error_probability_err: Standard error in fitted_error_probability.

    Returns:
        Matplotlib figure with the logical error probability and logical fidelity.

    """
    fit_fidelity = 1 - 2 * fitted_error_probability
    supptitle = "$fit: p_L(r)=A_{{1}}(\\Lambda_{{1}})^{(-r)}+A_{{2}}(\\Lambda_{{2}})^{(-r)} $"
    supptitle += f"\n  $A_{{1}}$ = {float(fitted_a1): 0.4} $\\pm$ {fitted_a1_stderr: 0.2e}"
    supptitle += f", $\\Lambda_{{1}}$ = {fitted_rate_1: 0.4} $\\pm$ {fitted_rate_1_stderr: 0.2e}"
    supptitle += f"\n $A_{{2}}$ = {fitted_a2: 0.2e} $\\pm$ {fitted_a2_stderr: 0.2e}"
    supptitle += f", $\\Lambda_{{2}}$ = {fitted_rate_2: 0.4} $\\pm$ {fitted_rate_2_stderr: 0.2e}"

    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    fig.suptitle(supptitle)

    axs[0].errorbar(
        cycles,
        error_probability,
        yerr=error_probability_stderr,
        color="r",
        marker="o",
        linestyle="",
        label="data",
    )

    axs[0].plot(cycles, fitted_error_probability, "-", color="C1", label="fit")
    axs[0].fill_between(
        cycles,
        fitted_error_probability - fitted_error_probability_err,
        fitted_error_probability + fitted_error_probability_err,
        color="C1",
        alpha=0.4,
    )
    axs[0].set_xticks(np.arange(cycles[0], max(cycles) + 1, max(round(max(cycles) / 10), 1)))
    axs[0].grid(linestyle="dashed")
    axs[0].set_xlabel("QEC cycle, r")
    axs[0].set_ylabel("Logical error probability, $p_L$")
    axs[0].legend()
    axs[0].set_yscale("log")

    axs[1].errorbar(
        cycles,
        [1 - 2 * error for error in error_probability],
        yerr=[2 * stderr for stderr in error_probability_stderr],
        color="r",
        marker="o",
        linestyle="",
        label="data",
    )
    axs[1].plot(cycles, fit_fidelity, "-", color="C1", label="fit")
    axs[1].fill_between(
        cycles,
        fit_fidelity - 2 * fitted_error_probability_err,
        fit_fidelity + 2 * fitted_error_probability_err,
        color="C1",
        alpha=0.4,
    )
    axs[1].set_xticks(np.arange(cycles[0], max(cycles) + 1, max(round(max(cycles) / 10), 1)))
    axs[1].grid(linestyle="dashed")
    axs[1].set_xlabel("QEC cycle, r")
    axs[1].set_ylabel(r"Logical fidelity, $F = 1 - 2p_L$")
    axs[1].set_yscale("log")
    axs[1].legend()

    plt.tight_layout()
    return fig


def plot_memory_leakage(
    cycles: list[int],
    ancilla_cycles: np.ndarray,
    data_qubit_leakage: dict,
    ancilla_qubit_leakage: dict,
    survival_rate: np.ndarray | None = None,
) -> Figure:
    """Plot leakage of ancilla and data qubits as a function of the QEC cycle.

    Args:
        cycles: Swept numbers of QEC cycles, the x-axis of the data qubit leakage and the survival rate.
        ancilla_cycles: QEC cycle of each ancilla readout, the x-axis of the ancilla leakage.
        data_qubit_leakage: Map from data qubit name to its experimental leakage probability and fit, as
            ``{"leakage_probability": ..., "leakage_probability_fit": ...}``, each along ``cycles``.
        ancilla_qubit_leakage: Map from ancilla qubit name to its experimental leakage probability and fit, as
            ``{"leakage_probability": ..., "leakage_probability_fit": ...}``, each along ``ancilla_cycles``.
        survival_rate: Optionally, the fraction of shots kept by leakage post-selection per entry of ``cycles``, plotted
            in a third panel.

    Returns:
        Matplotlib figure with the data qubit leakage, the ancilla leakage and, if given, the survival rate.

    """
    num_panels = 2 if survival_rate is None else 3
    fig, axs = plt.subplots(1, num_panels, figsize=(5 * num_panels, 5), sharex=True)
    axs[1].sharey(axs[0])

    ax = axs[0]
    for i, qb in enumerate(data_qubit_leakage):
        ax.plot(cycles, data_qubit_leakage[qb]["leakage_probability"], "o", color=f"C{i + 1}")
        ax.plot(
            cycles,
            data_qubit_leakage[qb]["leakage_probability_fit"],
            "-",
            color=f"C{i + 1}",
            label=f"{qb}",
        )
    ax.legend()
    ax.set_xlabel("QEC cycle, $r$")
    ax.set_ylabel(r"$|f\rangle$-state probability, $p_L$")
    ax.set_title(r"Data qubit leakage rate $L$, $p_L(r) = 1-(1-L)^{r}$")
    ax.set_xticks(np.arange(0, max(cycles) + 1, max(round(max(cycles) / 10), 1)))
    ax.grid(linestyle="dashed")

    ax = axs[1]
    for i, qb in enumerate(ancilla_qubit_leakage):
        ax.plot(
            ancilla_cycles,
            ancilla_qubit_leakage[qb]["leakage_probability"],
            "o",
            color=f"C{i + 1}",
        )
        ax.plot(
            ancilla_cycles,
            ancilla_qubit_leakage[qb]["leakage_probability_fit"],
            "-",
            color=f"C{i + 1}",
            label=f"{qb}",
        )
    ax.legend()
    ax.set_xlabel("QEC cycle, $r$")
    ax.set_ylabel(r"$|f\rangle$-state probability, $p_L$")
    ax.set_title(r"Ancilla qubit leakage rate $L$, $p_L(r) = 1-(1-L)^{r}$")
    ax.set_xticks(np.arange(0, max(ancilla_cycles) + 1, max(round(max(ancilla_cycles) / 10), 1)))
    ax.grid(linestyle="dashed")

    if survival_rate is not None:
        ax = axs[2]
        ax.plot(cycles, survival_rate, "-o")
        ax.set_xlabel("Number of QEC cycles, $r$")
        ax.set_ylabel("Shots kept by post-selection")
        ax.set_yscale("log")
        ax.set_title("Kept fraction vs number of cycles")
        ax.grid(linestyle="dashed")

    fig.tight_layout()
    return fig
