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

"""Experiment for measuring single shot readout in g, e, f states."""

import logging

from exa.common.data import Parameter, Setting, SettingNode, Sweep
from exa.common.sweep import Sweeps
from exa.core import ChipTopology, Experiment, ExperimentOptions
from exa.core.analyze_result import AnalyzeResult, PlotDefinition, wrap_mpl_plot
from exa.core.experiment_definitions import (
    ParallelGroup,
    ReadoutMode,
    ReadoutProgrammingMode,
)
from exa.core.multistate_classifier import CLASSIFIERS, MultiStateClassifierOptions
from exa.core.multistate_classifier.parameters import get_uncorrected_state_label
from exa.core.observation import LocalObservation
from exa.core.plotting import figure_helper
from exa.core.readout_helpers import get_measure_gate_name
from iqm.cpc.core.run_result import RunResult
from iqm.pulse.builder import ScheduleBuilder
from iqm.pulse.timebox import TimeBox
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)


def three_ssro_circuit(
    group: tuple[str, ...],
    builder: ScheduleBuilder,
    pi_pulse_index: int,
    herald_wait: float = 0.0,
) -> TimeBox:
    """Create a pulse schedule to use in a single shot readout experiment.

    In case of heralding, the schedule is::

        readout: | pulse 0 | wait ringdown |           wait            | pulse 1
        drive:   |      herald_wait        | ge pi pulse | ef pi pulse |

    Args:
        group: The qubit for which the circuit is generated.
        builder: The schedule builder.
        pi_pulse_index: The final level after the drive pulse.
        herald_wait: Duration to wait for the herald operation. If 0, no wait is inserted.

    Returns:
        The single-shot readout circuit as a list of nested time boxes containing schedules.

    """
    qubit = group[0]
    ge_rotation = 0.0 if pi_pulse_index == 0 else np.pi
    ef_rotation = 0.0 if pi_pulse_index != 2 else np.pi
    boxes = []
    if herald_wait != 0.0:
        boxes += [builder.wait([qubit], herald_wait, rounding=True)]
    boxes += [builder.get_implementation("prx", [qubit]).rx(ge_rotation)]
    boxes += [builder.get_implementation("prx_12", [qubit]).rx(ef_rotation)]

    return TimeBox.composite(boxes).set_alap()


EXCITE_LEVEL = Parameter("pi_pulse_index", "Excited level of qubits", "")
"""Excited state enabled."""


def three_level_ssro_sweeps(group: tuple[str, ...], chip_topology: ChipTopology, settings: SettingNode) -> Sweeps:
    """Creates a sweep over `EXCITE_LEVEL` for a single qubit.

    Args:
        group: The qubit for which the sweep is generated.
        chip_topology: The chip topology.
        settings: The Settings tree.

    Returns:
        Sweep over the integer list `EXCITE_LEVEL`.

    """
    return [(Sweep(parameter=EXCITE_LEVEL, data=[0, 1, 2]),)]


def analyze_three_level_ssro(
    group: tuple[str, ...],
    run_result: RunResult,
    settings: SettingNode,
) -> AnalyzeResult:
    """Calculates the fidelity and corrected fidelity of the three-level single shot readout experiment.

    The analysis calls function to analyze each qubit. In case of extra sweeps, the observations will be removed from
    the :class:`AnalyzeResult`, and saved in the dataset. The plots are generated for 0 and 1 extra sweep.

    Args:
        group: Component group.
        run_result: RunResult.
        settings: Experiment settings.

    """
    dataset = run_result.dataset
    extra_sweep_labels = [
        i for i in dataset[f"{group[0]}_readout_single_shot"].dims if i not in ["repetitions", "pi_pulse_index"]
    ]
    observations: list[LocalObservation] = []
    plots: dict[str, PlotDefinition] = {}

    _analyze_one_qubit(
        run_result,
        group,
        settings,
        extra_sweep_labels,
        observations,
        plots,
    )

    if extra_sweep_labels:
        # Remove observations if extra sweeps presented in the run.
        return AnalyzeResult(run_result, observations=[], plots=plots)
    return AnalyzeResult(run_result, observations=observations, plots=plots)


class ThreeLevelSSROOptions(ExperimentOptions):
    """Options to control the behavior of a single shot experiment."""

    herald_ringdown_delay: float = 0
    """If heralding is used, this duration (in seconds) is inserted between the herald pulse and the drive pulses."""
    classifier: str = MultiStateClassifierOptions.DistanceClassifier.name
    """Classifier for three states readout. Can be DistanceClassifier, LDAClassifier or SVMClassifier."""


class ThreeLevelSSRO(Experiment):
    """Experiment for measuring fidelity of readout assignment.

    In this three levels single shot readout experiment, three consecutive pulse sequences will be sent to QPU:
        1, Zero pi-pulse and readout.
        2, A pi-pulse and readout, which leaves qubits at e state.
        3, Two pi-pulses and readout, which leaves qubits at f state.

    After that, a three-states classifier is applied on the single-shot readout data.
    """

    name = "three_level_SSRO"
    default_label = "Single-shot readout with 3 levels"
    default_options = ThreeLevelSSROOptions(
        readout_mode="single_shot",
        repetitions=5_000,
        readout_programming_mode=ReadoutProgrammingMode.CLASSIC.value,
        used_measure_operations={"terminal": "measure_012", "heralding": "measure", "reset_at_end": "measure"},
    )
    options: ThreeLevelSSROOptions
    parallel_group = ParallelGroup.SINGLES
    default_sweep_generation_function = staticmethod(three_level_ssro_sweeps)
    default_analyze_function = staticmethod(analyze_three_level_ssro)
    default_circuit_generation_function = staticmethod(three_ssro_circuit)

    def get_default_circuit_settings(self) -> list[Setting]:
        return [EXCITE_LEVEL.set(0), Parameter("herald_wait", "Herald wait time", "s").set(0.0)]

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        """Modify settings for single shot readout.

        Args:
            qubits: Qubits for which the settings are generated.
            couplers: -.
            settings: The original settings to mutate.

        """
        if self.options.readout_mode != ReadoutMode.SINGLE_SHOT.value:
            logger.warning(
                "SSRO is only meant to run with the 'single_shot' readout mode, got %s.", self.options.readout_mode
            )
        settings.stages.circuit_generation.circuit.herald_wait = self.options.herald_ringdown_delay


def _analyze_one_qubit(
    run_result: RunResult,
    group: tuple[str, ...],
    settings: SettingNode,
    extra_sweep_labels: list,
    observations: list[LocalObservation],
    plots: dict[str, PlotDefinition],
) -> None:
    """Analysis function for three states readout.

    Args:
        run_result: RunResult object.
        group: The qubit names.
        settings: Settings.
        extra_sweep_labels: List of labels for extra sweeps.
        observations: List of observations.
        plots: Dictionary of plots.

    """
    sweep_point_data = run_result.dataset
    qubit = group[0]

    qubit_parameter_mapping = {qubit: f"{qubit}_readout_single_shot"}

    measure_gate_name = get_measure_gate_name(run_result.run_definition.options)
    classifier = CLASSIFIERS[run_result.run_definition.options["classifier"]]()
    classifier_parameters = classifier.calibrate_with_data(
        sweep_point_data, qubit_parameter_mapping, settings, measure_gate_name
    )

    sweep_point_data[f"{qubit}_readout_fidelity"] = (
        sum(
            sweep_point_data[get_uncorrected_state_label(qubit, index)].sel(pi_pulse_index=index) for index in [0, 1, 2]
        )
        / 3
    )
    sweep_point_data[f"{qubit}_readout_fidelity"].attrs = {}  # Remove the attrs to correct the plotting labels

    if not extra_sweep_labels:
        plots[qubit] = PlotDefinition(
            wrap_mpl_plot(_plot_qubit_iq),
            {
                "qubit": qubit,
                "ds_sel": {},
                "title": qubit,
            },
        )
    elif len(extra_sweep_labels) == 1:
        extra_sweep_label = extra_sweep_labels[0]
        dataset_selection_dict = {extra_sweep_label: sweep_point_data.coords[extra_sweep_label].values}
        plots[qubit + f", {dataset_selection_dict}"] = PlotDefinition(
            wrap_mpl_plot(_plot_1d_sweep),
            {
                "qubit": qubit,
                "extra_sweep_label": extra_sweep_label,
                "title": f"{qubit} fidelity plot",
            },
        )

    classifier_path = (
        f"{settings.get_gate_properties_for_locus(measure_gate_name, qubit).path}.classifier.{classifier.name}"
    )
    for key, value in classifier_parameters.items():
        param = key.rsplit(".", 1)[-1]
        da_dims = sweep_point_data[f"{qubit}_readout_fidelity"].dims
        da_dims += ("row", "col") if param.endswith("inverse_assignment_error") else ()

        param_da = xr.DataArray(data=value, name=key, dims=da_dims)
        sweep_point_data.update({key: param_da})
        observations.extend(
            [
                LocalObservation.create(
                    dut_field=f"{classifier_path}.{param}",
                    value=complex(value) if not np.shape(value) else value,  # Save complex value for classifier.
                    unit="",
                    run_id=run_result.run_definition.run_id,
                )
            ]
        )
    # save the RO phase these classifier values were obtained with.
    # TODO: probably not needed once the recalibration graph logic is fixed so that measure_012 is always calibrated
    # with new "gates.*" observations and this ends up in the calibration set.
    gate_node = settings.get_gate_node_for_locus(measure_gate_name, qubit)
    observations.extend(
        [
            LocalObservation.create(
                dut_field=gate_node.phase.path,
                value=gate_node.phase.value,
                unit="",
                run_id=run_result.run_definition.run_id,
            )
        ]
    )


def _plot_qubit_iq(run_result: RunResult, qubit: str, ds_sel: dict, title: str = "") -> plt.Figure:
    """Plot IQ clouds of data.

    Args:
        run_result: Run result.
        qubit: Qubit to plot.
        ds_sel: Selected indexes.
        title: Title for the plot.

    """
    data = run_result.dataset.sel(ds_sel)
    fig, axs = plt.subplots(2, figsize=(6, 8))
    exa_title = figure_helper.generate_figure_title(run_result.run_definition)
    fig.suptitle(f"{exa_title}\n({title})")

    for i in [0, 1, 2]:
        state_data = data.sel({"pi_pulse_index": i})
        axs[0].plot(
            state_data[f"{qubit}_readout_single_shot"].real,
            state_data[f"{qubit}_readout_single_shot"].imag,
            ".",
            label=f"prepare |{i}>",
            color=f"C{i}",
            alpha=0.5,
        )
    axs[0].legend()

    all_complex_data = data[f"{qubit}_readout_single_shot"].values.ravel()
    state_data_array = data[f"{qubit}_state"].values.ravel()

    for i in [0, 1, 2]:
        _data = all_complex_data[state_data_array == i]
        axs[1].plot(
            _data.real,
            _data.imag,
            ".",
            label=f"|{i}> - {data[get_uncorrected_state_label(qubit, i)].sel(pi_pulse_index=i).data}.",
        )
    axs[1].legend(title="Correct assignment probability")
    plt.tight_layout()
    axs[0].axis("equal")
    axs[1].axis("equal")

    return fig


def _plot_1d_sweep(run_result: RunResult, qubit: str, extra_sweep_label: str, title: str = "") -> plt.Figure:  # noqa: D417
    """Plot fidelity versus 1D sweep parameter.

    Args:
        run_result: Run result.
        qubit: Qubit to plot.
        title: Title for the plot.

    """
    run_definition = run_result.run_definition
    fig, axs = plt.subplots(1, figsize=(6, 5))

    fig.suptitle(f"{run_definition.sweep_definition.dut_label}\n Runid:{run_definition.run_id}\n{title}")

    for idx, state in enumerate([0, 1, 2, None]):
        state_label = f"{qubit}_readout_fidelity" if state is None else get_uncorrected_state_label(qubit, state)
        state_fidelity_data = run_result.dataset[state_label]
        line_style_fid = "-"
        state_note = "avg fid"
        if state is not None:
            state_fidelity_data = state_fidelity_data.sel({"pi_pulse_index": state})
            line_style_fid = "--"
            state_note = f"state {state}"
        state_fidelity_data.plot(ax=axs, ls=line_style_fid)  # type: ignore[call-arg]
        max_value = max(state_fidelity_data)
        max_value_x = max_value[extra_sweep_label].values
        plt.scatter(max_value_x, max_value, label=f"Best loc {state_note}: {max_value_x:.5f}", color=f"C{idx}")

    plt.legend()
    plt.tight_layout()

    return fig
