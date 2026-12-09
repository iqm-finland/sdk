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

"""Exa experiment of the surface code experiment."""

from collections.abc import Callable
import logging
from typing import Literal

from matplotlib.figure import Figure
import matplotlib.pyplot as plt

from exa.common.data import Setting, SettingNode, Sweep
from exa.common.qcm_data import ChipTopology
from exa.core import Experiment
from exa.core.experiment_definitions import (
    ComponentGrouping,
    ComponentGroupingMode,
    ParallelGroup,
    QPUType,
    Sweeps,
)
from iqm.pulse.timebox import TimeBox
from iqm.qecs.enums import LogicalState
from iqm.qecs.experiments.analysis_helpers.exa_plots import _get_code_label, plot_code_on_qpu
from iqm.qecs.experiments.settings_utils import add_leakage_classifier, add_qec_error_model_observations
from iqm.qecs.parameters import (
    CLASSIFIER,
    CODE_DISTANCE,
    CYCLE_COUNT,
    DD_GATE_SEQUENCE,
    DETECT_LEAKAGE,
    DYNAMICAL_DECOUPLING,
    EXPERIMENT_TYPE,
    INITIAL_STATE,
    LRU_ANCILLA,
    LRU_DATA,
    PIPELINE,
    QUBIT_INDEX_A_0,
    QUBIT_INDEX_D_0,
    QUBIT_INDEX_D_1,
    RESET_ANCILLA,
    STABILIZER_TYPE,
    TERMINAL_MEASURE,
    StabilizerCodeOptions,
    StabilizerCodeSweepOptions,
)
from iqm.qecs.surface_code.circuit.exa_circuit import (
    generate_exa_pipeline_surface_code_circuit,
    generate_exa_surface_code_circuit,
)
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.analysis import (
    add_layout_additional_run_properties,
    analyze_exa_logical_memory,
    analyze_exa_logical_stability,
    analyze_exa_surface_code,
    get_code_on_qpu_kwargs,
    get_layout_map,
)
from iqm.qecs.surface_code.utils.framework import SurfaceExperimentType
from iqm.qecs.surface_code.utils.layout import process_surface_code_layout, validate_surface_code_components
from iqm.qecs.utils.visualize import plot_codes
from iqm.station_control.interface.models import RunDefinition

logger = logging.getLogger(__name__)


def check_initial_state_compatible(initial_state: Literal["0", "1", "+", "-"], experiment_type: str) -> None:
    """Check if the experiment being run is stability and if the basis is compatible."""
    experiment = SurfaceExperimentType(experiment_type)
    if experiment == SurfaceExperimentType.MEMORY:
        return
    basis = LogicalState(initial_state).basis
    if experiment.value[-1].upper() == basis:
        logger.warning(
            f"Set to run {experiment.value} experiment with initial state in the {basis} basis."
            f" Initial state for stability needs to be different than the stability basis, otherwise the"
            f" results will be meaningless. Adjust the experiment options to avoid it."
        )


def cycle_count_sweep(
    components: ComponentGrouping,
    chip_topology: ChipTopology,
    settings: SettingNode,
    cycle_count: int,
    cycle_start: int,
    cycle_step: int,
) -> Sweeps:
    """Get the default sweeps for QEC cycle count.

    Args:
        components: List of qubit names.
        chip_topology: The chip topology.
        settings: The settings tree.
        cycle_count: Max number of cycle in the QEC experiment.
        cycle_start: First cycle count in the sweep.
        cycle_step: Step size of the cycle count sweep.

    Returns:
        The default sweeps with different QEC cycle count.

    """
    cycles = list(range(cycle_start, cycle_count + 1, cycle_step))

    cycle_sweep = Sweep(parameter=CYCLE_COUNT, data=cycles)
    return [cycle_sweep]


class EXASurfaceCode(Experiment):
    """EXA experiment for repeated surface code QEC cycle.

    Uses the rotated surface code as introduced in :cite:`Horsman2012Lattice`.
    """

    name = "surface_code"
    default_label = "Surface Code"
    options: StabilizerCodeOptions
    """Experiment options in effect for this instance."""
    default_options = StabilizerCodeOptions(experiment_type=SurfaceExperimentType.MEMORY)
    default_analyze_function = staticmethod(analyze_exa_surface_code)
    allowed_qpu_types = [QPUType.CRYSTAL]
    parallel_group = ParallelGroup.COLORED_GROUPS

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        """Add the three-state classifier when ``detect_leakage`` is set, then load the error-model observations."""
        if self.options.detect_leakage:
            add_leakage_classifier(
                settings,
                qubits,
                self.options.classifier,
                self.options.readout_mode,
                self.options.used_measure_operations["terminal"],
            )
        add_qec_error_model_observations(settings, self.observation_handler, self.chip_topology, qubits)

    def get_default_circuit_settings(self) -> list[Setting]:
        """Add default circuit settings."""
        experiment_type = self.options.experiment_type
        if isinstance(experiment_type, SurfaceExperimentType):
            experiment_type = experiment_type.value
        elif experiment_type is None:
            experiment_type = "memory"
        default_settings = [
            Setting(CYCLE_COUNT, self.options.cycle_count),
            Setting(CODE_DISTANCE, self.options.code_distance),
            Setting(CLASSIFIER, self.options.classifier),
            Setting(DETECT_LEAKAGE, self.options.detect_leakage),
            Setting(INITIAL_STATE, self.options.initial_state),
            Setting(RESET_ANCILLA, self.options.reset_ancilla),
            Setting(PIPELINE, self.options.pipeline),
            Setting(DYNAMICAL_DECOUPLING, self.options.dynamical_decoupling),
            Setting(DD_GATE_SEQUENCE, self.options.dd_gate_sequence),
            Setting(LRU_DATA, self.options.lru_data),
            Setting(LRU_ANCILLA, self.options.lru_ancilla),
            Setting(QUBIT_INDEX_A_0, self.options.qubit_index_a_0),
            Setting(QUBIT_INDEX_D_0, self.options.qubit_index_d_0),
            Setting(QUBIT_INDEX_D_1, self.options.qubit_index_d_1),
            Setting(TERMINAL_MEASURE, self.options.used_measure_operations["terminal"]),
            Setting(EXPERIMENT_TYPE, experiment_type),
            Setting(STABILIZER_TYPE, self.options.stabilizer_type),
        ]
        check_initial_state_compatible(self.options.initial_state, experiment_type)
        return default_settings

    def get_default_circuit_generation_function(self) -> Callable[..., TimeBox]:
        """The default circuit generation function for the ``EXASurfaceCode`` experiment.

        Returns:
            Circuit generation function for surface code. If pipeline is True, returns a function for generating
            pipeline circuit; otherwise, returns a function for generating maximally parallel circuits.

        """
        if self.options.pipeline:
            return generate_exa_pipeline_surface_code_circuit
        return generate_exa_surface_code_circuit

    def process_run_components(
        self,
        components: ComponentGrouping,
        settings: SettingNode | None = None,
    ) -> tuple[ComponentGrouping, list[str] | dict[str, list[str]]]:
        """Process `components` and `subscribed_components` inputs given by the user into runnable components.

        This experiment involves determining a suitable layout for running the surface code. If no components are
        specified, it will identify a layout from full connection graph of the chip. If a non-zero component list
        is provided, it will instead optimize the layout to maximize overlap with the given components.

        Args:
            components: The components given as the run argument by the user.
            settings: Settings to set before sweeping. Defaults to `None` if settings are not needed to process run
                components.

        Returns:
            Processed run components and the subscribed_components.

        """
        if not components or components.grouping_mode == ComponentGroupingMode.LIST:
            return process_surface_code_layout(components, self.chip_topology, self.options)
        if components.grouping_mode == ComponentGroupingMode.GROUP:
            components = ComponentGrouping([components.to_list()])  # type: ignore[arg-type]
        validate_surface_code_components(components, self.chip_topology, self.options)
        return components, self.options.subscribed_components or components.flatten()

    def make_final_mutations(self, run: RunDefinition) -> None:
        """Add necessary additional run properties."""
        add_layout_additional_run_properties(run)

    def plot_code(self) -> Figure:
        """Plot the code of this experiment in an abstract 2D coordinate system.

        Returns:
            Matplotlib figure.

        """
        framework = SurfaceFramework(
            distance=self.options.code_distance,
            initial_state=self.options.initial_state,
            stabilizer_type=self.options.stabilizer_type,
            experiment=self.options.experiment_type,
        )
        fig, _ = plot_codes([framework.code], title=_get_code_label(framework.code, self.options.initial_state))
        # Created through pyplot so Jupyter's inline backend is active and renders the returned figure, closed so
        # the end-of-cell flush does not render it a second time.
        plt.close(fig)
        return fig

    def plot_code_on_qpu(self) -> Figure:
        """Plot the layout a run without components would use on the QPU, without running.

        The layout is chosen from the ``qubit_index_a_0``, ``qubit_index_d_0`` and ``qubit_index_d_1`` anchor options.

        Returns:
            Matplotlib figure.

        """
        grouping, _ = process_surface_code_layout([], self.chip_topology, self.options)
        framework = SurfaceFramework(
            distance=self.options.code_distance,
            initial_state=self.options.initial_state,
            stabilizer_type=self.options.stabilizer_type,
            experiment=self.options.experiment_type,
        )
        layout_map = get_layout_map(list(grouping[0][0]), framework)
        return plot_code_on_qpu(self.configuration.dut_label, **get_code_on_qpu_kwargs(framework, layout_map))


class EXASurfaceCodeMemory(EXASurfaceCode):
    """EXA experiment for logical surface code memory."""

    name = "surface_code_memory"
    default_label = "Surface Code Memory"
    options: StabilizerCodeSweepOptions
    default_options = StabilizerCodeSweepOptions(experiment_type=SurfaceExperimentType.MEMORY)
    default_sweep_generation_function = staticmethod(cycle_count_sweep)
    default_analyze_function = staticmethod(analyze_exa_logical_memory)  # type: ignore[assignment]


class EXASurfaceCodeStability(EXASurfaceCode):
    """EXA experiment for logical surface code stability, based on :cite:`Gidney2022stability`."""

    name = "surface_code_stability"
    default_label = "Surface Code Stability"
    default_sweep_generation_function = staticmethod(cycle_count_sweep)
    default_analyze_function = staticmethod(analyze_exa_logical_stability)  # type: ignore[assignment]
    options: StabilizerCodeSweepOptions
    default_options = StabilizerCodeSweepOptions(
        experiment_type=SurfaceExperimentType.STABILITY_Z.value, initial_state="+"
    )
