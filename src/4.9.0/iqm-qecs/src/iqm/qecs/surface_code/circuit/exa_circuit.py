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

"""Surface code exa circuit utils."""

from collections.abc import Sequence
import logging
from typing import Literal

import numpy as np

from iqm.pulse.builder import ScheduleBuilder
from iqm.pulse.timebox import SchedulingStrategy, TimeBox
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.framework import SurfaceStabilizerType
from iqm.qecs.utils.dd import (
    get_dynamical_decoupling_offsets_for_data_qubits,
    get_dynamical_decoupling_pulses,
)

logger = logging.getLogger(__name__)


def skip_stabilizer(x: int | float, y: int | float, stabilizer_index: int | None) -> bool:
    """Decide if the ancilla should be skipped from the circuit.

    Args:
        x: X coordinates.
        y: Y coordinates.
        stabilizer_index: Stabilizer index. Possible options are 0 or 1.

    Returns:
        True, if the ancilla corresponding to the coordinates should be excluded from the circuit.

    Raises:
        ValueError: If ``stabilizer_index`` is not 0, 1 or None.

    """
    if stabilizer_index not in [0, 1, None]:
        raise ValueError(f"{stabilizer_index} is not a valid stabilizer index. Supported inputs are 0, 1 and None.")

    if stabilizer_index is None:
        return False
    return (x + y) % 2 != stabilizer_index


def generate_ancilla_measurement_circuit(  # noqa: PLR0913
    builder: ScheduleBuilder,
    components: list[str],
    num_ancilla: int,
    dynamical_decoupling: bool,
    dd_gate_sequence: str,
    lru_data: bool,
    lru_ancilla: bool,
    idling_duration: float,
    data_index_to_coords: dict[int, tuple[int, int]],
) -> list[TimeBox]:
    """Get ancilla measurement circuit.

    Args:
        builder: Exa ScheduleBuilder.
        components: List of qubit names.
        num_ancilla: Number of ancilla qubits.
        dynamical_decoupling: Add dynamical decoupling pulse if True.
        dd_gate_sequence: Gate sequence of the dynamical decoupling pulse.
        lru_data: If True, Add leakage reduction unit on data qubits during measurement of ancilla qubit.
            Mutually exclusive with dynamical_decoupling. If `dynamical_decoupling=True` the LRU will not be applied.
        lru_ancilla: If True, Add leakage reduction unit on ancilla qubits after measurement of ancilla qubits.
        idling_duration: Duration of the idling time.
        data_index_to_coords : dictionary that relates the data qubit index to its coordinates in the code.

    Returns:
        An exa circuit list.

    """
    circuit: list = []

    ancilla = components[:num_ancilla]
    data_qubits = components[num_ancilla:]

    barrier = [builder.get_implementation("barrier", components)()]
    measure_pulse = builder.get_implementation("measure", tuple(ancilla))
    measure_ancilla = measure_pulse(feedback_key="reset")

    circuit.extend(barrier)
    circuit.append(measure_ancilla)

    if lru_ancilla:
        ancilla_lru_layer = [builder.get_implementation("lru", (qb,))() for qb in ancilla]
        circuit.append(ancilla_lru_layer)

    if dynamical_decoupling and dd_gate_sequence:
        offsets = get_dynamical_decoupling_offsets_for_data_qubits(data_index_to_coords)
        dd_circuit_layer = get_dynamical_decoupling_pulses(
            builder=builder,
            idling_duration=idling_duration,
            idling_qubits=data_qubits,
            gate_sequence=dd_gate_sequence,
            offsets=offsets,
        )
        # DD pulse on data qubits
        circuit.extend(dd_circuit_layer)
    elif lru_data:
        data_lru_layer = [builder.get_implementation("lru", (qb,))() for qb in data_qubits]

        circuit.extend(data_lru_layer)

    return circuit


def add_initialization_layer(
    builder: ScheduleBuilder,
    circuit: list[TimeBox | list[TimeBox]],
    qubits: list[str],
    initial_gates: dict[int, str],
) -> list[TimeBox]:
    """Add an initialization layer to the exa circuit.

    Args:
        builder: Exa ScheduleBuilder.
        circuit: Circuit object.
        qubits: List of qubits.
        initial_gates: Stim gate name, ``"H"``, ``"H_NXZ"`` or ``"X"``, by qubit index, as given by
            :meth:`.SurfaceFramework.initial_data_gates`.

    Returns:
        A modified exa circuit.

    """
    for qubit_index, gate_str in initial_gates.items():
        if gate_str == "H":
            circuit.append(builder.get_implementation("u", (qubits[qubit_index],))(np.pi / 2, 0, np.pi))
        elif gate_str == "H_NXZ":
            circuit.append(builder.get_implementation("u", (qubits[qubit_index],))(np.pi / 2, np.pi, 0))
        elif gate_str == "X":
            circuit.append(builder.get_implementation("prx", (qubits[qubit_index],))(np.pi, 0))

    return circuit  # type: ignore[return-value]


def generate_stabilizer_circuit(
    builder: ScheduleBuilder,
    framework: SurfaceFramework,
    components: list[str],
    reset_ancilla: bool,
    stabilizer_index: int | None = None,
) -> list[TimeBox]:
    """Get stabilizer circuit without measurement.

    Args:
        builder: Exa ScheduleBuilder.
        framework: Surface code framework class.
        components: List of qubit names.
        reset_ancilla: Apply reset if True.
        stabilizer_index: Stabilizer index. Possible options are 0 or 1.

    Returns:
        An exa circuit list.

    """
    ancilla = components[: framework.number_ancilla()]
    data_qubits = components[framework.number_ancilla() :]
    active_ancilla = []
    for ancilla_index in framework.syndrome_index_to_coords:
        x, y = framework.syndrome_index_to_coords[ancilla_index]
        if skip_stabilizer(x, y, stabilizer_index):
            continue
        active_ancilla.append(ancilla[ancilla_index])

    barrier = [builder.get_implementation("barrier", active_ancilla + data_qubits)()]

    data_hadamard_index = framework.data_hadamard_generation_func()
    cz_index = framework.cz_generation_func()

    stab_circuit: list = []

    # Hadamard on ancilla
    for ancilla_index in framework.syndrome_index_to_coords:
        x, y = framework.syndrome_index_to_coords[ancilla_index]
        if skip_stabilizer(x, y, stabilizer_index):
            continue
        qubit = ancilla[ancilla_index]
        stab_circuit.append(builder.get_implementation("u", (qubit,))(np.pi / 2, 0, np.pi))

    # Stabilizer circuit
    for layer_index in range(4):
        for data_index, loci in data_hadamard_index[layer_index]:
            if skip_stabilizer(loci, 0, stabilizer_index):
                continue
            qubit = data_qubits[data_index]
            stab_circuit.append(builder.get_implementation("u", (qubit,))(np.pi / 2, 0, np.pi))

        stab_circuit.extend(barrier)

        for ancilla_index, data_index in cz_index[layer_index]:
            x, y = framework.syndrome_index_to_coords[ancilla_index]
            if skip_stabilizer(x, y, stabilizer_index):
                continue
            syn_qubit = ancilla[ancilla_index]
            data_qubit = data_qubits[data_index]
            stab_circuit.append(builder.get_implementation("cz", [syn_qubit, data_qubit])())

        stab_circuit.extend(barrier)

    for index, loci in data_hadamard_index[-1]:
        if skip_stabilizer(loci, 0, stabilizer_index):
            continue
        qubit = data_qubits[index]
        stab_circuit.append(builder.get_implementation("u", (qubit,))(np.pi / 2, 0, np.pi))

    # Hadamard on ancilla
    for ancilla_index in framework.syndrome_index_to_coords:
        x, y = framework.syndrome_index_to_coords[ancilla_index]
        if skip_stabilizer(x, y, stabilizer_index):
            continue
        qubit = ancilla[ancilla_index]
        stab_circuit.append(builder.get_implementation("u", (qubit,))(np.pi / 2, 0, np.pi))
        if reset_ancilla:
            stab_circuit.append(
                builder.cc_prx([qubit])(
                    feedback_qubit=qubit,
                    feedback_key="reset",
                    angle=np.pi,
                    phase=np.pi / 2,
                )
            )

    stab_circuit.extend(barrier)

    return stab_circuit


def get_measurement_block_duration(
    builder: ScheduleBuilder,
    components: list[str],
    num_ancilla: int,
    lru_ancilla: bool,
    stabilizer_circuit: list[TimeBox],
) -> float:
    """Calculate the difference between the stabilizer circuit duration with and without the ancilla measurement.

    This difference is relevant for applying Dynamical Decoupling to the data qubits.

    Args:
        builder: Exa ScheduleBuilder.
        components: List of qubit names.
        num_ancilla: Number of ancilla qubits in the code.
        lru_ancilla: If True, Add leakage reduction unit on ancilla qubits after measurement of ancilla qubits.
        stabilizer_circuit: Full stabilizer circuit for all qubits, unscheduled.

    Returns:
        Difference between the stabilizer circuit duration with and without the ancilla measurement.

    """
    measurement_circuit = generate_ancilla_measurement_circuit(
        builder, components, num_ancilla, False, "", False, lru_ancilla, 0.0, {}
    )

    stabilizer_box = TimeBox.composite(stabilizer_circuit)
    duration_circuit = builder.resolve_timebox(stabilizer_box).duration_in_seconds(builder.channels)

    full_cycle_box = TimeBox.composite(measurement_circuit + stabilizer_circuit, scheduling=SchedulingStrategy.ALAP)
    duration_full = builder.resolve_timebox(full_cycle_box).duration_in_seconds(builder.channels)

    return duration_full - duration_circuit


def generate_exa_surface_code_circuit(  # noqa: PLR0913
    group: Sequence[str],
    builder: ScheduleBuilder,
    cycle_count: int,
    code_distance: int,
    initial_state: Literal["0", "1", "+", "-"],
    stabilizer_type: SurfaceStabilizerType,
    reset_ancilla: bool,
    dynamical_decoupling: bool,
    dd_gate_sequence: str,
    lru_data: bool,
    lru_ancilla: bool,
    terminal_measure_gate_name: Literal["measure", "measure_fidelity"],
    experiment_type: str,
) -> TimeBox:
    """Generate full IQM pulse circuit for surface code experiment.

    Args:
        group: Full component layout.
        builder: EXA schedule builder.
        cycle_count: Total surface code QEC cycle.
        code_distance: Distance of the surface code.
        initial_state: Initial state of the surface code.
        stabilizer_type: Stabilizer type of the surface code.
        reset_ancilla: Whether ancilla is being reset.
        dynamical_decoupling: Add dynamical decoupling pulse if True.
        dd_gate_sequence: Gate sequence for the dynamical decoupling pulse.
        lru_data: If True, Add leakage reduction unit on data qubits during measurement of ancilla qubit.
            Mutually exclusive with dynamical_decoupling. If `dynamical_decoupling=True` the LRU will not be applied.
        lru_ancilla: If True, Add leakage reduction unit on ancilla qubits after measurement of ancilla qubits.
        terminal_measure_gate_name: Name of the terminal measurement gate.
        experiment_type: Type of the experiment, affects the lattice and the stabilizers.

    Returns:
        One composite IQM pulse ``TimeBox`` holding the full circuit.

    """
    if lru_data and dynamical_decoupling:
        logger.warning(
            f"LRU on data qubits is {lru_data} and DD pulse is {dynamical_decoupling}."
            f"They are mutually exclusive. LRU on data qubits will not be applied."
        )

    components = list(group)
    framework = SurfaceFramework(
        distance=code_distance,
        initial_state=initial_state,
        stabilizer_type=stabilizer_type,
        experiment=experiment_type,
    )

    measure_basis_gates = framework.data_measured_in_x_basis()
    data_qubits = components[framework.number_ancilla() :]

    # Generate all necessary circuit components
    stabilizer_circuit = generate_stabilizer_circuit(
        builder=builder,
        framework=framework,
        components=components,
        reset_ancilla=reset_ancilla,
    )
    first_stabilizer_circuit = generate_stabilizer_circuit(
        builder=builder, framework=framework, components=components, reset_ancilla=False
    )

    measure_block_duration = get_measurement_block_duration(
        builder, components, framework.number_ancilla(), lru_ancilla, stabilizer_circuit
    )
    ancilla_measure_circuit = generate_ancilla_measurement_circuit(
        builder,
        components,
        framework.number_ancilla(),
        dynamical_decoupling,
        dd_gate_sequence,
        lru_data,
        lru_ancilla,
        measure_block_duration,
        framework.data_index_to_coords,
    )
    measure_all = [builder.get_implementation(terminal_measure_gate_name, tuple(components))()]

    # Initialize the full circuit
    full_circuit: list = []
    full_circuit = add_initialization_layer(builder, full_circuit, data_qubits, framework.initial_data_gates())

    # Add circuit first QEC cycle
    full_circuit.extend(first_stabilizer_circuit)
    full_circuit.extend(ancilla_measure_circuit)

    # Add circuit for rest of the QEC cycles
    for qec_cycle in range(cycle_count - 1):
        # Add stabilizer circuit
        full_circuit.extend(stabilizer_circuit)

        # Add measurement after each QEC cycle except the last cycle
        if qec_cycle != cycle_count - 2:
            full_circuit.extend(ancilla_measure_circuit)

    # Add single qubit gates to rotate the measurement basis
    for data_measure_index in measure_basis_gates:
        full_circuit.append(builder.get_implementation("prx", (data_qubits[data_measure_index],)).ry(-np.pi / 2))

    # Measure all qubits at the end
    full_circuit.extend(measure_all)  # type: ignore[arg-type]

    return TimeBox.composite(full_circuit, scheduling=SchedulingStrategy.ALAP)


def generate_exa_pipeline_surface_code_circuit(  # noqa: PLR0913
    group: Sequence[str],
    builder: ScheduleBuilder,
    cycle_count: int,
    code_distance: int,
    initial_state: Literal["0", "1", "+", "-"],
    stabilizer_type: SurfaceStabilizerType,
    reset_ancilla: bool,
    terminal_measure_gate_name: Literal["measure", "measure_fidelity"],
    experiment_type: str,
) -> TimeBox:
    """Generate full IQM pulse circuit for pipeline surface code experiment.

    Args:
        group: Full component layout.
        builder: EXA schedule builder.
        cycle_count: Total surface code QEC cycle.
        code_distance: Distance of the surface code.
        initial_state: Initial state of the surface code.
        stabilizer_type: Stabilizer type of the surface code.
        reset_ancilla: Whether ancilla is being reset.
        terminal_measure_gate_name: Name of the terminal measurement gate.
        experiment_type: Type of the experiment, affects the lattice and the stabilizers.

    Returns:
        One composite IQM pulse ``TimeBox`` holding the full circuit.

    """
    components = list(group)
    framework = SurfaceFramework(
        distance=code_distance,
        initial_state=initial_state,
        stabilizer_type=stabilizer_type,
        experiment=experiment_type,
    )

    measure_basis_gates = framework.data_measured_in_x_basis()
    ancilla = components[: framework.number_ancilla()]
    data = components[framework.number_ancilla() :]
    x_ancilla = []
    z_ancilla = []
    for ancilla_index, coordinates in framework.syndrome_index_to_coords.items():
        if sum(coordinates) % 2 == 0:
            z_ancilla.append(ancilla[ancilla_index])
        else:
            x_ancilla.append(ancilla[ancilla_index])

    # Generate all necessary circuit components
    barrier = [builder.get_implementation("barrier", components)()]
    ancilla_barrier = [builder.get_implementation("barrier", ancilla)()]

    measure_x = ancilla_barrier + [builder.get_implementation("measure", tuple(x_ancilla))(feedback_key="reset")]
    measure_z = ancilla_barrier + [builder.get_implementation("measure", tuple(z_ancilla))(feedback_key="reset")]
    measure_data_measure_z = [builder.get_implementation(terminal_measure_gate_name, tuple(z_ancilla + data))()]

    first_z_stabilizer_circuit = generate_stabilizer_circuit(builder, framework, components, False, stabilizer_index=0)
    first_x_stabilizer_circuit = generate_stabilizer_circuit(builder, framework, components, False, stabilizer_index=1)
    z_stabilizer_circuit = generate_stabilizer_circuit(
        builder, framework, components, reset_ancilla, stabilizer_index=0
    )
    x_stabilizer_circuit = generate_stabilizer_circuit(
        builder, framework, components, reset_ancilla, stabilizer_index=1
    )

    # Initialize the full circuit
    full_circuit: list = []
    full_circuit = add_initialization_layer(builder, full_circuit, data, framework.initial_data_gates())

    # Add circuit first QEC cycle
    full_circuit.extend(first_x_stabilizer_circuit)
    full_circuit.extend(measure_x)  # type: ignore[arg-type]
    full_circuit.extend(first_z_stabilizer_circuit)
    full_circuit.extend(measure_z)  # type: ignore[arg-type]

    # Add circuit for rest of the QEC cycles
    for qec_cycle in range(cycle_count - 1):
        full_circuit.extend(x_stabilizer_circuit)
        # Add measurement after each QEC cycle except the last cycle
        full_circuit.extend(measure_x)  # type: ignore[arg-type]
        full_circuit.extend(z_stabilizer_circuit)

        # Add measurement after each QEC cycle except the last cycle
        if qec_cycle != cycle_count - 2:
            full_circuit.extend(measure_z)  # type: ignore[arg-type]

    for data_measure_index in measure_basis_gates:
        full_circuit.append(builder.get_implementation("prx", (data[data_measure_index],)).ry(-np.pi / 2))

    full_circuit.extend(barrier)  # type: ignore[arg-type]
    full_circuit.extend(measure_data_measure_z)  # type: ignore[arg-type]

    return TimeBox.composite(full_circuit, scheduling=SchedulingStrategy.ALAP)
