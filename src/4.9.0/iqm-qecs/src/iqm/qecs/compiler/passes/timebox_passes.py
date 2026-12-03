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

"""Compile Stim to TimeBox."""

from collections import defaultdict
from typing import Any, Literal

import numpy as np
import stim

from iqm.cpc.core.config import ComponentGrouping
from iqm.pulse.builder import ScheduleBuilder
from iqm.pulse.gates.u import CLIFFORDS_TO_EULER_DECOMPOSITION
from iqm.pulse.timebox import TimeBox
from iqm.qecs.compiler.constants import (
    STIM_ANNOTATIONS,
    STIM_SINGLE_QUBIT_GATES,
)
from iqm.qecs.utils.dd import (
    get_dynamical_decoupling_offsets_for_data_qubits,
    get_dynamical_decoupling_pulses,
)
from iqm.qecs.utils.layout import (
    get_physical_locus_from_stim_coords,
)


def stim_to_timebox(
    circuit: stim.Circuit,
    components: ComponentGrouping,
    builder: ScheduleBuilder,
    context: dict[str, Any],
    dynamical_decoupling: bool = False,
    dd_gate_sequence: str = "XX",
    terminal_measure_gate_name: Literal["measure", "measure_fidelity"] = "measure_fidelity",
) -> list[TimeBox]:
    """Parse the Stim Circuit into layers of TimeBoxes, maintaining the tick structure.

    Combine these TimeBoxes into the final TimeBox, and stash the scheduled duration of each layer into the context,
    from which analysis adds the idling noise to the circuit, see
    :func:`~iqm.qecs.experiments.analysis_helpers.noisy_circuit.get_noisy_circuit`.

    .. note::
        If the input Stim Circuit contains a CZSWAP gate, it will be parsed into an IQM-native MOVE gate. Those
        gates are not exactly the same, but it is a way to allow MOVE gates to be added to the circuit. Remember
        to never act with MOVE/CZSWAP on the ``|11>`` state (without noise).

    Args:
        circuit: The Stim circuit, transpiled to IQM and without noise.
        components: Physical components to execute the circuit on, as mapped by
            :func:`.map_stim_circuit_to_components`. Could be a simple list or a list of tuples, resulting in
            several experiments, mapping the same circuit to several component sets.
        builder: Schedule Builder, the source of the gate calibration information.
        context: Full context dict to add the layer durations to.
        dynamical_decoupling: Whether to add dynamical decoupling.
        dd_gate_sequence: What dynamical decoupling to add.
        terminal_measure_gate_name: Name of the gate used for terminal measurement, "measure" or "measure_fidelity".

    Returns:
        List of TimeBoxes, each corresponding to the stim Circuit compiled onto one component group. Adds the
        scheduled duration of each layer of the circuit, in seconds and one per ``TICK``, to the context dict
        under "layer_durations", keyed by the physical locus.

    """
    context["layer_durations"] = {}

    boxes = []
    for color in components:
        color_box = TimeBox.composite([]).set_alap()
        for group in color:
            box, layer_durations = _stim_to_timebox_layers(
                circuit,
                group,
                builder,
                dynamical_decoupling=dynamical_decoupling,
                dd_gate_sequence=dd_gate_sequence,
                terminal_measure_gate_name=terminal_measure_gate_name,
            )
            locus_string = get_physical_locus_from_stim_coords(group, circuit)
            context["layer_durations"][locus_string] = [round(duration, 12) for duration in layer_durations]
            color_box += box
        boxes.append(color_box)

    return boxes


def _parse_stim_to_timeboxes(
    tick: tuple[str, ...], group: tuple[str, ...], builder: ScheduleBuilder, **kwargs: Any
) -> tuple[list[TimeBox | list[TimeBox]], set[int]]:
    """Perform the actual conversion of the Stim Circuit to TimeBox.

    The instructions have been converted into strings for caching, and correspond to all the instructions in the
    single tick, excluding any control flow instructions. Thus every single one corresponds to a gate or quantum
    operation.

    Args:
        tick: Collection of strings representing stim instructions within a single tick.
        group: Physical qubits.
        builder: Schedule builder.
        kwargs: Additional keyword arguments, here used for deciding whether the passive or active reset is to be
            added.

    Returns:
        Pulse level boxes and set of idling qubits.

    """
    instructions = [stim.CircuitInstruction(_inst_str) for _inst_str in tick]
    measurement = False
    measure_qubits: dict[str, list[int]] = {"final": [], "midcircuit": [], "reset": []}

    boxes: list[TimeBox | list[TimeBox]] = []
    _idle: set[int] = set()
    active: set[str] = set()

    for _inst in instructions:
        if _inst.name == "I":
            # later we can check inst.tag to execute something else, like an LRU or a wait etc.
            continue

        values = [target.qubit_value for target in _inst.targets_copy()]
        active |= {group[idx] for idx in values}

        if _inst.name in ("M", "MR"):
            measurement = True

        if _inst.name == "M" and _inst.tag == "final":
            measure_qubits["final"].extend(values)
            continue

        elif _inst.name == "M":
            measure_qubits["midcircuit"].extend(values)
            continue

        elif _inst.name == "MR":
            measure_qubits["reset"].extend(values)
            continue

        if measurement:
            raise ValueError(
                f"Stim transpilation failure: measurements and non-measurements not allowed in the same "
                f"tick, but {_inst.name} is not a measurement."
            )

        if _inst.name in STIM_SINGLE_QUBIT_GATES:
            boxes.extend(
                [
                    builder.get_implementation("u", [group[target.qubit_value]])(
                        *CLIFFORDS_TO_EULER_DECOMPOSITION[_inst.name.lower()]
                    )
                    for target in _inst.targets_copy()
                ]
            )

        elif _inst.name in ("CZ", "CZSWAP"):
            # The "move" gate is not actually a "CZSWAP", because it is not defined on the full two-qubit subspace,
            # but only on |00>, |01>, |10> in a general case. However, in case of acting on two qubits, it is
            # ideally a CZSWAP. Still, care must be taken to not act with this gate on the |11> state in the noiseless
            # circuit. This is why there is an option in an earlier pass to not allow CZSWAP to remain in the circuit.
            iqm_gate = "cz" if _inst.name == "CZ" else "move"
            for pair in _inst.target_groups():
                idx, jdx = pair[0].qubit_value, pair[1].qubit_value
                sorted_indices = sorted([idx, jdx])

                tqb_factory = builder.get_implementation(iqm_gate, (group[sorted_indices[0]], group[sorted_indices[1]]))
                boxes.append(tqb_factory())

        boxes.append(builder.get_implementation("barrier", list(active))())

    if measurement:
        boxes, _idle = _add_measurements(group, builder, boxes, measure_qubits, **kwargs)

    return boxes, _idle


def _add_measurements(
    group: tuple[str, ...],
    builder: ScheduleBuilder,
    boxes: list[TimeBox | list[TimeBox]],
    measure_qubits: dict[str, list[int]],
    **kwargs: Any,
) -> tuple[list[TimeBox | list[TimeBox]], set[int]]:
    """Add measurements to the TimeBox.

    Modifies the TimeBox by adding measurements. If any of the qubits need either an active reset or a midcircuit
    measurement, uses "measure" operation. Otherwise uses the terminal measure operation. The measurement key is
    equal to the number of measurements done in the stim circuit so far, to help with disentangling the data.
    This number is then incremented by one for each measured qubit.

    The measurements are added like this to take explicit control of multiplexing and align all the measurements ASAP.

    Args:
        group: Physical qubits.
        builder: Schedule builder.
        box: Box to add measurements  to.
        measure_qubits: Dictionary mapping type of measurement to qubit indices.
        kwargs: Additional keyword arguments, here used for deciding whether the passive or active reset is to be used.

    Returns:
        Modifies the box. Returns new measurement index and which qubit indices are not measured.

    """
    if measure_qubits["midcircuit"] or measure_qubits["reset"]:
        operation = "measure"
    else:
        operation = kwargs.get("terminal_measure_gate_name", "measure_fidelity")

    all_qubits_to_measure = measure_qubits["midcircuit"] + measure_qubits["reset"] + measure_qubits["final"]
    if all_qubits_to_measure:
        physical_qubits = [group[jdx] for jdx in all_qubits_to_measure]
        boxes.append(builder.get_implementation(operation, physical_qubits)(feedback_key="reset"))

    active_reset = kwargs.get("reset_type", "active") == "active"
    for idx in measure_qubits["reset"]:
        if active_reset:
            boxes.append(
                builder.get_implementation("cc_prx", [group[idx]])(
                    feedback_qubit=group[idx], feedback_key="reset", angle=np.pi, phase=0.0
                )
            )

        else:
            boxes.append(builder.get_implementation("reset", [group[idx]])())
    idle_qubits = set(range(len(group))) - set(all_qubits_to_measure)

    for qbs in measure_qubits.values():
        qbs.clear()

    return boxes, idle_qubits


def _stim_to_timebox_layers(  # noqa: PLR0915
    circuit: stim.Circuit,
    group: tuple[str, ...],
    builder: ScheduleBuilder,
    **kwargs: Any,
) -> tuple[TimeBox, list[float]]:
    """Compile the Stim circuit to TimeBox, keeping track of durations of all layers."""
    all_boxes: list[TimeBox | list[TimeBox]] = []
    tick_durations: list[float] = []
    qubit_coords: dict[int, tuple[float, float]] = defaultdict(lambda: (0, 0.5))

    current_cycle: tuple[tuple[str, ...], ...] = ()
    current_tick: tuple[str, ...] = ()

    idle_qubits: set[int] = set()
    active_qubits: set[int] = set()
    active_qubits_next: set[int] = set()
    measurement_tick = False

    timebox_ticks: dict[tuple[str, ...], tuple[list[TimeBox | list[TimeBox]], set[int]]] = {}
    cycle_durations: dict[tuple[tuple[str, ...], ...], list[float]] = {}

    no_drive_qubits = _get_indices_with_no_drive(group, builder)

    def _get_box_from_tick(tick: tuple[str, ...]) -> tuple[list[TimeBox | list[TimeBox]], set[int]]:
        box, _idle = timebox_ticks.get(tick, (None, None))
        if box is not None and _idle is not None:
            return box, _idle

        boxes, _idle = _parse_stim_to_timeboxes(tick, group, builder, **kwargs)

        timebox_ticks[tick] = boxes, _idle
        return boxes, _idle

    def _get_tick_durations(cycle_instr_strings: tuple[tuple[str, ...], ...]) -> list[float]:
        """Calculate the duration of each tick by scheduling it using the ScheduleBuilder.

        This function is cached on instructions alone in string format. This ensures that even if measurement
        keys are different, but otherwise the instructions are the same, it is not executed more than once for an
        otherwise identical circuit.

        This way is faster if there are multiple identical layers in the circuit with the same measurements,
        but slower x2 if each measurement is different.

        Args:
            cycle_instr_strings: Tuple of tuples of strings representing circuit instructions.

        Returns:
            Durations of each tick.

        """
        durations = cycle_durations.get(cycle_instr_strings)
        if durations is not None:
            return durations

        # the first tick is measurement tick:
        boxes = [_get_box_from_tick(__tick)[0] for __tick in cycle_instr_strings]
        _cycle_boxes = [box for layer_boxes in boxes for box in layer_boxes]
        _no_meas_cycle_boxes = [box for layer_boxes in boxes[1:] for box in layer_boxes]
        whole_cycle_box = TimeBox.composite(_cycle_boxes).set_alap()
        no_measurement_box = TimeBox.composite(_no_meas_cycle_boxes).set_alap()

        measurement_duration = builder.resolve_timebox(whole_cycle_box).duration_in_seconds(
            builder.channels
        ) - builder.resolve_timebox(no_measurement_box).duration_in_seconds(builder.channels)
        durations = [measurement_duration]
        for layer in boxes[1:]:
            durations.append(builder.resolve_timebox(TimeBox.composite(layer)).duration_in_seconds(builder.channels))

        cycle_durations[cycle_instr_strings] = durations

        return durations

    for inst in circuit:
        if inst.name == "QUBIT_COORDS":
            coords = inst.gate_args_copy()
            qubit_coords[inst.targets_copy()[0].qubit_value] = (coords[0], coords[1])
            continue

        if inst.name in STIM_ANNOTATIONS or (inst.name == "R" and inst.tag == "initial"):
            continue

        if inst.name == "TICK":
            # end of current tick bookkeeping
            measurement_tick = False
            current_cycle += (current_tick,)
            current_tick = ()
            continue

        if inst.name in ("M", "MR") and not measurement_tick:
            # Handle the PREVIOUS cycle first. This being done here is a result of readout tetrising,
            # the more natural place is simply at the end of a measurement tick, or each tick in general.
            durations_cycle = _get_tick_durations(current_cycle)

            current_boxes: list[TimeBox | list[TimeBox]] = []
            for _tick in current_cycle:
                new_boxes, idle = _get_box_from_tick(_tick)
                current_boxes.extend(new_boxes)
                idle_qubits = idle_qubits | idle

            # Add DD (LRU) to the PREVIOUS CYCLE, only qubits that have been acted on and are not measured
            idle_qubits = (idle_qubits & active_qubits) - no_drive_qubits
            if kwargs.get("dynamical_decoupling", False) and idle_qubits:
                physical_idle = [group[idx] for idx in sorted(idle_qubits)]
                offsets = get_dynamical_decoupling_offsets_for_data_qubits(qubit_coords)
                dd_pulses = get_dynamical_decoupling_pulses(
                    builder=builder,
                    idling_duration=durations_cycle[0],
                    idling_qubits=physical_idle,
                    gate_sequence=kwargs.get("dd_gate_sequence", "XX"),
                    offsets=offsets,
                )
                barrier = builder.get_implementation("barrier", physical_idle)()
                current_boxes = dd_pulses + [barrier] + current_boxes

            tick_durations.extend(durations_cycle)
            all_boxes.extend(current_boxes)

            # PREVIOUS cycle finalized, NEW cycle starts with the measurement tick
            measurement_tick = True
            current_cycle = ()
            idle_qubits.clear()
            active_qubits = active_qubits_next.copy()

        if inst.name == "MR" or (inst.name == "M" and inst.tag == "final"):
            active_qubits_next -= {target.qubit_value for target in inst.targets_copy()}

        elif inst.name != "M":
            active_qubits_next |= {target.qubit_value for target in inst.targets_copy()}

        current_tick += (str(inst),)

    # final measurement was never included in the full circuit
    for _tick in current_cycle:
        new_boxes, _ = _get_box_from_tick(_tick)
        all_boxes.extend(new_boxes)

    tick_durations.append(0.0)  # final measurement duration does not matter

    return TimeBox.composite(all_boxes).set_alap(), tick_durations


def _get_indices_with_no_drive(group: tuple[str, ...], builder: ScheduleBuilder) -> set[int]:
    prx_cal = builder.calibration["prx"]
    qubits_with_prx: set[str] = set()
    for impl_dict in prx_cal.values():
        qubits_with_prx = qubits_with_prx | {locus[0] for locus in impl_dict}

    qubits_without_prx = set(group) - qubits_with_prx

    indices_without_drive: set[int] = set()
    for qubit in qubits_without_prx:
        indices_without_drive.add(group.index(qubit))

    return indices_without_drive
