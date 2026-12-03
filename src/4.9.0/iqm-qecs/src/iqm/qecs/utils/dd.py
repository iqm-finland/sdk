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

"""Exa circuit utils for handling dynamical decoupling sequences."""

from collections.abc import Mapping

import numpy as np

from iqm.pulse.builder import ScheduleBuilder
from iqm.pulse.timebox import TimeBox


def get_dynamical_decoupling_pulses(
    builder: ScheduleBuilder,
    idling_duration: float,
    idling_qubits: list[str],
    gate_sequence: str,
    offsets: list[float] | None = None,
) -> list[TimeBox | list[TimeBox]]:
    """Create full dynamical decoupling pulse sequence for the idling qubits, given the idling time.

    Args:
        builder: The schedule builder.
        idling_duration: Total idling time in seconds.
        idling_qubits: List of the idling qubits.
        gate_sequence: Gate sequence of the dynamical decoupling pulse.
        offsets: List of offsets to apply to the first wait before the dynamical decoupling sequence, in units of the
            duration of the pi pulse.

    Returns:
        List of dynamical decoupling pulses.

    Raises:
        ValueError: If the pi pulses of ``gate_sequence`` do not fit in ``idling_duration``, or if
            ``gate_sequence`` contains a pulse other than 'X' or 'Y'.

    """
    offsets = offsets or np.zeros(len(idling_qubits)).tolist()
    barrier = builder.get_implementation("barrier", idling_qubits)()
    dd_circuit = [barrier]
    # Assumed same minimum duration for all qubits.
    minimum_duration = get_minimum_duration(builder, idling_qubits[0])
    for qubit_idx, qubit in enumerate(idling_qubits):
        qubit_box = TimeBox.composite([])
        pi_box = TimeBox.composite([builder.get_implementation("prx", [qubit])(np.pi, 0)])
        full_width = builder.resolve_timebox(pi_box).duration_in_seconds(builder.channels)
        individual_duration = (idling_duration - full_width * len(gate_sequence)) / len(gate_sequence)

        if individual_duration < 0:
            raise ValueError(
                "Length of all dynamical decoupling pulses is longer than the idling duration. Choose a "
                f"shorter strategy. Current sequence is '{gate_sequence}'."
            )
        for pulse_idx, pulse_str in enumerate(gate_sequence):
            if pulse_idx == 0:
                duration = individual_duration / 2 - offsets[qubit_idx] * full_width
            else:
                duration = individual_duration

            if duration >= minimum_duration:
                qubit_box += builder.wait((qubit,), duration, rounding=True)
            qubit_box += builder.get_implementation("prx", (qubit,))(np.pi, to_angle(pulse_str))

        qubit_schedule = builder.resolve_timebox(qubit_box)
        qubit_box_duration = qubit_schedule.duration_in_seconds(builder.channels)

        remaining_duration = idling_duration - qubit_box_duration
        dd_circuit.append(TimeBox.atomic(qubit_schedule, locus_components=(qubit,), label=f"{qubit} DD"))
        channel = builder.get_drive_channel(qubit)
        if builder.channels[channel].round_duration_to_granularity(remaining_duration):
            dd_circuit.append(builder.wait((qubit,), remaining_duration, rounding=True))

    return dd_circuit


def to_angle(pulse_str: str) -> float:
    """Define phase of the single qubit gates, given the string.

    Args:
        pulse_str: Name of single qubit pulse. It can be either 'X' or 'Y'.

    Returns:
        Phase of the single qubit gate.

    Raises:
        ValueError: If ``pulse_str`` is neither 'X' nor 'Y'.

    """
    if pulse_str.upper() == "X":
        return 0
    if pulse_str.upper() == "Y":
        return np.pi / 2
    raise ValueError(f"Only accept 'X' and 'Y' as the dynamical decoupling pulse. Could not recognize {pulse_str}.")


def get_minimum_duration(builder: ScheduleBuilder, qubit: str) -> float:
    """Get the minimum instruction duration of the drive line in seconds.

    Args:
        builder: The schedule builder.
        qubit: Name of the qubit.

    Returns:
        Minimum instruction duration of the drive channel in seconds.

    """
    drive_channel = builder.get_drive_channel(qubit)
    minimum_samples = builder.channels[drive_channel].instruction_duration_min
    return minimum_samples / builder.channels[drive_channel].sample_rate


def get_dynamical_decoupling_offsets_for_data_qubits(
    data_index_to_coords: Mapping[int, tuple[int | float, int | float]],
) -> list[float]:
    """Return 0.5 for half the data qubits and -0.5 for the other half."""
    labels = [(x + y) % 2 - 0.5 for (x, y) in data_index_to_coords.values()]
    return labels
