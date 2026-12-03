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

"""Generic helpers for extracting data from and rewriting :class:`stim.Circuit` objects."""

import stim

from iqm.qecs.qpu import CircuitLayout


def get_two_qubit_gate_pairs(circuit: stim.Circuit, layout: CircuitLayout) -> list[tuple[int, int]]:
    """Get the qubit pairs the ``CZ`` and ``CZSWAP`` gates of a flattened circuit act on.

    Args:
        circuit: Flattened circuit.
        layout: Layout mapping the Stim qubit indices of the circuit to physical indices.

    Returns:
        Each pair once, as physical indices.

    """
    pairs = {
        (layout.qubit_map[first.qubit_value], layout.qubit_map[second.qubit_value])
        for inst in circuit
        if inst.name in ("CZ", "CZSWAP")
        for first, second in inst.target_groups()
    }
    return list(pairs)


def normalize_qubit_index_mapping(circuit: stim.Circuit) -> stim.Circuit:
    """Map qubit indices to run from 0 to n if they don't already.

    Args:
        circuit: Circuit to remap.

    Returns:
        Circuit with qubit indices 0 to n - 1, in the original order.

    """
    qubit_indices = _collect_qubit_indices(circuit)
    qubit_mapping = {old_index: new_index for new_index, old_index in enumerate(sorted(qubit_indices))}

    if all(old_index == new_index for old_index, new_index in qubit_mapping.items()):
        return circuit

    return _map_qubit_indices(circuit, qubit_mapping)


def _collect_qubit_indices(circuit: stim.Circuit) -> set[int]:
    """All qubit indices used in the circuit."""
    qubit_indices: set[int] = set()
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            qubit_indices |= _collect_qubit_indices(inst.body_copy())
        else:
            qubit_indices |= {tg.qubit_value for tg in inst.targets_copy() if tg.qubit_value is not None}
    return qubit_indices


def _map_qubit_indices(circuit: stim.Circuit, qubit_mapping: dict[int, int]) -> stim.Circuit:
    """Apply the qubit index mapping to the circuit."""
    new = stim.Circuit()
    for inst in circuit:
        if isinstance(inst, stim.CircuitRepeatBlock):
            new.append(
                stim.CircuitRepeatBlock(
                    inst.repeat_count, _map_qubit_indices(inst.body_copy(), qubit_mapping), tag=inst.tag
                )
            )
            continue
        # map the qubit targets and keep the other targets, like rec[-1] measurement bit targets
        new_targets: list[stim.GateTarget] = [
            stim.GateTarget(qubit_mapping[tg.qubit_value]) if tg.qubit_value is not None else tg
            for tg in inst.targets_copy()
        ]
        new.append(stim.CircuitInstruction(inst.name, new_targets, gate_args=inst.gate_args_copy(), tag=inst.tag))
    return new
