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

"""Compilation passes for transpiling Stim circuit to a Stim circuit consisting only of IQM native gates."""

from collections import defaultdict
from collections.abc import Iterable
from typing import Any

import stim

from iqm.qecs.compiler.constants import (
    STIM_ANNOTATIONS,
    STIM_MEASUREMENT_AND_RESET,
    STIM_SINGLE_QUBIT_GATES,
    STIM_TABLEAU_TO_GATES,
    STIM_TWO_QUBIT_GATES,
    STIM_TWO_QUBIT_GATES_TO_CZ_DECOMPOSITION,
    STIM_TWO_QUBIT_GATES_TO_CZSWAP_DECOMPOSITION,
)
from iqm.qecs.compiler.utils.stim_circuit import normalize_qubit_index_mapping


def transpile_stim_to_iqm(
    circuit: stim.Circuit, context: dict[str, Any], remove_reset: bool = False, keep_czswap: bool = True
) -> stim.Circuit:
    """Convert the stim circuit into one we can run.

    This pass actually performs multiple mini-passes through the stim Circuit. For best performance, please make sure
    that:

    1. QUBIT_COORDS are defined for all qubits
    2. DETECTORs all have coords corresponding to the qubits
    3. There is one instruction affecting a specific qubit per tick.

    The 1-2 above are not checked by this pass, but will matter later. If 3 is not true, the transpilation will break.

    First, any existing noise is removed from the circuit. Then, qubit mapping is normalized to run
    from 0 to n - 1, where n is the number of qubits. The order is still maintained.
    Next, the gates and operations changing basis (measurement, reset, two-qubit gates from the 1 CNOT Clifford class)
    are decomposed to use Z-basis measurement, reset and CZ gates native to IQM.
    If ``keep_czswap`` is True, gates from the 2 CNOT class (ISWAP, CXSWAP, CZSWAP and their variants) are
    decomposed using CZSWAP gates. SWAP, and the 2 CNOT class if ``keep_czswap`` is False, are not supported,
    please do not include them in the circuit. Then, the measurements and resets are converted into single MR
    instructions whenever necessary. This is to better support native measure-and-reset operations, such as
    conditional reset. Finally, the single qubit gates are optimized, which allows "squeezing" of TICKS.
    On each qubit, sequences of single qubit Clifford gates are combined into a single gate which can be
    executed with a single microwave pulse (PRX) or LO phase shift (RZ).
    If the gate is an RZ (Z, S, S_DAG), it is commuted through the circuit to be merged with the next single
    qubit gate (since RZ commutes with CZ) or dropped before a measurement (since it does not affect the result).

    1. Remove noise.
    2. Normalize qubit indices, then flatten.
    3. Annotate initial reset.
    4. Convert two qubit gates and X/Y basis measurement and reset.
    5. Convert measurement and merge with reset.
    6. Optimize single qubit gates.
    7. Clean up TICKs.

    Args:
        circuit: Stim circuit.
        context: Context dict to add the circuit to at the end.
        remove_reset: If True, after merging M and R into MR, converts it into M i CX rec[-1] i, or a conditional
            reset. Then, uses ``with_inlined_feedback`` to remove the classical CX and change the detectors and
            observables.
        keep_czswap: If True, decomposition is done in terms of both CZ and CZSWAP, with an intention of later
            converting CZSWAP into move. If False, only CZs are used for two-qubit gate decomposition.

    Returns:
        Transpiled Stim circuit.

    """
    mapped = normalize_qubit_index_mapping(circuit.without_noise())

    cleaned = _squeeze_circuit(mapped.flattened())

    decomposed = _decompose_gates_and_ticks(cleaned, remove_reset=remove_reset, keep_czswap=keep_czswap)
    optimized = _optimize_single_qubit_gates(decomposed)
    squeezed = _squeeze_circuit(optimized)

    context["noiseless_circuit"] = str(squeezed)

    return squeezed


def _add_ticks_previous_this_next(
    circuit: stim.Circuit,
    previous_tick: stim.Circuit,
    this_tick: stim.Circuit,
    next_tick: stim.Circuit,
    just_ticked: bool,
    current_tick_qubits: set[int],
) -> bool:
    """Add previous, this and next ticks to the full circuit, if they exist.

    This maintains the tick time structure, while allowing decomposition of certain operations. Set the flag
    `just_ticked` to True if any TICKs were added and clear all the stim Circuits for ticks and the set containing
    current tick qubits.
    """
    if previous_tick:
        circuit += previous_tick
        circuit.append("TICK")

    if this_tick:
        circuit += this_tick
        if not just_ticked:
            circuit.append("TICK")
            just_ticked = True

    if next_tick:
        circuit += next_tick
        circuit.append("TICK")
        just_ticked = True

    previous_tick.clear()
    this_tick.clear()
    next_tick.clear()

    current_tick_qubits.clear()
    return just_ticked


def _handle_reset(
    inst: stim.CircuitInstruction,
    target: stim.GateTarget,
    initialized_qubits: set[int],
    this_tick: stim.Circuit,
    next_tick: stim.Circuit,
) -> None:
    """If the instruction is a reset instruction, just copy it if it is the initialization reset. Stim needs it later.

    Otherwise, the reset instruction has already been added to the measurement instruction before, so just skip it.
    If it is an X or Y reset, just add an appropriate Hadamard.
    """
    value = target.qubit_value
    if value not in initialized_qubits:
        initialized_qubits.add(value)
        this_tick.append("R", value, tag="initial")
    if inst.name == "RX":
        next_tick.append("H", value)
    elif inst.name == "RY":
        next_tick.append("H_YZ", value)


def _handle_measurement(
    idx: int,
    inst: stim.CircuitInstruction,
    targets: Iterable[stim.GateTarget],
    full_circuit: stim.Circuit,
    previous_tick: stim.Circuit,
    this_tick: stim.Circuit,
    remove_reset: bool = False,
) -> None:
    """If the instruction is a measurement instruction, handle it for the new circuit.

    Try to determine whether the measurement is final and if not, is the qubit reset later in the circuit.

    Figure it out by a look-ahead loop over the remaining part of the original circuit.

    If the first instruction encountered is reset, convert the instruction to MR. If it is something else, keep it as
    M. If there is no instruction in the future for this qubit, it is a final measurement, add a tag "final".
    """
    inactive_target_values = {tg.qubit_value for tg in targets}
    qubits_to_measure: set[int] = set()
    qubits_to_measure_and_reset: set[int] = set()

    if inst.name == "MX":
        previous_tick.append("H", targets)

    elif inst.name == "MY":
        previous_tick.append("H_YZ", targets)

    for future_inst in full_circuit[idx + 1 :]:
        future_target_vals = {tg.qubit_value for tg in future_inst.targets_copy()}

        if common_values := inactive_target_values.intersection(future_target_vals):
            if future_inst.name in ("R", "RZ", "RY", "RX"):
                qubits_to_measure_and_reset |= common_values
            else:
                qubits_to_measure |= common_values - qubits_to_measure_and_reset
                inactive_target_values = inactive_target_values - common_values

        if not inactive_target_values:
            break

    # maintain the order of measurements from the original circuit,
    # which is assumed to contain detectors
    for target in targets:
        if target.qubit_value in inactive_target_values:
            this_tick.append("MZ", [target.qubit_value], tag="final")
        elif (target.qubit_value in qubits_to_measure_and_reset) and not remove_reset:
            this_tick.append("MR", [target.qubit_value])
        elif target.qubit_value in qubits_to_measure_and_reset:
            this_tick.append("M", [target.qubit_value])
            this_tick.append("CX", [stim.target_rec(-1), target.qubit_value])
        elif target.qubit_value in qubits_to_measure:
            this_tick.append("M", [target.qubit_value])


def _handle_measurement_reset(
    idx: int,
    inst: stim.CircuitInstruction,
    targets: Iterable[stim.GateTarget],
    full_circuit: stim.Circuit,
    previous_tick: stim.Circuit,
    this_tick: stim.Circuit,
    next_tick: stim.Circuit,
    remove_reset: bool = False,
) -> None:
    """Handle MR instructions already in the circuit."""
    qubits_to_reset: set[int] = set()
    qubits_to_measure_finally = {tg.qubit_value for tg in targets}

    for future_inst in full_circuit[idx + 1 :]:
        future_target_vals = {tg.qubit_value for tg in future_inst.targets_copy()}

        if common_values := qubits_to_measure_finally.intersection(future_target_vals):
            qubits_to_reset |= common_values
            qubits_to_measure_finally = qubits_to_measure_finally - common_values

        if not qubits_to_measure_finally:
            break

    # maintain the order of measurements from the original circuit,
    # which is assumed to contain detectors
    for target in targets:
        if target.qubit_value in qubits_to_measure_finally:
            this_tick.append("MZ", [target.qubit_value], tag="final")
        elif (target.qubit_value in qubits_to_reset) and not remove_reset:
            this_tick.append("MR", [target.qubit_value])
        elif target.qubit_value in qubits_to_reset:
            this_tick.append("M", [target.qubit_value])
            this_tick.append("CX", [stim.target_rec(-1), target.qubit_value])

    if inst.name == "MRX":
        previous_tick.append("H", targets)
        for qubit in qubits_to_reset:
            next_tick.append("H", qubit)
    elif inst.name == "MRY":
        previous_tick.append("H_YZ", targets)
        for qubit in qubits_to_reset:
            next_tick.append("H_YZ", qubit)


def _handle_two_qubit_gate(
    inst: stim.CircuitInstruction,
    targets: Iterable[stim.GateTarget],
    previous_tick: stim.Circuit,
    this_tick: stim.Circuit,
    next_tick: stim.Circuit,
) -> None:
    """Handle two-qubit gate instructions which are in the single-CNOT Clifford class by decomposing them over three
    ticks using the precomputed decompositions with a single CZ gate.
    """
    if inst.name in STIM_TWO_QUBIT_GATES_TO_CZ_DECOMPOSITION:
        gate_mapping = STIM_TWO_QUBIT_GATES_TO_CZ_DECOMPOSITION
        gate = "CZ"
    else:
        gate_mapping = STIM_TWO_QUBIT_GATES_TO_CZSWAP_DECOMPOSITION
        gate = "CZSWAP"
    decomp = gate_mapping[inst.name]
    for i, j in inst.target_groups():
        previous_tick += stim.Circuit(decomp[0].replace("i", str(i.qubit_value)).replace("j", str(j.qubit_value)))
        next_tick += stim.Circuit(decomp[2].replace("i", str(i.qubit_value)).replace("j", str(j.qubit_value)))
    this_tick.append(gate, targets)


def _decompose_gates_and_ticks(  # noqa: PLR0912
    noiseless: stim.Circuit,
    remove_reset: bool = False,
    keep_czswap: bool = True,
) -> stim.Circuit:
    """Decompose all gates into a native set.

    The only gate-like instructions remaining are single qubit gates, CZ, M, MR and various control statements, plus
    additionally CZSWAP if ``keep_czswap`` is True.

    All operations are arranged into TICKs in such a way that inside one tick only one physical operation can
    be performed on one qubit. It is assumed the input circuit also has this property.

    Add tags "initial" to the initial reset and "final" to the final measurement for each qubit.
    """
    new = stim.Circuit()

    declared_qubits: set[int] = set()
    initialized_qubits: set[int] = set()
    current_tick_qubits: set[int] = set()

    previous_tick = stim.Circuit()
    this_tick = stim.Circuit()
    next_tick = stim.Circuit()

    just_ticked = False

    for idx, inst in enumerate(noiseless):
        if inst.name == "QUBIT_COORDS":
            # assume one qubit per coords
            value = inst.targets_copy()[0].qubit_value
            if value in declared_qubits:
                raise ValueError(f"Qubit {value} already declared.")
            declared_qubits.add(value)
            new.append("QUBIT_COORDS", [value], inst.gate_args_copy())
            continue

        if inst.name == "TICK":
            just_ticked = _add_ticks_previous_this_next(
                new, previous_tick, this_tick, next_tick, just_ticked, current_tick_qubits
            )
            continue

        if inst.name in ("R", "RZ", "RX", "RY"):
            # Never do standalone reset for now, just add to previous M
            # This is because we only have active reset, and adding a reset gate would add the second readout
            targets = inst.targets_copy()
            for target in targets:
                _handle_reset(inst, target, initialized_qubits, this_tick, next_tick)
            just_ticked = False
            continue

        if inst.name in STIM_ANNOTATIONS:
            # cannot be TICK or QUBIT_COORDS anymore
            this_tick.append(inst)
            continue

        targets = inst.targets_copy()
        for target in targets:
            value = target.qubit_value
            initialized_qubits.add(value)
            if value not in current_tick_qubits:
                current_tick_qubits.add(value)
            else:
                raise ValueError(f"{idx=} Two operations on the same qubit {value} in the same tick.")

        # the instruction is not reset, repeat (we flattened) or any control instruction, so it's a gate or
        # a measurement. the targets have not yet been acted on this tick

        just_ticked = False

        if inst.name in ("M", "MZ", "MX", "MY"):
            _handle_measurement(idx, inst, targets, noiseless, previous_tick, this_tick, remove_reset)

        elif inst.name in ("MR", "MRZ", "MRY", "MRX"):
            _handle_measurement_reset(idx, inst, targets, noiseless, previous_tick, this_tick, next_tick, remove_reset)

        elif (inst.name in STIM_TWO_QUBIT_GATES_TO_CZ_DECOMPOSITION) or (
            inst.name in STIM_TWO_QUBIT_GATES_TO_CZSWAP_DECOMPOSITION and keep_czswap
        ):
            _handle_two_qubit_gate(inst, targets, previous_tick, this_tick, next_tick)

        elif inst.name in STIM_TWO_QUBIT_GATES:
            # Decomposing SWAP and CZSWAP into CZ layers is not supported.
            raise ValueError(f"Unsupported (yet) instruction {inst.name}")

        elif inst.name in STIM_SINGLE_QUBIT_GATES:
            this_tick.append(inst)

        else:
            raise ValueError(f"Unknown instruction {inst.name}")

    # last tick needed for the other pass to understand where the measurements are
    _add_ticks_previous_this_next(new, previous_tick, this_tick, next_tick, just_ticked, current_tick_qubits)

    if remove_reset:
        new = new.with_inlined_feedback()

    return new


def _optimize_single_qubit_gates(circuit: stim.Circuit) -> stim.Circuit:  # noqa : PLR0912
    """Loop through the circuit and simplify the single qubit gates.

    For a non-Z unitary, find the subsequent gates on the same qubit until the next qubit-affecting instruction that is
    not a single qubit gate. Merge all of them and add to the circuit.

    If it ends up being a Z unitary (Z, S, S_DAG), just keep track of it until the next single qubit gate. Those
    are able to pass through CZ gates and are cleared on measurement. This is equivalent to doing virtual Z on the
    level of stim Circuit.

    Args:
        circuit: Output of the previous pass, assumed to be noiseless, flattened and only have Z-basis two-qubit
            gates, measurements and resets.

    Return:
        optimized circuit.

    """
    # TODO The look-ahead is not needed here, consider rewriting this pass.
    new = stim.Circuit()

    optimized: set[int] = set()
    z_tableau_per_qubit: dict[int, stim.Tableau] = defaultdict(lambda: stim.Tableau(num_qubits=1))

    for idx, inst in enumerate(circuit):
        targets = inst.targets_copy()
        if inst.name in STIM_SINGLE_QUBIT_GATES:
            non_optimized = {target.qubit_value for target in targets if target.qubit_value is not None} - optimized
            if not non_optimized:
                continue
            inst_tab = stim.Tableau.from_named_gate(inst.name)
            tab_per_qubit = {qubit: inst_tab * z_tableau_per_qubit[qubit] for qubit in non_optimized}

            for future_inst in circuit[idx + 1 :]:
                future_target_vals = {tg.qubit_value for tg in future_inst.targets_copy() if tg.qubit_value is not None}

                if common_values := non_optimized.intersection(future_target_vals):
                    if future_inst.name in STIM_SINGLE_QUBIT_GATES:
                        for value in common_values:
                            tab_per_qubit[value] = stim.Tableau.from_named_gate(future_inst.name) * tab_per_qubit[value]
                    elif future_inst.name in STIM_TWO_QUBIT_GATES + STIM_MEASUREMENT_AND_RESET:
                        non_optimized = non_optimized - common_values
                if not non_optimized:
                    break

            for qubit, tab in tab_per_qubit.items():
                gate = STIM_TABLEAU_TO_GATES[str(tab)]
                if gate in ("Z", "S", "S_DAG"):
                    z_tableau_per_qubit[qubit] = stim.Tableau.from_named_gate(gate)
                elif gate != "I":
                    new.append(gate, [qubit])
                optimized.add(qubit)

            continue

        new.append(inst)

        if inst.name in ("M", "MR"):
            for target in targets:
                z_tableau_per_qubit[target.qubit_value] = stim.Tableau(num_qubits=1)
            optimized = optimized - {target.qubit_value for target in targets}

        elif inst.name in ("CZ", "CZSWAP"):
            optimized = optimized - {target.qubit_value for target in targets}

        if inst.name == "CZSWAP":
            target_pairs = inst.target_groups()
            for pair in target_pairs:
                z_tab_0 = z_tableau_per_qubit[pair[0]]
                z_tableau_per_qubit[pair[0]] = z_tableau_per_qubit[pair[1]]
                z_tableau_per_qubit[pair[1]] = z_tab_0

    return new


def _order_tick_targets(tick_circuit: stim.Circuit) -> stim.Circuit:
    """Order targets in single qubit gate instructions."""
    new = stim.Circuit()
    for inst in tick_circuit:
        if inst.name in STIM_SINGLE_QUBIT_GATES:
            qubit_targets = sorted([target.qubit_value for target in inst.targets_copy()])
            new.append(inst.name, qubit_targets, arg=inst.gate_args_copy(), tag=inst.tag)
        else:
            new.append(inst)
    return new


def _squeeze_circuit(circuit: stim.Circuit) -> stim.Circuit:
    """If physical gates can happen in the same TICK, make them.

    Loop through the circuit, organizing it by ticks. If the gates in the current tick and next one overlap,
    keep the TICK instruction. Otherwise, remove it.
    """
    new_circuit = stim.Circuit()
    new_tick = stim.Circuit()
    this_tick = stim.Circuit()

    previous_tick_type = None
    this_tick_type = None

    previous_tick_qubits: set[int] = set()
    this_tick_qubits: set[int] = set()

    if circuit[-1].name != "TICK":
        circuit.append("TICK")

    for idx, inst in enumerate(circuit):
        if inst.name == "TICK":
            if previous_tick_qubits & this_tick_qubits or (
                previous_tick_type != this_tick_type and this_tick_type is not None and previous_tick_type is not None
            ):
                new_circuit += _order_tick_targets(new_tick)
                new_circuit.append(inst)
                previous_tick_qubits = this_tick_qubits.copy()
                previous_tick_type = this_tick_type
                new_tick = stim.Circuit()
            else:
                previous_tick_qubits = previous_tick_qubits | this_tick_qubits

            this_tick_qubits.clear()
            this_tick_type = None

            new_tick += this_tick
            this_tick = stim.Circuit()
            continue

        if inst.name in STIM_ANNOTATIONS:
            this_tick.append(inst)
            continue

        qubit_targets = {target.qubit_value for target in inst.targets_copy() if target.qubit_value is not None}
        if this_tick_qubits & qubit_targets:
            raise ValueError(
                f"Two operations on the same qubits {this_tick_qubits & qubit_targets} in the same tick at {idx=}."
            )

        if inst.name in ("M", "MX", "MY", "MR", "MRX", "MRY") and this_tick_type in (None, "M"):
            this_tick_type = "M"
        elif inst.name in ("R", "RX", "RY") and this_tick_type in (None, "R"):
            this_tick_type = "R"
        elif inst.name in STIM_SINGLE_QUBIT_GATES and this_tick_type in (None, "SQ"):
            this_tick_type = "SQ"
        elif inst.name in STIM_TWO_QUBIT_GATES and this_tick_type in (None, "TQ"):
            this_tick_type = "TQ"
        else:
            raise ValueError(
                f"Incompatible {inst.name} in tick {this_tick_type} or unknown operation {inst.name} at {idx=}."
            )
        this_tick_qubits = this_tick_qubits | qubit_targets
        this_tick.append(inst)

    new_circuit += _order_tick_targets(new_tick)

    if new_circuit[-1].name != "TICK":
        new_circuit.append("TICK")

    return new_circuit
