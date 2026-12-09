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

"""Stim circuit generation for the surface code experiments."""

from collections.abc import Iterable

import stim

from iqm.qecs.enums import LogicalState
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.framework import SurfaceExperimentType


def _initialization_layer(framework: SurfaceFramework) -> stim.Circuit:
    """Gates preparing the initial logical state on the data qubits."""
    num_ancilla = framework.number_ancilla()
    circuit = stim.Circuit()
    for data_index, gate in framework.initial_data_gates().items():
        circuit.append(gate, num_ancilla + data_index)
    return circuit


def _qec_cycle(framework: SurfaceFramework, *, reset_ancilla: bool) -> stim.Circuit:
    """One QEC cycle: the stabilizer circuit, then the ancilla measurement."""
    num_ancilla = framework.number_ancilla()
    ancilla = list(framework.syndrome_index_to_coords)
    data_hadamards = framework.data_hadamard_generation_func()
    cz_pairs = framework.cz_generation_func()

    circuit = stim.Circuit()
    circuit.append("H", ancilla)
    circuit.append("TICK")
    for layer_index in range(4):
        if data_hadamards[layer_index]:
            for data_index, _ in data_hadamards[layer_index]:
                circuit.append("H", num_ancilla + data_index)
            circuit.append("TICK")
        for ancilla_index, data_index in cz_pairs[layer_index]:
            circuit.append("CZ", [ancilla_index, num_ancilla + data_index])
        circuit.append("TICK")
    if data_hadamards[-1]:
        for data_index, _ in data_hadamards[-1]:
            circuit.append("H", num_ancilla + data_index)
        circuit.append("TICK")
    circuit.append("H", ancilla)
    circuit.append("TICK")
    circuit.append("MR" if reset_ancilla else "M", ancilla)
    return circuit


def _cycle_detectors(framework: SurfaceFramework, cycle: int, *, reset_ancilla: bool) -> stim.Circuit:
    """Detectors on the ancilla results of ``cycle``, compared with the previous result of the same ancilla.

    Measurement records count back from the latest measurement and these detectors directly follow the measurements
    in QEC cycle, so ``rec[i - num_ancilla]`` is ancilla ``i`` in this cycle and each earlier cycle is ``num_ancilla``
    further back. In cycle 0 only the stabilizers of the initial basis are deterministic, so only these get a detector.

    With reset, the result ``m_c`` is the stabilizer value ``s_c`` and the detector is ``m_c ^ m_{c-1}``. Without reset,
    the ancilla keeps its last result and each cycle flips it by the stabilizer value, so ``m_c = m_{c-1} ^ s_c`` is a
    running parity and ``s_c ^ s_{c-1} = m_c ^ m_{c-2}``: two results back. In cycle 1, ``m_{-1}`` is the initial
    ``|0>`` ancilla state, which has no record, so the detector is ``m_1 = s_1 ^ s_0`` alone. That holds for every
    ancilla, because it stays deterministic even when ``s_0`` is random.
    """
    num_ancilla = framework.number_ancilla()
    initial_parity = LogicalState(framework.initial_state).basis == "X"
    circuit = stim.Circuit()
    for ancilla_index, (x, y) in framework.syndrome_index_to_coords.items():
        rec = ancilla_index - num_ancilla
        if (cycle == 0 and framework.syndrome_index_to_parity[ancilla_index] == initial_parity) or (
            cycle == 1 and not reset_ancilla
        ):
            recs = [rec]
        elif cycle > 0:
            recs = [rec, rec - (1 if reset_ancilla else 2) * num_ancilla]
        else:
            continue
        circuit.append("DETECTOR", [stim.target_rec(r) for r in recs], (x, y, cycle))
    return circuit


def _stability_observable(framework: SurfaceFramework, cycle: int, *, reset_ancilla: bool) -> stim.Circuit:
    """Observable 0 as the product of the stabilizers of the stability basis measured in ``cycle``."""
    num_ancilla = framework.number_ancilla()
    basis_is_x = framework.experiment.value.endswith("x")
    recs = []
    for ancilla_index in framework.syndrome_index_to_coords:
        if framework.syndrome_index_to_parity[ancilla_index] == basis_is_x:
            recs.append(ancilla_index - num_ancilla)
            if cycle > 0 and not reset_ancilla:
                recs.append(ancilla_index - 2 * num_ancilla)
    circuit = stim.Circuit()
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(r) for r in recs], 0)
    return circuit


def _data_measurement(framework: SurfaceFramework) -> stim.Circuit:
    """Rotate the data qubits into the measurement basis and measure them."""
    num_ancilla = framework.number_ancilla()
    measure_basis_gates = framework.data_measured_in_x_basis()
    circuit = stim.Circuit()
    if measure_basis_gates:
        for data_index in measure_basis_gates:
            circuit.append("H", num_ancilla + data_index)
        circuit.append("TICK")
    circuit.append("M", [num_ancilla + data_index for data_index in framework.data_index_to_coords])
    return circuit


def _final_detectors(framework: SurfaceFramework, total_round: int, *, reset_ancilla: bool) -> stim.Circuit:
    """Detectors comparing the last ancilla results with the stabilizers rebuilt from the data qubit results.

    Only the stabilizers of the initial basis, which the data measurement reveals, get one.
    """
    num_ancilla = framework.number_ancilla()
    num_data = len(framework.data_index_to_coords)
    initial_parity = LogicalState(framework.initial_state).basis == "X"
    circuit = stim.Circuit()
    for ancilla_index, (x, y) in framework.syndrome_index_to_coords.items():
        if framework.syndrome_index_to_parity[ancilla_index] != initial_parity:
            continue
        recs = [ancilla_index - num_ancilla - num_data]
        if not reset_ancilla:
            recs.append(recs[0] - num_ancilla)
        recs += [data_index - num_data for data_index in framework.data_connection[ancilla_index]]
        circuit.append("DETECTOR", [stim.target_rec(r) for r in recs], (x, y, total_round))
    return circuit


def _memory_observable(framework: SurfaceFramework) -> stim.Circuit:
    """Observable 0 as the data qubit results along a logical operator of the initial basis."""
    d = framework.distance
    step = d if framework.initial_state in ["0", "1"] else 1
    circuit = stim.Circuit()
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(i * step - d**2) for i in range(d)], 0)
    return circuit


def generate_circuit(
    framework: SurfaceFramework,
    total_round: int,
    *,
    reset_ancilla: bool,
    observable_cycle: int = -1,
) -> stim.Circuit:
    """Generate a noiseless stim circuit for the surface code.

    Stim qubit ``i`` is the ancilla with ancilla index ``i`` and Stim qubit ``num_ancilla + j`` the data qubit with
    data index ``j`` in the :class:`.SurfaceFramework`.

    Args:
        framework: Surface code framework defining the lattice, the experiment and the initial state.
        total_round: Number of total QEC cycle.
        reset_ancilla: True, if ancilla is being reset after each QEC cycle.
        observable_cycle: Cycle at which to observe the stabilizer product.

    Returns:
        A noiseless stim circuit.

    TODO Use stim `REPEAT` for better readability of the circuit.

    """
    total_round = int(total_round)
    num_ancilla = framework.number_ancilla()
    circuit = stim.Circuit()
    for ancilla_index, coords in framework.syndrome_index_to_coords.items():
        circuit.append("QUBIT_COORDS", ancilla_index, coords)
    for data_index, coords in framework.data_index_to_coords.items():
        circuit.append("QUBIT_COORDS", num_ancilla + data_index, coords)

    circuit.append("TICK")
    if initialization := _initialization_layer(framework):
        circuit += initialization
        circuit.append("TICK")

    cycle = _qec_cycle(framework, reset_ancilla=reset_ancilla)
    observable_cycle = total_round + observable_cycle if observable_cycle < 0 else observable_cycle
    is_stability = framework.experiment != SurfaceExperimentType.MEMORY
    for cycle_index in range(total_round):
        circuit += cycle
        circuit += _cycle_detectors(framework, cycle_index, reset_ancilla=reset_ancilla)
        if is_stability and cycle_index == observable_cycle:
            circuit += _stability_observable(framework, cycle_index, reset_ancilla=reset_ancilla)
        circuit.append("TICK")

    circuit += _data_measurement(framework)
    circuit += _final_detectors(framework, total_round, reset_ancilla=reset_ancilla)
    if not is_stability:
        circuit += _memory_observable(framework)
    return circuit


def generate_noisy_circuits(
    framework: SurfaceFramework,
    noise_model: NoiseModel,
    layout: CircuitLayout,
    cycle_counts: Iterable[int],
    *,
    reset_ancilla: bool,
) -> dict[int, stim.Circuit]:
    """The noisy surface code circuits that both simulation and decoding use, one per cycle count.

    Args:
        framework: Surface code the circuits implement.
        noise_model: Noise to add, for example from
            :func:`~iqm.qecs.surface_code.circuit.noise_model.generate_noise_model`.
        layout: Physical qubit of each stim qubit, giving the calibrated rates of ``noise_model``.
        cycle_counts: Numbers of QEC cycles.
        reset_ancilla: Whether the ancillas are reset after every measurement.

    Returns:
        Noisy circuit of each cycle count.

    """
    return {
        cycle_count: noise_model.add_noise(
            generate_circuit(framework, cycle_count, reset_ancilla=reset_ancilla), layout
        )
        for cycle_count in cycle_counts
    }
