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

"""Circuit generation functions for QEC memory experiments."""

from typing import Literal

import stim

from iqm.qecs.codes import SurfaceCodeStability
from iqm.qecs.core import StabilizerCode
from iqm.qecs.core.logical_circuit import LogicalCircuitBuilder
from iqm.qecs.enums import LogicalProductState, LogicalState


def build_memory_circuit(
    code: StabilizerCode,
    state: LogicalState | str | LogicalProductState,
    cycle_count: int,
) -> stim.Circuit:
    """Generate a memory experiment circuit for a given code.

    Args:
        code: The stabilizer code to hold in memory.
        state: Logical state to prepare. Codes encoding several logical qubits take a
            product state with one entry per logical qubit, e.g. ``"00"``. The default init
            primitives need every logical qubit in the same state.
        cycle_count: Number of QEC cycles to execute between preparation and readout.

    Returns:
        The memory experiment circuit.

    """
    builder = LogicalCircuitBuilder()
    patch = builder.init_patch(code, state=state)
    if cycle_count >= 1:
        builder.cycle(patch, repetitions=cycle_count)
    builder.measure(patch)
    circuit, _ = builder.compile(metadata_func=code.flow_metadata_func)

    return circuit


def surface_code_stability_circuit(
    cycle_count: int = 2,
    width: int = 3,
    height: int | None = None,
    boundary_type: Literal["X", "Z"] = "X",
    half_stability: bool = False,
) -> stim.Circuit:
    """Generate a surface code stability experiment circuit.

    Args:
        cycle_count: Number of QEC cycles to execute.
        width: Number of data-qubit columns.
        height: Number of data-qubit rows, or ``None`` to default to *width*.
        boundary_type: Pauli boundary type shared by all four boundaries.
        half_stability: Whether to use the half-stability variant.

    Returns:
        Stim circuit for the surface code stability experiment.

    Raises:
        ValueError: If ``cycle_count`` is 0.

    """
    code = SurfaceCodeStability(width=width, height=height, boundary_type=boundary_type, half_stability=half_stability)
    state = "0" if boundary_type == "X" else "+"

    if cycle_count == 0:
        raise ValueError(
            "Cycle count cannot be 0 for stability experiment as no stabilizer measurements would be available."
        )

    builder = LogicalCircuitBuilder()
    patch = builder.init_patch(code, state=state)
    if cycle_count >= 1:
        builder.cycle(patch, repetitions=cycle_count)
    builder.track_observable(code.get_stability_observable())
    builder.measure(patch)
    circuit, _ = builder.compile()
    return circuit
