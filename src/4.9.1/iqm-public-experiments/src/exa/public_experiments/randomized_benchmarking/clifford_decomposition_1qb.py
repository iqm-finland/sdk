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

"""Decompositions of single-qubit Clifford gates into native X and Y rotations"""

from __future__ import annotations

from enum import IntEnum

from iqm.pulse.circuit_operations import CircuitOperationList
from iqm.pulse.quantum_ops import QuantumOpTable
import numpy as np

NUMBER_OF_SINGLE_QUBIT_CLIFFORDS = 24


class Clifford1QbDecompositionOption(IntEnum):
    """Option specifying which decomposition for single-qubit Clifford gates is used"""

    EPSTEIN_2014 = 0
    """ Use the efficient clifford decomposition provided in Table 1 of :cite:`Epstein_2014`. On average, one Clifford
    gate contains 1.875 native microwave pulses.
    """

    EPSTEIN_2014_WITH_I_X90_Y90 = 1
    """ Use the clifford decomposition provided in Table 1 of :cite:`Epstein_2014`, but rotations by 180 degrees
    have been replaced by two consecutive rotations by 90 degrees. On average, one Clifford gate contains 2.25 native
    microwave pulses.
    """

    EFFICIENT_UNITARY_VIRTUAL_Z = 2
    """ Use default implementation of an arbitrary SU(2) gate and virtual Z rotations. On average, one Clifford gate
    contains 0.8333 microwave pulses and 0.125 non-zero time virtual Zs."""

    EFFICIENT_UNITARY_VIRTUAL_Z_90 = 3
    """ Use default implementation of an arbitrary SU(2) gate and virtual Z rotations, but only pi/2 theta angles are
     allowed. On average, one Clifford gate contains 1.0 microwave pulse and 0.125 non-zero time virtual Zs."""


def get_1qb_cliffords_decomposition(
    decomposition: Clifford1QbDecompositionOption | None = None,
    table: QuantumOpTable | None = None,
) -> dict[int, CircuitOperationList]:
    """Get a list of single-qubit Clifford gates decomposed into UnitaryCircuits.

    Args:
        decomposition: option specifying the name of the decomposition to use. By default, we use
            the efficient unitary - virtual Z decomposition.
        table: Table of quantum operations. Default are the default operations from iqm.pulse.gates
    Returns:
        Mapping of single-qubit Clifford indices to the circuits implementing them.

    """
    match decomposition:
        case None:
            return xy_180(table=table)
        case Clifford1QbDecompositionOption.EPSTEIN_2014:
            return xy_180(table=table)
        case Clifford1QbDecompositionOption.EPSTEIN_2014_WITH_I_X90_Y90:
            return xy_90(table=table)
        case Clifford1QbDecompositionOption.EFFICIENT_UNITARY_VIRTUAL_Z:
            return uz_180(table=table)
        case Clifford1QbDecompositionOption.EFFICIENT_UNITARY_VIRTUAL_Z_90:
            return uz_90(table=table)
    # In the future we may have more decompositions
    return uz_180(table=table)


def get_average_number_of_operations_1qb_clifford(
    decomposition: dict[int, CircuitOperationList],
) -> tuple[float, float]:
    """Calculate the average number of microwave pulses and non-zero duration VZ rotations in the decomposition

    Args:
        decomposition: option specifying the name of the decomposition to use.

    Returns:
        Two floats, average number of microwave pulses and average number of standalone virtual Z rotations.

    """
    n_microwave = 0
    n_vz = 0
    for circuit in decomposition.values():
        ops = circuit.count_ops()
        n_microwave += ops.get("prx", 0)
        n_microwave += ops.get("u", 0)
        n_vz += ops.get("rz", 0)

    return n_microwave / 24, n_vz / 24


def xy_180(
    table: QuantumOpTable | None = None,
) -> dict[int, CircuitOperationList]:
    """Get an EPSTEIN 2014 or XY decomposition of single-qubit Cliffords.

    Uses only X and Y rotations, and only of angles which are multiple of pi/2: pi/2, pi and 3/2 pi.

    Args:
        table: Table of quantum operations. Default are the default operations from iqm.pulse.gates

    Returns:
        Mapping of single-qubit Clifford indices to the circuits implementing them.

    """
    circs = {i: CircuitOperationList(num_qubits=1, table=table) for i in range(24)}
    # PauliGate group A_{d}: d degrees rotation about axis A
    # circs[0] is identity

    circs[1].prx(np.pi, 0, 0)

    circs[2].prx(np.pi, np.pi / 2, 0)

    circs[3].prx(np.pi, 0, 0)
    circs[3].prx(np.pi, np.pi / 2, 0)

    circs[4].prx(np.pi / 2, 0, 0)

    circs[5].prx(-np.pi / 2, 0, 0)

    circs[6].prx(np.pi / 2, np.pi / 2, 0)

    circs[7].prx(-np.pi / 2, np.pi / 2, 0)

    circs[8].prx(np.pi / 2, 0, 0)
    circs[8].prx(-np.pi / 2, np.pi / 2, 0)
    circs[8].prx(-np.pi / 2, 0, 0)

    circs[9].prx(np.pi / 2, 0, 0)
    circs[9].prx(np.pi / 2, np.pi / 2, 0)
    circs[9].prx(-np.pi / 2, 0, 0)

    # Permutations P(abc): Permutes axes a->b->c
    circs[10].prx(np.pi / 2, np.pi / 2, 0)
    circs[10].prx(np.pi / 2, 0, 0)

    circs[11].prx(-np.pi / 2, 0, 0)
    circs[11].prx(-np.pi / 2, np.pi / 2, 0)

    circs[12].prx(-np.pi / 2, np.pi / 2, 0)
    circs[12].prx(-np.pi / 2, 0, 0)

    circs[13].prx(np.pi / 2, 0, 0)
    circs[13].prx(np.pi / 2, np.pi / 2, 0)

    circs[14].prx(np.pi / 2, np.pi / 2, 0)
    circs[14].prx(-np.pi / 2, 0, 0)

    circs[15].prx(np.pi / 2, 0, 0)
    circs[15].prx(-np.pi / 2, np.pi / 2, 0)

    circs[16].prx(-np.pi / 2, np.pi / 2, 0)
    circs[16].prx(np.pi / 2, 0, 0)

    circs[17].prx(-np.pi / 2, 0, 0)
    circs[17].prx(np.pi / 2, np.pi / 2, 0)

    # Hadamards H(ab): swaps a and b, maps c to -c
    circs[18].prx(np.pi / 2, np.pi / 2, 0)
    circs[18].prx(np.pi, 0, 0)

    circs[19].prx(-np.pi / 2, np.pi / 2, 0)
    circs[19].prx(np.pi, 0, 0)

    circs[20].prx(-np.pi / 2, 0, 0)
    circs[20].prx(np.pi, np.pi / 2, 0)

    circs[21].prx(np.pi / 2, 0, 0)
    circs[21].prx(np.pi, np.pi / 2, 0)

    circs[22].prx(np.pi / 2, 0, 0)
    circs[22].prx(np.pi / 2, np.pi / 2, 0)
    circs[22].prx(np.pi / 2, 0, 0)

    circs[23].prx(np.pi / 2, 0, 0)
    circs[23].prx(-np.pi / 2, np.pi / 2, 0)
    circs[23].prx(np.pi / 2, 0, 0)

    return circs


def xy_90(
    table: QuantumOpTable | None = None,
) -> dict[int, CircuitOperationList]:
    """Get an EPSTEIN 2014 or XY decomposition of single-qubit Cliffords, but using only 90 degree rotations.

    Uses only X and Y rotations, and only of angles pi/2, or -1/2 pi.

    Args:
        table: Table of quantum operations. Default are the default operations from iqm.pulse.gates

    Returns:
        Mapping of single-qubit Clifford indices to the circuits implementing them.

    """
    circs = {i: CircuitOperationList(num_qubits=1, table=table) for i in range(24)}
    # PauliGate group A_{d}: d degrees rotation about axis A
    # circs[0] is identity

    circs[1].prx(np.pi / 2, 0, 0)
    circs[1].prx(np.pi / 2, 0, 0)

    circs[2].prx(np.pi / 2, np.pi / 2, 0)
    circs[2].prx(np.pi / 2, np.pi / 2, 0)

    circs[3].prx(np.pi / 2, 0, 0)
    circs[3].prx(np.pi / 2, 0, 0)
    circs[3].prx(np.pi / 2, np.pi / 2, 0)
    circs[3].prx(np.pi / 2, np.pi / 2, 0)

    circs[4].prx(np.pi / 2, 0, 0)

    circs[5].prx(-np.pi / 2, 0, 0)

    circs[6].prx(np.pi / 2, np.pi / 2, 0)

    circs[7].prx(-np.pi / 2, np.pi / 2, 0)

    circs[8].prx(np.pi / 2, 0, 0)
    circs[8].prx(-np.pi / 2, np.pi / 2, 0)
    circs[8].prx(-np.pi / 2, 0, 0)

    circs[9].prx(np.pi / 2, 0, 0)
    circs[9].prx(np.pi / 2, np.pi / 2, 0)
    circs[9].prx(-np.pi / 2, 0, 0)

    # Permutations P(abc): Permutes axes a->b->c
    circs[10].prx(np.pi / 2, np.pi / 2, 0)
    circs[10].prx(np.pi / 2, 0, 0)

    circs[11].prx(-np.pi / 2, 0, 0)
    circs[11].prx(-np.pi / 2, np.pi / 2, 0)

    circs[12].prx(-np.pi / 2, np.pi / 2, 0)
    circs[12].prx(-np.pi / 2, 0, 0)

    circs[13].prx(np.pi / 2, 0, 0)
    circs[13].prx(np.pi / 2, np.pi / 2, 0)

    circs[14].prx(np.pi / 2, np.pi / 2, 0)
    circs[14].prx(-np.pi / 2, 0, 0)

    circs[15].prx(np.pi / 2, 0, 0)
    circs[15].prx(-np.pi / 2, np.pi / 2, 0)

    circs[16].prx(-np.pi / 2, np.pi / 2, 0)
    circs[16].prx(np.pi / 2, 0, 0)

    circs[17].prx(-np.pi / 2, 0, 0)
    circs[17].prx(np.pi / 2, np.pi / 2, 0)

    # Hadamards H(ab): swaps a and b, maps c to -c
    circs[18].prx(np.pi / 2, np.pi / 2, 0)
    circs[18].prx(np.pi / 2, 0, 0)
    circs[18].prx(np.pi / 2, 0, 0)

    circs[19].prx(-np.pi / 2, np.pi / 2, 0)
    circs[19].prx(np.pi / 2, 0, 0)
    circs[19].prx(np.pi / 2, 0, 0)

    circs[20].prx(-np.pi / 2, 0, 0)
    circs[20].prx(np.pi / 2, np.pi / 2, 0)
    circs[20].prx(np.pi / 2, np.pi / 2, 0)

    circs[21].prx(np.pi / 2, 0, 0)
    circs[21].prx(np.pi / 2, np.pi / 2, 0)
    circs[21].prx(np.pi / 2, np.pi / 2, 0)

    circs[22].prx(np.pi / 2, 0, 0)
    circs[22].prx(np.pi / 2, np.pi / 2, 0)
    circs[22].prx(np.pi / 2, 0, 0)

    circs[23].prx(np.pi / 2, 0, 0)
    circs[23].prx(-np.pi / 2, np.pi / 2, 0)
    circs[23].prx(np.pi / 2, 0, 0)

    return circs


def uz_180(
    table: QuantumOpTable | None = None,
) -> dict[int, CircuitOperationList]:
    """Get an optimal UZ decomposition of single-qubit Cliffords.

    Uses a single U gate (which is internally implemented as RZ-RY-RZ, with RZ-s virtual) for CLiffords where the X-Y
    turning angle is non-zero and a single virtual Z rotation for the pure RZ Cliffords.

    Args:
        table: Table of quantum operations. Default are the default operations from iqm.pulse.gates

    Returns:
        Mapping of single-qubit Clifford indices to the circuits implementing them.

    """
    circs = {i: CircuitOperationList(num_qubits=1, table=table) for i in range(24)}
    # PauliGate group A_{d}: d degrees rotation about axis A
    # circs[0] is identity

    circs[1].u(np.pi, -np.pi / 2, np.pi / 2, 0)

    circs[2].u(np.pi, 0, 0, 0)

    circs[3].rz(
        np.pi,
        0,
    )

    circs[4].u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)

    circs[5].u(-np.pi / 2, -np.pi / 2, np.pi / 2, 0)

    circs[6].u(np.pi / 2, 0, 0, 0)

    circs[7].u(-np.pi / 2, 0, 0, 0)

    circs[8].rz(
        np.pi / 2,
        0,
    )

    circs[9].rz(
        -np.pi / 2,
        0,
    )

    # Permutations P(abc): Permutes axes a->b->c
    circs[10].u(np.pi / 2, 0, np.pi / 2, 0)

    circs[11].u(np.pi / 2, np.pi / 2, np.pi, 0)

    circs[12].u(np.pi / 2, -np.pi, -np.pi / 2, 0)

    circs[13].u(np.pi / 2, -np.pi / 2, 0, 0)

    circs[14].u(np.pi / 2, 0, -np.pi / 2, 0)

    circs[15].u(np.pi / 2, -np.pi / 2, -np.pi, 0)

    circs[16].u(np.pi / 2, -np.pi, np.pi / 2, 0)

    circs[17].u(np.pi / 2, np.pi / 2, 0, 0)

    # Hadamards H(ab): swaps a and b, maps c to -c
    circs[18].u(np.pi / 2, 0, -np.pi, 0)

    circs[19].u(np.pi / 2, -np.pi, 0, 0)

    circs[20].u(np.pi / 2, np.pi / 2, np.pi / 2, 0)

    circs[21].u(np.pi / 2, -np.pi / 2, -np.pi / 2, 0)

    circs[22].u(np.pi, -np.pi / 4, np.pi / 4, 0)

    circs[23].u(np.pi, -3 * np.pi / 4, 3 * np.pi / 4, 0)

    return circs


def uz_90(
    table: QuantumOpTable | None = None,
) -> dict[int, CircuitOperationList]:
    """Get an optimal UZ decomposition of single-qubit Cliffords, using only 90 degree X-Y rotations.

    Uses one or two U gates (which is internally implemented as RZ-RY-RZ, with RZ-s virtual) for CLiffords where the X-Y
    turning angle is non-zero and a single virtual Z rotation for the pure RZ Cliffords. Each U gate used will always
    include a pi/2 Y rotation, so if the X-Y turning angle is pi, the decomposition uses 2 U gates.

    Args:
        table: Table of quantum operations. Default are the default operations from iqm.pulse.gates

    Returns:
        Mapping of single-qubit Clifford indices to the circuits implementing them.

    """
    circs = {i: CircuitOperationList(num_qubits=1, table=table) for i in range(24)}
    # PauliGate group A_{d}: d degrees rotation about axis A
    # circs[0] is identity

    circs[1].u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)
    circs[1].u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)

    circs[2].u(-np.pi / 2, 0, 0, 0)
    circs[2].u(-np.pi / 2, 0, 0, 0)

    circs[3].rz(
        np.pi,
        0,
    )

    circs[4].u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)

    circs[5].u(-np.pi / 2, -np.pi / 2, np.pi / 2, 0)

    circs[6].u(np.pi / 2, 0, 0, 0)

    circs[7].u(-np.pi / 2, 0, 0, 0)

    circs[8].rz(
        np.pi / 2,
        0,
    )

    circs[9].rz(
        -np.pi / 2,
        0,
    )

    # Permutations P(abc): Permutes axes a->b->c
    circs[10].u(np.pi / 2, 0, np.pi / 2, 0)

    circs[11].u(np.pi / 2, np.pi / 2, np.pi, 0)

    circs[12].u(np.pi / 2, -np.pi, -np.pi / 2, 0)

    circs[13].u(np.pi / 2, -np.pi / 2, 0, 0)

    circs[14].u(np.pi / 2, 0, -np.pi / 2, 0)

    circs[15].u(np.pi / 2, -np.pi / 2, -np.pi, 0)

    circs[16].u(np.pi / 2, -np.pi, np.pi / 2, 0)

    circs[17].u(np.pi / 2, np.pi / 2, 0, 0)

    # Hadamards H(ab): swaps a and b, maps c to -c
    circs[18].u(np.pi / 2, 0, -np.pi, 0)

    circs[19].u(np.pi / 2, -np.pi, 0, 0)

    circs[20].u(np.pi / 2, np.pi / 2, np.pi / 2, 0)

    circs[21].u(np.pi / 2, -np.pi / 2, -np.pi / 2, 0)

    circs[22].u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)
    circs[22].u(np.pi / 2, 0, np.pi / 2, 0)

    circs[23].u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)
    circs[23].u(np.pi / 2, -np.pi, np.pi / 2, 0)

    return circs
