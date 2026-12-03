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

"""Default interleaved circuits for Randomized Benchmarking."""

from iqm.pulse.circuit_operations import CircuitOperationList
import numpy as np

from .clifford_generator import TABLE


def single_pi(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for a single X rotation on the first qubit."""
    circ = CircuitOperationList(num_qubits=1, table=TABLE)
    circ.prx(np.pi, 0, 0)
    return circ * n


def single_pi2(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for a single SX, or pi/2 X rotation on the first qubit."""
    circ = CircuitOperationList(num_qubits=1, table=TABLE)
    circ.prx(np.pi / 2, 0, 0)
    return circ * n


def double_pi(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for an X rotations on two qubits."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.prx(np.pi, 0, 0)
    circ.prx(np.pi, 0, 1)
    return circ * n


def double_pi2(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for an SX, or pi/2 X rotation on two qubits."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.prx(np.pi / 2, 0, 0)
    circ.prx(np.pi / 2, 0, 1)
    return circ * n


def cz_basic(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for a CZ gate, default implementation, on two qubits."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.cz(0, 1)
    return circ * n


def iswap_composite(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for an ISWAP gate built from the default CZ gate and SU(2) gate."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.u(np.pi / 2, 0, -np.pi / 2, 0)
    circ.u(np.pi / 2, 0, -np.pi / 2, 1)
    circ.cz(0, 1)
    circ.u(np.pi / 2, 0, np.pi, 0)
    circ.u(np.pi / 2, 0, np.pi, 1)
    circ.cz(0, 1)
    circ.u(np.pi / 2, 0, np.pi, 0)
    circ.u(np.pi / 2, 0, np.pi, 1)
    return circ * n


def swap_composite(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for a SWAP gate built from the default CZ gate and SU(2) gate."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)
    circ.u(np.pi / 2, -np.pi / 2, np.pi / 2, 1)
    circ.cz(0, 1)
    circ.u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)
    circ.u(np.pi / 2, -np.pi / 2, np.pi / 2, 1)
    circ.cz(0, 1)
    circ.u(np.pi / 2, -np.pi / 2, np.pi / 2, 0)
    circ.u(np.pi / 2, -np.pi / 2, np.pi / 2, 1)
    circ.cz(0, 1)
    return circ * n


def move_ncz_move(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for MOVE-NCZ-MOVE gate. The argument n affects just the number of CZs."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.cz_n(n, 0, 1, impl_name="move_cz_move")  # type: ignore[attr-defined]
    return circ


def nmove_cz_move(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for n(MOVE-CZ-MOVE) gate. The argument n affects number of sequences."""
    circ = CircuitOperationList(num_qubits=2, table=TABLE)
    circ.cz_n(1, 0, 1, impl_name="move_cz_move")  # type: ignore[attr-defined]
    return circ * n


def double_move(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for n(MOVE-MOVE) gate. The total number of MOVEs is 2n."""
    circ = CircuitOperationList(num_qubits=1, table=TABLE)
    circ.id(0, impl_name="move_move")
    return circ * n


def wait(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for a wait instruction. If used for 2QG IRB, the wait duration is set by the first
    qubit. The argument n affects number of sequences.
    """
    circ = CircuitOperationList(num_qubits=1, table=TABLE)
    circ.id(0, impl_name="wait")
    return circ * n


def lru(n: int) -> CircuitOperationList:
    """Interleaved circuit generator for the LRU operation.

    Args:
        n: Number of times the LRU operation is repeated.

    Returns:
        Interleaved circuit.

    """
    circ = CircuitOperationList(num_qubits=1, table=TABLE)
    circ.lru(0)  # type: ignore[attr-defined]
    return circ * n


DEFAULT_INTERLEAVED_GATES = {
    "sx": single_pi2,
    "x": single_pi,
    "2sx": double_pi2,
    "2x": double_pi,
    "cz": cz_basic,
    "iswap": iswap_composite,
    "swap": swap_composite,
    "move_ncz_move": move_ncz_move,
    "nmove_cz_move": nmove_cz_move,
    "double_move": double_move,
    "wait": wait,
    "lru": lru,
}
