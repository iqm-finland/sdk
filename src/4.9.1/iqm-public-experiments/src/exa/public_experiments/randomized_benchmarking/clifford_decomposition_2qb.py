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

"""Decompositions of two-qubit Clifford gates into native X and Y rotations and CZ implementations"""

from __future__ import annotations

from enum import StrEnum
from os.path import abspath, dirname, join

from iqm.pulse.circuit_operations import CircuitOperationList
from iqm.pulse.quantum_ops import QuantumOpTable

from .clifford_decomposition_1qb import NUMBER_OF_SINGLE_QUBIT_CLIFFORDS

TOTAL_NUMBER_OF_CLIFFORDS = 11520
"""Total number of 2QB Cliffords."""

SINGLE_QUBIT_LIKE_2QB_CLIFFORDS = 576  # NUMBER_OF_SINGLE_QUBIT_CLIFFORDS**2
"""Number of 2QB Cliffords using 0 CZ gates."""

CNOT_LIKE_CLIFFORDS = 5184
"""Number of 2QB Cliffords using 1 CZ gate."""

ISWAP_LIKE_CLIFFORDS = 5184
"""Number of 2QB Cliffords using 2 CZ gates."""

SWAP_LIKE_CLIFFORDS = 576
"""Number of 2QB Cliffords using 3 CZ gates."""

S1_INDICES = [0, 10, 11]
"""Indices of single qubit Cliffords which can be appended at the end of the target qubit circuit for a CNOT-like
2QB Clifford."""

S1_X90_INDICES = [4, 22, 7]
"""Indices of single qubit Cliffords which can be appended at the end of the control qubit circuit for an iSWAP-like
2QB Clifford."""

S1_Y90_INDICES = [6, 20, 9]
"""Indices of single qubit Cliffords which can be appended at the end of the control qubit circuit for a CNOT-like
2QB Clifford or target qubit circuit of an iSWAP-like 2QB Clifford."""


class CZBasicOption(StrEnum):
    """Option specifying which basic CZ implementation to use"""

    CZ_DIRECT = "cz"
    """Direct CZ gate between qubits"""

    MOVE_CZ_MOVE = "move_cz_move"
    """MOVE sandwich with a CZ gate. First qubit is the CZ qubit, second is the MOVE qubit."""

    CQC = "cqc"
    """CZ gate between next-nearest neighbour computational components."""


def get_cz_circuit(option: CZBasicOption, table: QuantumOpTable | None = None):  # noqa: ANN201
    """Get a CircuitOperationList containing the CZ circuit corresponding to the chosen option."""
    cz_circ = CircuitOperationList(num_qubits=2, table=table)
    match option:
        case CZBasicOption.CZ_DIRECT | CZBasicOption.CQC:
            cz_circ.cz(0, 1)  # type: ignore[attr-defined]
        case CZBasicOption.MOVE_CZ_MOVE:
            cz_circ.cz_n(1, 0, 1, impl_name="move_cz_move")  # type: ignore[attr-defined]
    return cz_circ


def get_2qb_clifford_circuit_from_index(
    idx: int,
    single_qb_decomposition: dict[int, CircuitOperationList],
    cz_circuit: CircuitOperationList,
    table: QuantumOpTable | None = None,
) -> CircuitOperationList:
    """Outputs a circuit containing a list of native instructions needed to realize
    the ``idx``'th two-qubit Clifford gate.

    Indices 0-575 are reserved for the single-qubit like clifford gates. Indices 576 - 5759 are reserved for
    cnot-like clifford gates. Indices 5760-10943 are reserved for iSWAP-like clifford gates. Indices
    10944-11519 are reserved for SWAP-like clifford gates.

    Note:
        The circuit should be stored after it has been determined for the first time
        to avoid unnecessary re-computations.

    Args:
        idx: unique index identifying the two-qubit Clifford gate. Indices 0-11519 are used to identify two-qubit
            clifford gates.
        single_qb_decomposition: dictionary mapping indices to single qubit Clifford circuits
        cz_circuit: A circuit implementing a CZ gate.
        table: table of QuantumOps

    Returns:
        A circuit implementing the Clifford

    """
    if idx >= TOTAL_NUMBER_OF_CLIFFORDS or idx <= -1:
        raise ValueError(f"Clifford index should be between 0 and {TOTAL_NUMBER_OF_CLIFFORDS - 1}")

    if idx < SINGLE_QUBIT_LIKE_2QB_CLIFFORDS:
        circuit = get_circuit_for_single_qubit_like_2qb_clifford(idx, single_qb_decomposition, table)
    elif idx < SINGLE_QUBIT_LIKE_2QB_CLIFFORDS + CNOT_LIKE_CLIFFORDS:
        circuit = get_circuit_for_cnot_like_2qb_clifford(
            idx - SINGLE_QUBIT_LIKE_2QB_CLIFFORDS, single_qb_decomposition, cz_circuit, table
        )
    elif idx < SINGLE_QUBIT_LIKE_2QB_CLIFFORDS + CNOT_LIKE_CLIFFORDS + ISWAP_LIKE_CLIFFORDS:
        circuit = get_circuit_for_iswap_like_2qb_clifford(
            idx - (SINGLE_QUBIT_LIKE_2QB_CLIFFORDS + CNOT_LIKE_CLIFFORDS), single_qb_decomposition, cz_circuit, table
        )
    else:
        circuit = get_circuit_for_swap_like_2qb_clifford(
            idx - (SINGLE_QUBIT_LIKE_2QB_CLIFFORDS + CNOT_LIKE_CLIFFORDS + ISWAP_LIKE_CLIFFORDS),
            single_qb_decomposition,
            cz_circuit,
            table,
        )

    return circuit


def get_mapping_from_hash_string_to_idx() -> dict[str, int]:
    """Outputs a dictionary containing a mapping from the hash string of each clifford gate to the index of the
    clifford gate.

    Returns:
        dictionary from the hash string of each clifford gate to the index of the clifford gate.

    """
    hash_table_path = join(abspath(dirname(__file__)), "clifford_group_2qb_hash_table.txt")
    try:
        with open(hash_table_path, encoding="utf-8") as file:
            hash_table = [line.rstrip("\n") for line in file]
        # Convert the hash table into a dictionary from a hash value to the gate index
        if len(hash_table) == 0:
            raise ValueError(f"the file containing the 2QB Clifford group hashes, {hash_table_path} is empty")
        return dict(zip(hash_table, range(len(hash_table))))
    except FileNotFoundError as error:
        raise FileNotFoundError(
            f"the file containing the 2QB Clifford group hashes was not found in the location {hash_table_path}"
        ) from error


def get_circuit_for_single_qubit_like_2qb_clifford(
    idx: int,
    single_qb_decomposition: dict[int, CircuitOperationList],
    table: QuantumOpTable | None = None,
) -> CircuitOperationList:
    r"""Returns a circuit containing native instructions for ``idx``'th single-qubit-like two-qubit Clifford gate.

    The single-qubit-like two-qubit Clifford gate consists of single-qubit Clifford gates applied to both qubits:

    |    ``(QB0)``  -- ``C1(idx0)`` --
    |    ``(QB1)``  -- ``C1(idx1)`` --

    The index ``idx`` is related to the indices of the single-qubit cliffords C1 through ``idx = idx0 + 24 * idx1``.

    Args:
        idx: unique index identifying the single-qubit like two-qubit Clifford gate. Indices 0 to ``24**2 - 1``
            are used to identify single-qubit like two-qubit Clifford gates.
        single_qb_decomposition: dictionary mapping indices to single qubit Clifford circuits
        table: table of QuantumOps
    Returns:
        A circuit implementing the Clifford.

    """
    if idx >= SINGLE_QUBIT_LIKE_2QB_CLIFFORDS or idx <= -1:
        raise ValueError(
            f"Index for single-qubit like clifford should be between 0 and {SINGLE_QUBIT_LIKE_2QB_CLIFFORDS - 1}"
        )
    circuit = CircuitOperationList(num_qubits=2, table=table)
    circuit.barrier()
    idx_qb0_clifford = idx % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
    idx_qb1_clifford = idx // NUMBER_OF_SINGLE_QUBIT_CLIFFORDS

    circuit.compose(single_qb_decomposition[idx_qb0_clifford], [0])
    circuit.compose(single_qb_decomposition[idx_qb1_clifford], [1])
    circuit.barrier()
    return circuit


def get_circuit_for_cnot_like_2qb_clifford(
    idx: int,
    single_qb_decomposition: dict[int, CircuitOperationList],
    cz_circuit: CircuitOperationList,
    table: QuantumOpTable | None = None,
) -> CircuitOperationList:
    """Returns a circuit containing native instructions for ``idx``'th cnot-like two-qubit Clifford gate.

    The CNOT-like two-qubit Clifford gates have the following structure:

    |    ``(QB0)  --C1--•--S1--      --C1(idx0)--•--S1(idx2)------``
    |    ``             |        ->              |                ``
    |    ``(QB1)  --C1--⊕--S1--      --C1(idx1)--•--S1^Y90(idx3)--``

    Here, ``S1`` contains the gates ``[(I,), (Y_90, X_90), (X_M90, Y_M90)]`` and ``S1^Y90`` contains the gates
    ``[(Y_90,), (Y_180, X_90), (X_M90, Y_M90, X_90)]``.
    The index ``idx`` is related to the indices of the single-qubit cliffords and gates in the S1 groups
    through ``idx = idx0 + 24 * idx1 + 24**2 * idx2 + 3 * 24**2 * idx3``.

    Args:
        idx: unique index identifying the CNOT-like two-qubit Clifford gate. Indices 0 to ``3**2 * 24**2 - 1``
            are used to identify CNOT-like two-qubit Clifford gates.
        single_qb_decomposition: dictionary mapping indices to single qubit Clifford circuits
        cz_circuit: A circuit implementing a CZ gate.
        table: table of QuantumOps
    Returns:
        A circuit implementing the Clifford.

    """
    if idx >= CNOT_LIKE_CLIFFORDS or idx <= -1:
        raise ValueError(f"Index for cnot-like clifford should be between 0 and {CNOT_LIKE_CLIFFORDS - 1}")
    idx_qb0_clifford = idx % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
    idx_qb1_clifford = (idx // NUMBER_OF_SINGLE_QUBIT_CLIFFORDS) % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
    idx_qb0_s1 = (idx // SINGLE_QUBIT_LIKE_2QB_CLIFFORDS) % 3  # 3 is the number of gates in the s1 group
    idx_qb1_s1y90 = idx // (3 * SINGLE_QUBIT_LIKE_2QB_CLIFFORDS)

    circuit = CircuitOperationList(num_qubits=2, table=table)
    circuit.barrier()
    circuit.compose(single_qb_decomposition[idx_qb0_clifford], [0])
    circuit.compose(single_qb_decomposition[idx_qb1_clifford], [1])
    circuit.compose(cz_circuit, [0, 1])
    circuit.compose(single_qb_decomposition[S1_INDICES[idx_qb0_s1]], [0])
    circuit.compose(single_qb_decomposition[S1_Y90_INDICES[idx_qb1_s1y90]], [1])
    circuit.barrier()

    return circuit


def get_circuit_for_iswap_like_2qb_clifford(
    idx: int,
    single_qb_decomposition: dict[int, CircuitOperationList],
    cz_circuit: CircuitOperationList,
    table: QuantumOpTable | None = None,
) -> CircuitOperationList:
    """Returns a circuit containing native instructions for ``idx``'th iswap-like two-qubit Clifford gate.

    The iSWAP-like two-qubit Clifford gates have the following structure:

    |    ``(QB0)  --C1--*--S1--     --C1(idx0)--•---Y_90--•--S1^Y90(idx2)--``
    |    ``             |       ->              |         |                ``
    |    ``(QB1)  --C1--*--S1--     --C1(idx1)--•--X_M90--•--S1^X90(idx3)--``

    Here, ``S1^Y90`` contains the gates ``[(Y_90,), (Y_180, X_90), (X_M90, Y_M90, X_90)]``, and
    ``S1^X90`` contains the gates ``[(X_90,), (X_90, Y_90, X_90), (Y_M90,)]``.
    The index ``idx`` is related to the indices of the single-qubit cliffords and gates in the S1 groups
    through ``idx = idx0 + 24 * idx1 + 24**2 * idx2 + 3 * 24**2 * idx3``.

    Args:
        idx: unique index identifying the iSWAP-like two-qubit Clifford gate. Indices 0 to ``3**2 * 24**2 - 1``
            are used to identify iSWAP-like two-qubit Clifford gates.
        single_qb_decomposition: dictionary mapping indices to single qubit Clifford circuits
        cz_circuit: A circuit implementing a CZ gate.
        table: table of QuantumOps
    Returns:
        circuit-object containing a list of native instructions needed to realize the two-qubit Clifford gate

    """
    if idx >= ISWAP_LIKE_CLIFFORDS or idx <= -1:
        raise ValueError(f"Index for iswap-like clifford should be between 0 and {ISWAP_LIKE_CLIFFORDS - 1}")
    idx_qb0_clifford = idx % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
    idx_qb1_clifford = (idx // NUMBER_OF_SINGLE_QUBIT_CLIFFORDS) % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
    idx_qb0_s1y90 = (idx // SINGLE_QUBIT_LIKE_2QB_CLIFFORDS) % 3  # 3 is num of gates in the S1 group
    idx_qb1_s1x90 = idx // (3 * SINGLE_QUBIT_LIKE_2QB_CLIFFORDS)

    circuit = CircuitOperationList(num_qubits=2, table=table)
    circuit.barrier()
    circuit.compose(single_qb_decomposition[idx_qb0_clifford], [0])
    circuit.compose(single_qb_decomposition[idx_qb1_clifford], [1])
    circuit.compose(cz_circuit, [0, 1])

    circuit.compose(single_qb_decomposition[6], [0])  # Y 90 rotation taken from decomp
    circuit.compose(single_qb_decomposition[5], [1])  # X -90 rotation taken from decomp
    circuit.compose(cz_circuit, [0, 1])

    circuit.compose(single_qb_decomposition[S1_Y90_INDICES[idx_qb0_s1y90]], [0])
    circuit.compose(single_qb_decomposition[S1_X90_INDICES[idx_qb1_s1x90]], [1])
    circuit.barrier()

    return circuit


def get_circuit_for_swap_like_2qb_clifford(
    idx: int,
    single_qb_decomposition: dict[int, CircuitOperationList],
    cz_circuit: CircuitOperationList,
    table: QuantumOpTable | None = None,
) -> CircuitOperationList:
    """Returns a circuit containing native instructions for ``idx``'th swap-like two-qubit Clifford gate.

    The SWAP-like two-qubit Clifford gates have the following structure:

    | ``(QB0)  --C1--x--     --C1(idx0)--•-Y_M90--•--Y_90--•-------``
    | ``            |   ->              |        |        |       ``
    | ``(QB1)  --C1--x--     --C1(idx1)--•--Y_90--•-Y_M90--•--Y_90-``

    The index ``idx`` is related to the indices of the single-qubit cliffords C1 through ``idx = idx0 + 24 * idx1``.

    Args:
        idx: unique index identifying the SWAP-like two-qubit Clifford gate. Indices 0 to ``24**2 - 1``
            are used to identify SWAP-like two-qubit Clifford gates.
        single_qb_decomposition: dictionary mapping indices to single qubit Clifford circuits
        cz_circuit: A circuit implementing a CZ gate.
        table: table of QuantumOps
    Returns:
        circuit-object containing a list of native instructions needed to realize the two-qubit Clifford gate

    """
    if idx >= SWAP_LIKE_CLIFFORDS or idx <= -1:
        raise ValueError(f"Index for swap-like clifford should be between 0 and {SWAP_LIKE_CLIFFORDS - 1}")
    idx_qb0_clifford = idx % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
    idx_qb1_clifford = (idx // NUMBER_OF_SINGLE_QUBIT_CLIFFORDS) % NUMBER_OF_SINGLE_QUBIT_CLIFFORDS

    circuit = CircuitOperationList(num_qubits=2, table=table)
    circuit.barrier()
    circuit.compose(single_qb_decomposition[idx_qb0_clifford], [0])
    circuit.compose(single_qb_decomposition[idx_qb1_clifford], [1])
    circuit.compose(cz_circuit, [0, 1])

    circuit.compose(single_qb_decomposition[7], [0])  # Y -90 rotation taken from decomp
    circuit.compose(single_qb_decomposition[6], [1])  # Y 90 rotation taken from decomp
    circuit.compose(cz_circuit, [0, 1])

    circuit.compose(single_qb_decomposition[6], [0])  # Y 90 rotation taken from decomp
    circuit.compose(single_qb_decomposition[7], [1])  # Y -90 rotation taken from decomp
    circuit.compose(cz_circuit, [0, 1])

    circuit.compose(single_qb_decomposition[6], [1])  # Y 90 rotation taken from decomp
    circuit.barrier()

    return circuit
