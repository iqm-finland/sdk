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

"""Base class for single- and two-qubit Clifford groups."""

import numpy as np

from .process_tomography_helper import unitary_to_pauli_transfer_matrix


def get_hash_string_from_clifford_unitary(unitary: np.ndarray) -> str:
    """Outputs a unique string representation for the provided Clifford unitary.

    The hash string is computed by first converting the unitary to the corresponding Pauli transfer matrix.
    Note that the pauli transfer matrices of 1- and 2-qubit clifford gates only contain values 1, 0, and -1,
    and each row of the matrix contains exactly one element with an absolute value of 1.0.
    Importantly, the hash strings are unique, which enables us to construct a reverse mapping from
    the hash string to the clifford index.

    Note: the hash string is not affected by global phase factors

    Returns:
        unique string corresponding to the provided unitary.

    """
    number_of_qubits = int(np.log2(unitary.shape[0]))
    pauli_transfer_matrix = unitary_to_pauli_transfer_matrix(unitary, number_of_qubits=number_of_qubits)
    string_representation = _get_hash_string_from_clifford_pauli_transfer_matrix(pauli_transfer_matrix)
    return string_representation


def _get_hash_string_from_clifford_pauli_transfer_matrix(pauli_transfer_matrix: np.ndarray) -> str:
    """Outputs a unique string representation for the provided Pauli transfer matrix of a Clifford gate.

    Note that the pauli transfer matrices of 1- and 2-qubit clifford gates only contain values 1, 0, and -1,
    and each row of the matrix contains exactly one element with an absolute value of 1.0. To obtain
    a unique string representation, we concatenate the column indices corresponding to elements with an absolute
    value of 1.0 and interleave a character corresponding to the sign of the element.

    As an example, suppose that the pauli_transfer_matrix is given by the array ``np.array([[1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0]])``. In this case, the string representation
    is ``'p0m2p1m3'``, where 'p' and 'm' are used to denote the sign (plus/minus).

    Returns:
        unique string corresponding to the provided pauli transfer matrix of a Clifford gate.

    """
    str_representation = ""
    number_of_rows = pauli_transfer_matrix.shape[0]
    for i_row in range(number_of_rows):
        # Find the indices of elements with a value of 1.0 or -1.0. For Pauli transfer matrices of Cliffords,
        # there should be exactly one +-1 on each row
        indices_of_abs_ones = np.argwhere(abs(pauli_transfer_matrix[i_row, :]) > 1e-6)
        if len(indices_of_abs_ones) == 1:
            idx_of_abs_one = indices_of_abs_ones[0, 0]
            sign_of_abs_one = pauli_transfer_matrix[i_row, idx_of_abs_one]
        else:
            raise ValueError(
                "Invalid pauli matrix; Each row should have exacty one non-zero element with absolute value of 1"
            )
        if sign_of_abs_one > 0:
            str_representation += "p"
        else:
            str_representation += "m"
        str_representation += str(idx_of_abs_one)
    return str_representation
