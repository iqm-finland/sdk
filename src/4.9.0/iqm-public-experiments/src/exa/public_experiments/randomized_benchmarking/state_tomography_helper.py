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

"""Helper functions for creating and analyzing state tomography measurements with n qubits.

For more information on state tomography see, e.g., Sec. 3.6 of :cite:`Heinsoo_2019` or
Sec. 3.1 of :cite:`Greenbaum_2015`.
"""

import itertools

import numpy as np

# Throughout the code, the measurement (basis) rotations for the n qubits are constructed such that
# the measurement rotation for qubit 0 changes the slowest (outermost loop), whereas the measurement
# rotation for the qubit with the largest index changes the fastest (innermost loop).


def get_pauli_basis_states_1qb() -> list[np.ndarray]:
    r"""Outputs single-qubit Pauli basis states that are obtained by normalizing the ordinary Pauli matrices by
    :math:`\sqrt{2}`.

    Returns:
        A List of 2d numpy arrays containing the normalized single-qubit Pauli matrices :math:`\{ I/\sqrt{2},
        \sigma_x/\sqrt{2}, \sigma_y/\sqrt{2}, \sigma_z/\sqrt{2} \}`.

    """
    # Single-qubit pauli matrices normalized by square root of two
    pauli_0 = 1.0 / np.sqrt(2.0) * np.array([[1.0, 0.0], [0.0, 1.0]])

    pauli_x = 1.0 / np.sqrt(2.0) * np.array([[0.0, 1.0], [1.0, 0.0]])

    pauli_y = 1.0 / np.sqrt(2.0) * np.array([[0.0, -1.0j], [1.0j, 0.0]])

    pauli_z = 1.0 / np.sqrt(2.0) * np.array([[1.0, 0.0], [0.0, -1.0]])

    pauli_basis_states = [pauli_0, pauli_x, pauli_y, pauli_z]
    return pauli_basis_states


def create_all_kronecker_product_combinations(
    number_of_qubits: int, single_qubit_matrices: list[np.ndarray]
) -> list[np.ndarray]:
    r"""Builds the kronecker product of all combinations of the inputted single-qubit matrices given
    the number of qubits.

    As an example, suppose that the single-qubit matrices contained the unitaries :math:`\{I, X\}` and we
    want to construct all the Kronecker product combinations for 3 qubits, then the outputted list would contain
    the product matrices in the following order :math:`\{I \otimes I \otimes I,  I \otimes I \otimes X,
    I \otimes X \otimes I, I \otimes X \otimes X, X \otimes I \otimes I,  X \otimes I \otimes X,
    X \otimes X \otimes I, X \otimes X \otimes X\}`, i.e., the first qubit corresponds to the outermost
    loop and the last qubit corresponds to the innermost loop.

    Args:
        number_of_qubits: Number of qubits
        single_qubit_matrices: List of single-qubit matrices

    Returns:
        List of matrices of all possible Kronecker products generated from the single-qubit matrices

    """
    kronecker_product_combinations_list = [
        build_kronecker_product(idx, single_qubit_matrices)
        for idx in itertools.product(*[range(len(single_qubit_matrices))] * number_of_qubits)
    ]

    return kronecker_product_combinations_list


def build_kronecker_product(index: tuple[int, ...], single_qubit_matrices: list[np.ndarray]) -> np.ndarray:
    r"""Computes the kronecker product of multiple single-qubit matrices. The matrices may naturally correspond
    to either basis states of the density matrix or unitary rotations. As an example, suppose that the inputted
    single-qubit matrices are the unitaries corresponding to :math:`\{I, X, Y\}`, and we have
    ``index = (2, 1, 0)``, then the outputted Kronecker product  is :math:`Y \otimes X \otimes I`.

    Args:
        index: Tuple with length matching the number of qubits and which contains indices ranging
            from 0 to ``len(single_qubit_matrices)-1``. Using a tuple (0, 1) for 2 qubits, would result in
            a kronecker product of the first and second matrix in ``single_qubit_matrices``.
        single_qubit_matrices: List of single-qubit 2-by-2 matrices as 2D numpy arrays.

    Returns:
        Kronecker product of the desired matrices, i.e. a new matrix

    """
    multi_kronecker = np.array([1.0])
    for index_i in index:
        multi_kronecker = np.kron(multi_kronecker, single_qubit_matrices[index_i])
    return multi_kronecker
