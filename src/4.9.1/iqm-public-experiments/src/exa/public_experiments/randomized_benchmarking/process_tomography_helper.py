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

"""Helper function for analyzing process tomography measurements with n qubits."""

import numpy as np

from .state_tomography_helper import (
    create_all_kronecker_product_combinations,
    get_pauli_basis_states_1qb,
)


def unitary_to_pauli_transfer_matrix(unitary: np.ndarray, number_of_qubits: int = 1) -> np.ndarray:
    r"""Computes the Pauli transfer matrix corresponding to a n-qubit unitary operation.

    The elements of the Pauli transfer matrix are defined as :math:`\mathrm{PTM}_{ml} =
    \mathrm{Tr}(P_m UP_l U^\dagger)`, where :math:`P_l` and :math:`P_m` belong to the set of normalized
    n-qubit Pauli basis states :math:`\{I/\sqrt{2}, \sigma_x/\sqrt{2}, \sigma_y/\sqrt{2}, \sigma_z/\sqrt{2} \}
    ^{\otimes n_\mathrm{qb}}`, and :math:`U` corresponds to the unitary of interest.

    Args:
        unitary: 2d numpy array corresponding to the n-qubit unitary. The dimensions of the unitary should satisfy
            ``2**number_of_qubits x 2**number_of_qubits``.
        number_of_qubits: number of qubits
    Returns:
        - The Pauli transfer matrix corresponding to the unitary. The Pauli transfer matrix is a 2d numpy array with
          dimensions ``4**number_of_qubits x 4**number_of_qubits``.

    """
    if unitary.shape != (2**number_of_qubits, 2**number_of_qubits):
        raise ValueError(f"Shape of the unitary does not match the number of qubits, {number_of_qubits}.")
    pauli_transfer_matrix = np.zeros((4**number_of_qubits, 4**number_of_qubits))
    # Generate n-qubit normalized Pauli basis states.
    pauli_basis_states_1qb = get_pauli_basis_states_1qb()
    pauli_basis_states_nqb = create_all_kronecker_product_combinations(number_of_qubits, pauli_basis_states_1qb)
    for i_row, p_i in enumerate(pauli_basis_states_nqb):
        # p_i corresponds to P_i, i.e., the i'th n-qubit normalized Pauli basis state
        for j_col, p_j in enumerate(pauli_basis_states_nqb):
            # p_j corresponds to P_j, i.e., the j'th n-qubit normalized Pauli basis state
            # Note that we take the real part since the entries of a PTM are real values between -1 and 1.
            pauli_transfer_matrix[i_row, j_col] = np.real(np.trace(p_i.dot(unitary.dot(p_j.dot(unitary.conj().T)))))
    return pauli_transfer_matrix
