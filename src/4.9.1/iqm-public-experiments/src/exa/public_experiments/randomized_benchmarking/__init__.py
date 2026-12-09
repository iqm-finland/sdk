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

"""Experiments for benchmarking arbitrary Clifford gates and circuits."""

__all__ = [
    "CUSTOM_SCHEDULING",
    "INTERLEAVED_SEQUENCE",
    "INTERLEAVED_SEQUENCE_COUNT",
    "NO_GATE",
    "NUMBER_OF_CLIFFORDS",
    "NUMBER_OF_SINGLE_QUBIT_CLIFFORDS",
    "ROOT_SEED",
    "SEQUENCE_INDEX",
    "TABLE",
    "TOTAL_NUMBER_OF_CLIFFORDS",
    "BitFlipOption",
    "CZBasicOption",
    "Circuit",
    "Clifford1QbDecompositionOption",
    "IRBCZGate",
    "NativeInstruction",
    "RBSXGate",
    "RBXGate",
    "RandomizedBenchmarking",
    "RandomizedBenchmarkingOptions",
    "add_central_component_to_double_move",
    "add_routing_locus_for_move_cz_move",
    "analyze_fidelity",
    "create_all_kronecker_product_combinations",
    "get_1qb_cliffords_decomposition",
    "get_2qb_clifford_circuit_from_index",
    "get_cz_circuit",
    "get_default_sweeps_rb",
    "get_hash_string_from_clifford_unitary",
    "get_pauli_basis_states_1qb",
    "unitary_to_pauli_transfer_matrix",
]

from .analysis import (
    INTERLEAVED_SEQUENCE,
    INTERLEAVED_SEQUENCE_COUNT,
    NO_GATE,
    NUMBER_OF_CLIFFORDS,
    ROOT_SEED,
    SEQUENCE_INDEX,
    analyze_fidelity,
)
from .circuit_2qb import Circuit, NativeInstruction
from .clifford_decomposition_1qb import (
    NUMBER_OF_SINGLE_QUBIT_CLIFFORDS,
    Clifford1QbDecompositionOption,
    get_1qb_cliffords_decomposition,
)
from .clifford_decomposition_2qb import (
    TOTAL_NUMBER_OF_CLIFFORDS,
    CZBasicOption,
    get_2qb_clifford_circuit_from_index,
    get_cz_circuit,
)
from .clifford_generator import TABLE
from .clifford_group_base import get_hash_string_from_clifford_unitary
from .irb_cz import IRBCZGate
from .process_tomography_helper import unitary_to_pauli_transfer_matrix
from .randomized_benchmarking_base import (
    CUSTOM_SCHEDULING,
    BitFlipOption,
    RandomizedBenchmarking,
    RandomizedBenchmarkingOptions,
    add_central_component_to_double_move,
    add_routing_locus_for_move_cz_move,
    get_default_sweeps_rb,
)
from .rb_sqb import RBSXGate, RBXGate
from .state_tomography_helper import (
    create_all_kronecker_product_combinations,
    get_pauli_basis_states_1qb,
)
