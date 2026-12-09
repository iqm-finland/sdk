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

"""Constants for the compiler."""

import stim

STIM_SINGLE_QUBIT_GATES = [
    "I",
    "X",
    "Y",
    "Z",
    "C_NXYZ",
    "C_NZYX",
    "C_XNYZ",
    "C_XYNZ",
    "C_XYZ",
    "C_ZNYX",
    "C_ZYNX",
    "C_ZYX",
    "H",
    "H_NXY",
    "H_NXZ",
    "H_NYZ",
    "H_XY",
    "H_YZ",
    "S",
    "SQRT_X",
    "SQRT_X_DAG",
    "SQRT_Y",
    "SQRT_Y_DAG",
    "S_DAG",
]

STIM_TWO_QUBIT_GATES = [
    "CNOT",
    "CX",
    "CXSWAP",
    "CY",
    "CZ",
    "CZSWAP",
    "II",
    "ISWAP",
    "ISWAP_DAG",
    "SQRT_XX",
    "SQRT_XX_DAG",
    "SQRT_YY",
    "SQRT_YY_DAG",
    "SQRT_ZZ",
    "SQRT_ZZ_DAG",
    "SWAP",
    "SWAPCX",
    "SWAPCZ",
    "XCX",
    "XCY",
    "XCZ",
    "YCX",
    "YCY",
    "YCZ",
    "ZCX",
    "ZCY",
    "ZCZ",
]

STIM_MEASUREMENT_AND_RESET = [
    "M",
    "MR",
    "MRX",
    "MRY",
    "MRZ",
    "MX",
    "MY",
    "MZ",
    "R",
    "RX",
    "RY",
    "RZ",
]

STIM_ANNOTATIONS = [
    "DETECTOR",
    "MPAD",
    "OBSERVABLE_INCLUDE",
    "QUBIT_COORDS",
    "SHIFT_COORDS",
]

STIM_SINGLE_QUBIT_GATE_SET = frozenset(STIM_SINGLE_QUBIT_GATES)
STIM_TWO_QUBIT_GATE_SET = frozenset(STIM_TWO_QUBIT_GATES)
STIM_ANNOTATION_SET = frozenset(STIM_ANNOTATIONS)
STIM_RESET_INSTRUCTIONS = frozenset({"R", "RX", "RY", "RZ"})
STIM_MEASUREMENT_INSTRUCTIONS = frozenset(STIM_MEASUREMENT_AND_RESET) - STIM_RESET_INSTRUCTIONS


STIM_TABLEAU_TO_GATES = {str(stim.Tableau.from_named_gate(gate)): gate for gate in STIM_SINGLE_QUBIT_GATES}


STIM_TWO_QUBIT_GATES_TO_CZ_DECOMPOSITION = {
    "CZ": ("", "CZ i j", ""),
    "CX": ("H j", "CZ i j", "H j"),
    "CY": ("C_XYZ j", "CZ i j", "C_ZYX j"),
    "SQRT_XX": ("H i j", "CZ i j", "C_XNYZ i j"),
    "SQRT_XX_DAG": ("H i j", "CZ i j", "C_XYZ i j"),
    "SQRT_YY": ("C_XYZ i j", "CZ i j", "SQRT_X_DAG i j"),
    "SQRT_YY_DAG": ("C_XYZ i \n C_XNYZ j", "CZ i j", "SQRT_X_DAG i \n H_NYZ j"),
    "SQRT_ZZ": ("", "CZ i j", "S i j"),
    "SQRT_ZZ_DAG": ("", "CZ i j", "S_DAG i j"),
    "XCX": ("H i j", "CZ i j", "H i j"),
    "XCY": ("H i \n C_XYZ j", "CZ i j", "H i \n C_ZYX j"),
    "XCZ": ("H i", "CZ i j", "H i"),
    "YCX": ("C_XYZ i \n H j", "CZ i j", "C_ZYX i \n H j"),
    "YCY": ("C_XYZ i j", "CZ i j", "C_ZYX i j"),
    "YCZ": ("C_XYZ i ", "CZ i j", "C_ZYX i"),
}

STIM_TWO_QUBIT_GATES_TO_CZSWAP_DECOMPOSITION = {
    "ISWAP": ("", "CZSWAP i j", "S i j"),
    "ISWAP_DAG": ("", "CZSWAP i j", "S_DAG i j"),
    "SWAPCZ": ("", "CZSWAP i j", ""),
    "CZSWAP": ("", "CZSWAP i j", ""),
    "CXSWAP": ("H j", "CZSWAP i j", "H i"),
    "SWAPCX": ("H i", "CZSWAP i j", "H j"),
}
