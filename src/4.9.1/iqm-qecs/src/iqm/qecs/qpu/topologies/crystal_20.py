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

"""A 20-qubit Crystal QPU."""

from iqm.qecs.qpu.components import Coupler, Qubit
from iqm.qecs.qpu.geometry import LatticeQPU

crystal_20_qpu = LatticeQPU(
    qubits=tuple(Qubit(name=f"QB{physical_index + 1}") for physical_index in range(20)),
    couplers=tuple(
        Coupler(components=(Qubit(name=f"QB{first_index}"), Qubit(name=f"QB{second_index}")))
        for first_index, second_index in (
            (1, 2),
            (1, 4),
            (2, 5),
            (3, 4),
            (3, 8),
            (4, 5),
            (4, 9),
            (5, 6),
            (5, 10),
            (6, 7),
            (6, 11),
            (7, 12),
            (8, 9),
            (8, 13),
            (9, 10),
            (9, 14),
            (10, 11),
            (10, 15),
            (11, 12),
            (11, 16),
            (12, 17),
            (13, 14),
            (14, 15),
            (14, 18),
            (15, 16),
            (15, 19),
            (16, 17),
            (16, 20),
            (18, 19),
            (19, 20),
        )
    ),
    layout={
        Qubit(name="QB1"): (1, -3),
        Qubit(name="QB2"): (2, -2),
        Qubit(name="QB3"): (-1, -3),
        Qubit(name="QB4"): (0, -2),
        Qubit(name="QB5"): (1, -1),
        Qubit(name="QB6"): (2, 0),
        Qubit(name="QB7"): (3, 1),
        Qubit(name="QB8"): (-2, -2),
        Qubit(name="QB9"): (-1, -1),
        Qubit(name="QB10"): (0, 0),
        Qubit(name="QB11"): (1, 1),
        Qubit(name="QB12"): (2, 2),
        Qubit(name="QB13"): (-3, -1),
        Qubit(name="QB14"): (-2, 0),
        Qubit(name="QB15"): (-1, 1),
        Qubit(name="QB16"): (0, 2),
        Qubit(name="QB17"): (1, 3),
        Qubit(name="QB18"): (-3, 1),
        Qubit(name="QB19"): (-2, 2),
        Qubit(name="QB20"): (-1, 3),
    },
)
