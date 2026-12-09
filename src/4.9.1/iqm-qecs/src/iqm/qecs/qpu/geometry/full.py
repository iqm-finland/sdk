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

"""The virtual all-to-all QPU geometry, which no chip realizes."""

import itertools
from typing import Self

from exa.common.qcm_data import ChipTopology
from iqm.qecs.qpu.base import QPU
from iqm.qecs.qpu.circuit_layout import CircuitLayout


class FullQPU(QPU):
    """A virtual all-to-all QPU, carrying a coupler for every pair of its physical qubits."""

    @classmethod
    def from_qubit_count(cls: type[Self], num_qubits: int) -> Self:
        """Build the all-to-all QPU of a given size over ``QB1`` to ``QB{num_qubits}``.

        Args:
            num_qubits: Number of physical qubits.

        Returns:
            The QPU of that size, whose coupler ``QB{i}-QB{j}`` joins ``QB{i}`` to ``QB{j}``.

        Raises:
            ValueError: *num_qubits* is not positive.

        """
        if num_qubits <= 0:
            raise ValueError(f"A QPU has a positive number of physical qubits, not {num_qubits!r}.")

        return cls.from_layout(layout=CircuitLayout.from_qubit_count(num_qubits))

    @classmethod
    def from_layout(cls: type[Self], layout: CircuitLayout) -> Self:
        """Build the all-to-all QPU running the components of a circuit layout.

        Meant for simulations that know the circuit layout but not the chip it runs on.

        Args:
            layout: Circuit layout containing the components of the virtual QPU.

        Returns:
            A QPU of the layout's qubits and computational resonators, every pair of which is coupled.

        """
        return cls(
            qubits=layout.qubit_names,
            computational_resonators=layout.resonator_names,
            couplers=tuple(itertools.combinations(layout.component_names, 2)),
        )

    @classmethod
    def from_chip_topology(cls: type[Self], chip_topology: ChipTopology) -> Self:
        """Unavailable, because a full QPU is virtual and no chip realizes it.

        Args:
            chip_topology: Topology of the chip, which this method ignores.

        Raises:
            NotImplementedError: Always.

        """
        raise NotImplementedError("A full QPU is virtual, so there is no chip topology to build it from.")
