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

"""The star QPU geometry, whose physical qubits all couple to one central computational resonator."""

from typing import Self

from pydantic import model_validator

from iqm.qecs.qpu.base import QPU, QPUPosition
from iqm.qecs.qpu.components import Component, Coupler, Qubit, Resonator

_STAR_RESONATOR = Resonator(name="COMPR1")
"""The central computational resonator :meth:`StarQPU.from_qubit_count` generates."""

_QUBIT_ROW_OFFSET = 2.0
"""How far above and below the central resonator :meth:`StarQPU._star_layout` puts the two qubit rows."""


class StarQPU(QPU):
    """A star QPU, whose every physical qubit couples to one central computational resonator."""

    @classmethod
    def from_qubit_count(cls: type[Self], num_qubits: int) -> Self:
        """Build the star QPU of a given size, coupling ``QB1`` to ``QB{num_qubits}`` to one resonator.

        Args:
            num_qubits: Number of physical qubits around the central computational resonator.

        Returns:
            The star QPU of that size, whose coupler ``COMPR1-QB{i}`` joins ``QB{i}`` to ``COMPR1``, and
            its layout.

        Raises:
            ValueError: *num_qubits* is less than one, which is not a star.

        """
        if num_qubits < 1:
            raise ValueError(f"A star QPU has at least one physical qubit, not {num_qubits!r}.")

        qubits = tuple(Qubit.from_physical_index(physical_index=physical_index) for physical_index in range(num_qubits))

        return cls(
            qubits=qubits,
            computational_resonators=(_STAR_RESONATOR,),
            couplers=tuple(Coupler(components=(_STAR_RESONATOR, qubit)) for qubit in qubits),
            layout=cls._star_layout(_STAR_RESONATOR, qubits),
        )

    @model_validator(mode="after")
    def validate_star_graph_structure(self) -> Self:
        """Determines that every qubit has degree 1 in the graph, and that the resonator connects every qubit."""
        # One resonator, because the checks below speak of "the" center of the star
        if len(self.computational_resonators) != 1:
            raise ValueError(
                "Invalid architecture: a star QPU has exactly one computational resonator, not "
                f"{len(self.computational_resonators)}."
            )

        resonator = self.computational_resonators[0]

        # Every coupler reaches the center, so no qubit couples straight to another qubit
        for coupler in self.couplers:
            if resonator not in coupler.components:
                raise ValueError(
                    f"Invalid architecture: coupler {coupler.name!r} does not connect to the central "
                    f"computational resonator {resonator.name!r}."
                )

        # Each qubit hangs off the center by exactly one coupler, so none is isolated or doubly coupled
        degrees = self.degrees
        for qubit in self.qubits:
            qubit_degree = degrees[qubit]
            if qubit_degree != 1:
                raise ValueError(
                    f"Invalid architecture: qubit {qubit.name!r} is connected to {qubit_degree} components (not one)."
                )

        return self

    @staticmethod
    def _star_layout(resonator: Resonator, qubits: tuple[Qubit, ...]) -> dict[Component, QPUPosition]:
        """Position the components of a star in the plane, reading the geometry off the physical indices.

        The central computational resonator sits at the origin. The qubits fill two rows around it,
        one unit apart and centered on it, an even physical index going above and an odd one below,
        so that a device of six qubits is laid out as::

            QB1   QB3   QB5
             |     |     |
             +---COMPR---+
             |     |     |
            QB2   QB4   QB6

        Args:
            resonator: The central computational resonator.
            qubits: The qubits coupled to *resonator*.

        Returns:
            The position of the resonator and of every qubit, keyed by the component it positions.
            If the number of qubits is odd, the last qubit sits on the top row.

        """
        resonator_positions: dict[Component, QPUPosition] = {resonator: (0.0, 0.0)}
        # columns = {"QB1": 0, "QB2": 0, "QB3": 1, "QB4": 1, "QB5": 2, ...}
        columns = {qubit: qubit.physical_index // 2 for qubit in qubits}
        # columns = [0,0,1,1,2,2,...,5,5] -> center == 2.5
        # [column - center for column in columns] == [-2.5, -2.5, -1.5, -1.5, ..., 2.5, 2.5]
        center = (min(columns.values()) + max(columns.values())) / 2

        return {
            **resonator_positions,
            **{
                qubit: (column - center, (-1) ** qubit.physical_index * _QUBIT_ROW_OFFSET)
                for qubit, column in columns.items()
            },
        }
