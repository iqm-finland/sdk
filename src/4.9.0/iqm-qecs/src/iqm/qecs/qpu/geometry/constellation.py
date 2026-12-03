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

"""The constellation QPU geometry, forming a bipartite rhombille graph around its central elements."""

from typing import Self

import networkx as nx
from pydantic import model_validator

from iqm.qecs.qpu.base import QPU
from iqm.qecs.qpu.components import Component, Coupler, Qubit, Resonator

_MAX_STAR_SIZE = 6
"""Number of qubits one central element couples to, reached by every central element away from the boundary."""
_MAX_CENTRAL_ELEMENTS_PER_QUBIT = 3
"""Number of central elements one qubit couples to, reached by every qubit away from the boundary."""
_STAR_OFFSETS = ((-1, -1), (1, -1), (-2, 0), (2, 0), (-1, 1), (1, 1))
"""Positions of the six qubits of a star relative to its central qubit, on the grid :meth:`from_grid` places."""


def _row_major(position: tuple[int, int]) -> tuple[int, int]:
    """Sort key ordering grid positions row by row, as :meth:`ConstellationQPU.from_grid` names components."""
    x, y = position
    return y, x


class ConstellationQPU(QPU):
    """A constellation QPU, built from stars of six qubits coupled to one central element each.

    Each qubit couples to three central elements, and through them reaches twelve neighboring
    qubits. The central elements are either all computational resonators or all qubits, and the
    connectivity forms a bipartite rhombille graph.
    """

    @classmethod
    def from_grid(
        cls: type[Self],
        width: int,
        height: int,
        central_element_type: type[Qubit] | type[Resonator] = Qubit,
    ) -> Self:
        """Build the constellation QPU of *width* by *height* stars around central elements.

        Args:
            width: Number of stars along the x-axis.
            height: Number of stars along the y-axis.
            central_element_type: Whether the central elements are qubits or computational resonators.

        Returns:
            The constellation QPU of that shape, carrying ``width * height`` central elements.

        Raises:
            ValueError: *width* or *height* is not positive, which no grid realizes.

        """
        if width < 1 or height < 1:
            raise ValueError(
                f"A constellation is at least one star wide and one star high, not {width!r} by {height!r}."
            )

        center_positions = [(3 * x + 3, 2 * y + 1 + x % 2) for x in range(width) for y in range(height)]
        star_edges = [
            (center, (center[0] + offset_x, center[1] + offset_y))
            for center in center_positions
            for offset_x, offset_y in _STAR_OFFSETS
        ]
        positions = sorted({position for edge in star_edges for position in edge}, key=_row_major)
        # Central qubits are numbered among all qubits, central resonators apart from the qubits they couple
        qubit_positions, resonator_positions = (
            (positions, [])
            if central_element_type is Qubit
            else ([p for p in positions if p not in center_positions], sorted(center_positions, key=_row_major))
        )
        qubits = tuple(Qubit.from_physical_index(index) for index in range(len(qubit_positions)))
        resonators = tuple(Resonator.from_physical_index(-index - 1) for index in range(len(resonator_positions)))
        component_by_position: dict[tuple[int, int], Component] = {
            **dict(zip(qubit_positions, qubits, strict=True)),
            **dict(zip(resonator_positions, resonators, strict=True)),
        }

        return cls(
            qubits=qubits,
            computational_resonators=resonators,
            couplers=tuple(
                Coupler(components=(component_by_position[a], component_by_position[b])) for a, b in star_edges
            ),
        )

    @property
    def central_elements(self) -> tuple[Qubit, ...] | tuple[Resonator, ...]:
        """The central elements of the stars, sorted by physical index."""
        if self.computational_resonators:
            return self.computational_resonators

        graph = self.graph
        degrees = self.degrees
        partitions_with_central_elements = [
            partition
            for partition in nx.bipartite.sets(graph)
            if any(degrees[qubit] > _MAX_CENTRAL_ELEMENTS_PER_QUBIT for qubit in partition)
        ]
        if len(partitions_with_central_elements) != 1:
            raise ValueError(
                "Invalid architecture: the central qubits are undecided, because not exactly one partition of the "
                f"bipartite graph holds a qubit coupled to more than {_MAX_CENTRAL_ELEMENTS_PER_QUBIT} others."
            )

        return tuple(qubit for qubit in self.qubits if qubit in partitions_with_central_elements[0])

    @model_validator(mode="after")
    def validate_constellation_structure(self) -> Self:
        """Check that the QPU forms a bipartite rhombille graph around its central elements."""
        qpu_graph = self.graph

        # Connected, because the partitioning deciding the central qubits is only unique for a connected graph
        if not nx.is_connected(qpu_graph):
            raise ValueError("Invalid architecture: the ingested QPU's graph is not connected.")

        # Bipartite and planar, because the rhombille graph is and so is any subgraph of it
        if not nx.is_bipartite(qpu_graph):
            raise ValueError("Invalid architecture: the ingested QPU's graph is not bipartite.")
        is_qpu_graph_planar, _ = nx.check_planarity(qpu_graph)
        if not is_qpu_graph_planar:
            raise ValueError("Invalid architecture: the ingested QPU's graph is not planar.")

        # Every coupler joins a qubit to a central element, so no two qubits or two central elements couple directly
        central_elements = set(self.central_elements)
        for coupler in self.couplers:
            if sum(component in central_elements for component in coupler.components) != 1:
                raise ValueError(
                    f"Invalid architecture: coupler {coupler.name!r} does not join a qubit to a central element."
                )

        for component, degree in self.degrees.items():
            if component in central_elements and degree > _MAX_STAR_SIZE:
                raise ValueError(
                    f"Invalid architecture: central element {component.name!r} couples to {degree} qubits "
                    f"(more than {_MAX_STAR_SIZE})."
                )
            if component not in central_elements and degree > _MAX_CENTRAL_ELEMENTS_PER_QUBIT:
                raise ValueError(
                    f"Invalid architecture: qubit {component.name!r} couples to {degree} central elements "
                    f"(more than {_MAX_CENTRAL_ELEMENTS_PER_QUBIT})."
                )

        return self
