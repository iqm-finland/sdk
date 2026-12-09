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

"""The lattice QPU geometry, whose physical qubits sit on a square lattice."""

from typing import Self

import networkx as nx
from pydantic import model_validator

from iqm.qecs.qpu.base import QPU
from iqm.qecs.qpu.components import Coupler, Qubit, ResonatorCollection


class LatticeQPU(QPU):
    """A QPU whose physical qubits sit on a square lattice."""

    computational_resonators: ResonatorCollection = ()
    """Empty by default, because a lattice QPU carries no computational resonators."""

    @classmethod
    def from_grid(cls: type[Self], width: int, height: int) -> Self:
        """Build the lattice QPU whose qubits fill a *width* by *height* grid.

        The qubits are named column by column, ``QB1`` sitting at ``(0, 0)`` and
        ``QB{width * height}`` at ``(width - 1, height - 1)``, and a coupler joins every pair one
        step apart. A three-by-three grid is therefore::

            QB3 - QB6 - QB9
             |     |     |
            QB2 - QB5 - QB8
             |     |     |
            QB1 - QB4 - QB7

        Args:
            width: Number of qubits along the x axis.
            height: Number of qubits along the y axis.

        Returns:
            The lattice QPU of that shape, carrying ``width * height`` qubits and their grid positions.

        Raises:
            ValueError: *width* or *height* is not positive, which no grid realizes.

        """
        if width < 1 or height < 1:
            raise ValueError(f"A grid QPU is at least one qubit wide and one qubit high, not {width!r} by {height!r}.")

        qubit_by_position = {
            (x, y): Qubit.from_physical_index(x * height + y) for x in range(width) for y in range(height)
        }

        # Only the neighbors one step along +x and +y, so that each coupler is emitted exactly once
        return cls(
            qubits=tuple(qubit_by_position.values()),
            couplers=tuple(
                Coupler(components=(qubit, qubit_by_position[neighbor_position]))
                for (x, y), qubit in qubit_by_position.items()
                for neighbor_position in ((x + 1, y), (x, y + 1))
                if neighbor_position in qubit_by_position
            ),
            layout={qubit: position for position, qubit in qubit_by_position.items()},
        )

    @model_validator(mode="after")
    def validate_lattice_structure(self) -> Self:
        """Check in linear time, as far as possible, that the QPU has a lattice structure.

        The exact check is NP-hard, so this is a linear-time compromise.
        """
        qpu_graph = self.graph

        # Degree check: No node of degree >= 5 in the square lattice
        max_degree = 4
        if any(qubit_degree > max_degree for qubit_degree in self.degrees.values()):
            raise ValueError(
                f"Invalid architecture: one or more qubits is connected to more than {max_degree} other qubits."
            )

        # Bipartite check: A square-lattice QPU must have a bipartite connectivity graph (color (x,y) by x+y).
        if not nx.is_bipartite(qpu_graph):
            raise ValueError(
                "Invalid architecture: the ingested QPU's graph is not bipartite, thus does not fit on a lattice QPU."
            )

        # Planarity check: A square-lattice QPU must have a planar connectivity graph.
        is_qpu_graph_planar, _ = nx.check_planarity(qpu_graph)
        if not is_qpu_graph_planar:
            raise ValueError(
                "Invalid architecture: the ingested QPU's graph is not planar, thus does not fit on a lattice QPU."
            )

        return self
