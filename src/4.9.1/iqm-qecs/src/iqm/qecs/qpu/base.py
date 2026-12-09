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

"""Connectivity of a QPU: the components it carries and the couplers joining them."""

from collections.abc import Iterable
from typing import Self, TypeAlias, cast

import networkx as nx
from pydantic import (
    BaseModel,
    ConfigDict,
    field_serializer,
    model_validator,
)

from exa.common.qcm_data import ChipTopology
from iqm.qecs.qpu.circuit_layout import CircuitLayout
from iqm.qecs.qpu.components import (
    Component,
    CouplerCollection,
    QubitCollection,
    ResonatorCollection,
)

QPUPosition: TypeAlias = tuple[float, float]
"""Geometric position of a component in the plane, as its ``(x, y)`` coordinates."""


class QPU(BaseModel):
    """Connectivity of a QPU: its qubits, resonators, and the couplers joining them."""

    model_config = ConfigDict(validate_default=True)

    qubits: QubitCollection
    """The physical qubits on the QPU, sorted by physical index."""
    computational_resonators: ResonatorCollection
    """The computational resonators on the QPU, sorted by physical index."""
    couplers: CouplerCollection
    """Tunable couplers joining the components, one per edge of :attr:`graph`, sorted by physical index."""
    layout: dict[Component, QPUPosition] | None = None
    """Geometric position of each component in the plane, or ``None`` when the QPU carries no layout."""

    @field_serializer("layout")
    def _dump_layout_keys(self, layout: dict[Component, QPUPosition] | None) -> dict[str, QPUPosition] | None:
        """Dump the layout keyed by component name, since a component itself cannot key a serialized mapping."""
        return {component.name: position for component, position in layout.items()} if layout is not None else None

    @model_validator(mode="after")
    def _validate_unique_physical_indices(self) -> Self:
        """Ensure all qubits and computational resonators have unique physical indices."""
        components: tuple[Component, ...] = (*self.qubits, *self.computational_resonators)
        physical_indices = [component.physical_index for component in components]
        if len(set(physical_indices)) != len(physical_indices):
            raise ValueError("All qubits and computational resonators must have distinct physical indices.")

        return self

    @model_validator(mode="after")
    def _validate_couplers_attach_to_known_components(self) -> Self:
        """Ensure each coupler only attaches to components present in this QPU."""
        components_set = set(self.components)
        problematic_couplers = {coupler for coupler in self.couplers if not set(coupler.components) <= components_set}
        if len(problematic_couplers) > 0:
            raise ValueError(
                f"Coupler{'s' if len(problematic_couplers) > 1 else ''} {problematic_couplers!r} "
                f"connect to components not defined on this QPU."
            )

        return self

    @model_validator(mode="after")
    def _validate_layout_positions_every_component(self) -> Self:
        """Ensure the layout positions exactly the components this QPU carries."""
        if self.layout is not None and set(self.layout) != set(self.components):
            raise ValueError("The layout must position all QPU components and nothing else.")

        return self

    @classmethod
    def from_chip_topology(cls: type[Self], chip_topology: ChipTopology) -> Self:
        """Build the QPU from the topology of the chip realizing it.

        Args:
            chip_topology: Topology of the chip.

        Returns:
            The QPU the chip realizes.

        Raises:
            ValueError: The chip does not realize this QPU geometry.

        """
        return cls(
            qubits=chip_topology.qubits_sorted,
            computational_resonators=chip_topology.computational_resonators_sorted,
            couplers=chip_topology.coupler_to_components.values(),
        )

    @classmethod
    def from_circuit_layout(cls: type[Self], layout: CircuitLayout, chip_topology: ChipTopology) -> Self:
        """Create a virtual QPU from the chip topology restricted to the support of the circuit layout.

        Args:
            layout: Circuit layout containing the components of the virtual QPU.
            chip_topology: Chip topology of the QPU on which the circuit runs.

        Returns:
            A QPU restricted to the support of the circuit described by the circuit layout.

        """
        full_qpu = cls.from_chip_topology(chip_topology)
        layout_qubits = (
            full_qpu.qubits
            if layout.is_empty()
            else tuple(qubit for qubit in full_qpu.qubits if qubit.physical_index in layout.qubit_map)
        )
        layout_resonators = (
            full_qpu.computational_resonators
            if layout.is_empty()
            else tuple(
                resonator
                for resonator in full_qpu.computational_resonators
                if resonator.physical_index in layout.qubit_map
            )
        )
        layout_components = {*layout_qubits, *layout_resonators}

        return cls(
            qubits=layout_qubits,
            computational_resonators=layout_resonators,
            couplers=tuple(coupler for coupler in full_qpu.couplers if set(coupler.components) <= layout_components),
        )

    @property
    def components(self) -> tuple[Component, ...]:
        """The tuple of qubits (first) and computational resonators (second) on the QPU."""
        return (*self.qubits, *self.computational_resonators)

    @property
    def coupler_to_components(self) -> dict[str, tuple[Component, Component]]:
        """The two components each coupler connects, keyed by coupler name in :attr:`couplers` order."""
        return {coupler.name: coupler.components for coupler in self.couplers}

    @property
    def graph(self) -> nx.Graph:
        """Connectivity graph of the QPU, carrying the components themselves as its nodes.
        Also includes qubit positions if the `layout` attribute is provided.

        Returns:
            The connectivity graph of this QPU.

        """
        graph: nx.Graph = nx.Graph()
        graph.add_nodes_from(self.computational_resonators)
        graph.add_nodes_from(self.qubits)
        graph.add_edges_from(coupler.components for coupler in self.couplers)
        if self.layout is not None:
            nx.set_node_attributes(graph, self.layout, name="pos")

        return graph

    @property
    def degrees(self) -> dict[Component, int]:
        """Number of couplers on each component, keyed by the component itself."""
        # Cast because networkx types .degree() as either one degree or a view over all of them
        return dict(cast(Iterable[tuple[Component, int]], self.graph.degree()))
