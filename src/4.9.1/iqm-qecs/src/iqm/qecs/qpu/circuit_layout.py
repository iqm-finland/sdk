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

"""Mapping from Stim circuit qubit indices to the physical components running them."""

from collections.abc import Iterable
import re
from typing import Literal, Self, TypeAlias, cast

from pydantic import BaseModel, field_validator

_COMPONENT_NAME_PATTERN = re.compile("(?P<prefix>QB|COMPR|)(?P<component_index>[0-9]+)")
"""Splits a recognized component name into its prefix and its one-based component index."""

AllowedComponentNamePrefixes: TypeAlias = Literal["QB", "COMPR"]
"""Component name prefixes that :meth:`CircuitLayout.from_component_names` recognizes.

A name carrying no prefix, ``{n}``, is read as ``QB{n}``.
"""


class CircuitLayout(BaseModel):
    """A map of Stim circuit qubit indices to the position of the corresponding physical qubit in the layout.

    Three numbers identify the same component, and this class keeps them distinct:

    - its **Stim index**, the position in *qubit_map*, which is the qubit index the Stim
      circuit refers to it by;
    - its **physical index**, the value held at that position. Those are 0-indexed.
    - its **component index**, the one-based number its name carries. Those (QB{x}) are 1-indexed.

    A non-negative physical index ``n`` stands for the component name ``QB{n+1}`` of a physical qubit.
    A negative physical index ``-k`` denotes the computational resonator ``COMPR{k}``.
    The sole component of ``CircuitLayout.from_component_names(["QB9"])`` therefore has Stim
    index 0, physical index 8 and component index 9.
    """

    qubit_map: list[int]
    """Physical indices of each physical qubit, ordered by the Stim index each one runs as."""

    @field_validator("qubit_map")
    @classmethod
    def _reject_repeated_components(cls, qubit_map: list[int]) -> list[int]:
        """Reject a layout that runs the same component as more than one Stim qubit."""
        if len(set(qubit_map)) != len(qubit_map):
            raise ValueError(
                f"The suggested qubit_map does not uniquely identify qubits, please remove duplicates: {qubit_map}."
            )
        return qubit_map

    @classmethod
    def from_qubit_count(cls: type[Self], num_qubits: int) -> Self:
        """Build a default layout over a circuit's qubits, running Stim qubit ``i`` as the ith qubit.

        Args:
            num_qubits: Number of qubits the circuit uses.

        Returns:
            The layout mapping every Stim index to the physical index of the same value.

        """
        return cls(qubit_map=list(range(num_qubits)))

    @classmethod
    def from_component_names(cls: type[Self], component_names: Iterable[str]) -> Self:
        """Build a layout from the names of the components running the Stim circuit.

        Names other than ``QB<n>``, ``COMPR<n>`` or a bare ``<n>`` are silently dropped, so every later name moves down
        one Stim index.

        Args:
            component_names: Component names, ordered by Stim index.

        Returns:
            The layout the recognized names describe.

        """
        return cls(
            qubit_map=[
                cls._map_component_index_to_physical_index(
                    prefix=cast(AllowedComponentNamePrefixes, match["prefix"] or "QB"),
                    component_index=int(match["component_index"]),
                )
                for component_name in component_names
                if (match := _COMPONENT_NAME_PATTERN.fullmatch(component_name)) is not None
            ]
        )

    @classmethod
    def component_name(cls, physical_index: int) -> str:
        """Produce the component name corresponding to a physical index.

        Args:
            physical_index: The physical index of the component.

        Returns:
            ``QB{n+1}`` for a non-negative physical index ``n``, ``COMPR{-n}`` for a negative value of ``n``.

        """
        prefix: AllowedComponentNamePrefixes = "QB" if physical_index >= 0 else "COMPR"
        component_index = cls._map_physical_index_to_component_index(physical_index=physical_index)
        return f"{prefix}{component_index}"

    @staticmethod
    def _map_component_index_to_physical_index(prefix: AllowedComponentNamePrefixes, component_index: int) -> int:
        """Produce the physical index that a component index corresponds to based on their prefix."""
        return {
            "QB": component_index - 1,
            "COMPR": -component_index,
        }[prefix]

    @staticmethod
    def _map_physical_index_to_component_index(physical_index: int) -> int:
        """Produce the component index that a physical index corresponds to."""
        return physical_index + 1 if physical_index >= 0 else -physical_index

    def is_empty(self) -> bool:
        """Tell whether the layout runs no components at all."""
        return len(self.qubit_map) == 0

    def contains(self, physical_indices: Iterable[int]) -> bool:
        """Tell whether the layout runs every one of the given components.

        Args:
            physical_indices: Physical indices of the components to look for.

        Returns:
            Whether the layout runs all of them. An empty layout runs none of them, so this
            is ``False`` for it unless *physical_indices* is empty too.

        """
        return set(physical_indices).issubset(self.qubit_map)

    def locus(self, *stim_indices: int) -> tuple[int, ...]:
        """Produce the component key identifying the components that run the given Stim qubits.

        Args:
            *stim_indices: Stim qubit indices of the components the key identifies.

        Returns:
            Their physical indices, sorted ascending, which is the form the noise and
            calibration tables are keyed by.

        """
        return tuple(sorted(self.qubit_map[stim_index] for stim_index in stim_indices))

    def stim_index_of(self, physical_index: int) -> int | None:
        """Produce the Stim qubit index that the component with the given physical index runs as.

        Args:
            physical_index: Physical index of the component to locate.

        Returns:
            The Stim qubit index holding that component, or ``None`` if the layout does not run that component at all.

        """
        return self.qubit_map.index(physical_index) if physical_index in self.qubit_map else None

    @property
    def stim_indices(self) -> list[int]:
        """Stim qubit indices the layout runs, one per component, in circuit order."""
        return list(range(len(self.qubit_map)))

    @property
    def component_names(self) -> list[str]:
        """Names of the physical components, ordered by the Stim index each one runs as."""
        return [self.component_name(physical_index) for physical_index in self.qubit_map]

    @property
    def qubit_names(self) -> list[str]:
        """Names of the physical qubits, ordered by the Stim index each one runs as."""
        return [self.component_name(physical_index) for physical_index in self.qubit_map if physical_index >= 0]

    @property
    def resonator_names(self) -> list[str]:
        """Names of the computational resonators, ordered by the Stim index each one runs as."""
        return [self.component_name(physical_index) for physical_index in self.qubit_map if physical_index < 0]
