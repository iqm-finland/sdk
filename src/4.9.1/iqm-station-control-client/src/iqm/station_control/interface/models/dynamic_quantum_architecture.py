# Copyright 2025 IQM Quantum Computers Oyj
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

"""Dynamic quantum architecture (DQA) related interface models."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from functools import cached_property
import re
from typing import Any, TypeAlias
from uuid import UUID

from pydantic import Field, field_validator

from exa.common.errors.iqm_error import ValidationError
from iqm.station_control.interface.pydantic_base import PydanticBase

Locus: TypeAlias = tuple[str, ...]
"""Names of the QPU components (typically qubits) a quantum operation instance is acting on, e.g. `("QB1", "QB2")`."""


class GateImplementationInfo(PydanticBase):
    """Information about an implementation of a quantum gate/operation."""

    loci: tuple[Locus, ...] = Field(
        examples=[(("COMP_R", "QB1"), ("COMP_R", "QB2"))],
    )
    """Loci for which this gate implementation has been calibrated."""


class GateInfo(PydanticBase):
    """Information about a quantum gate/operation."""

    implementations: dict[str, GateImplementationInfo] = Field(
        examples=[
            {
                "tgss": GateImplementationInfo(loci=(("COMP_R", "QB1"), ("COMP_R", "QB2"))),
                "crf": GateImplementationInfo(loci=(("COMP_R", "QB1"), ("COMP_R", "QB2"))),
            }
        ],
    )
    """Mapping of available implementation names to information about the implementations."""

    default_implementation: str = Field(
        examples=["tgss"],
    )
    """Default implementation for the gate.

    Used unless overridden by :attr:`override_default_implementation`,
    or unless the user requests a specific implementation for a particular gate in the circuit using
    :attr:`iqm.cocos.app.api.request_models.Instruction.implementation`."""

    override_default_implementation: dict[Locus, str] = Field(
        examples=[{("COMP_R", "QB2"): "crf"}],
    )
    """Mapping of loci to implementation names that override ``default_implementation`` for those loci."""

    @field_validator("override_default_implementation", mode="before")
    @classmethod
    def override_default_implementation_validator(cls, value: Any) -> dict[Locus, str]:
        """Converts locus keys to tuples if they are encoded as strings."""
        new_value = {}
        if isinstance(value, dict):
            for k, v in value.items():
                if isinstance(k, tuple):
                    new_value[k] = v
                # When Pydantic serializes a dict with tuple keys into JSON, the keys are turned into
                # comma-separated strings (because JSON only supports string keys). Here we convert
                # them back into tuples.
                elif isinstance(k, str):
                    new_k = tuple(k.split(","))
                    new_value[new_k] = v
                else:
                    raise ValidationError("'override_default_implementation' keys must be strings or tuples.")
            return new_value
        raise ValidationError("'override_default_implementation' must be a dict.")

    @cached_property
    def loci(self) -> tuple[Locus, ...]:
        """Returns all loci which are available for at least one of the implementations.

        The loci are sorted first based on the first locus component, then the second, etc.
        The sorting of individual locus components is first done alphabetically based on their
        non-numeric part, and then components with the same non-numeric part are sorted numerically.
        An example of loci sorted this way would be:

            ('QB1', 'QB2'),
            ('QB2', 'COMPR1'),
            ('QB2', 'QB3'),
            ('QB3', 'COMPR1'),
            ('QB3', 'COMPR2'),
            ('QB3', 'QB1'),
            ('QB10', 'QB2'),

        """
        loci_set = {locus for impl in self.implementations.values() for locus in impl.loci}
        loci_sorted = sorted(loci_set, key=lambda locus: tuple(map(_component_sort_key, locus)))
        return tuple(loci_sorted)

    def get_default_implementation(self, locus: Locus) -> str:
        """Default implementation of this gate for the given locus.

        Args:
            locus: gate locus

        Returns:
            Name of the default implementation of this gate for ``locus``.

        """
        if (impl := self.override_default_implementation.get(locus)) is not None:
            return impl
        return self.default_implementation


class DynamicQuantumArchitecture(PydanticBase):
    """The dynamic quantum architecture (DQA).

    Describes gates/operations for which calibration data exists in the calibration set.
    """

    calibration_set_id: UUID = Field(
        examples=["cd4dd889-b88b-4370-ba01-eb8262ad9c53"],
    )
    """ID of the calibration set from which this DQA was generated."""

    qubits: list[str] = Field(
        examples=[["QB1", "QB2"]],
    )
    """Qubits that appear in at least one gate locus in the calibration set."""

    computational_resonators: list[str] = Field(
        examples=[["COMP_R"]],
    )
    """Computational resonators that appear in at least one gate locus in the calibration set."""

    gates: dict[str, GateInfo] = Field(
        examples=[
            {
                "cz": GateInfo(
                    implementations={
                        "tgss": GateImplementationInfo(loci=(("COMP_R", "QB1"), ("COMP_R", "QB2"))),
                        "crf": GateImplementationInfo(loci=(("COMP_R", "QB1"), ("COMP_R", "QB2"))),
                    },
                    default_implementation="tgss",
                    override_default_implementation={("COMP_R", "QB2"): "crf"},
                )
            }
        ],
    )
    """Mapping of gate names to information about the gates."""

    @cached_property
    def components(self) -> tuple[str, ...]:
        """All locus components (qubits and computational resonators) sorted.

        The components are first sorted alphabetically based on their non-numeric part, and then
        components with the same non-numeric part are sorted numerically. An example of components
        sorted this way would be: ('COMPR1', 'COMPR2', 'QB1', 'QB2', 'QB3', 'QB10', 'QB11', 'QB20').
        """
        return tuple(sorted(self.qubits + self.computational_resonators, key=_component_sort_key))

    def _restrict_to_components(
        self,
        components: Sequence[str],
    ) -> DynamicQuantumArchitecture:
        """Build a restricted version of the DQA that only contains the given QPU components.

        Drops loci that involve components other than ``components``, and implementations and gates
        that as a result have no loci left.

        Args:
            components: QPU components to restrict the DQA to.
                This sequence will also determine the order of the QPU components in the returned DQA.

        Returns:
            Restricted DQA.

        """
        new_gates: dict[str, GateInfo] = {}
        components_set = frozenset(components)
        for gate_name, gate_info in self.gates.items():
            implementations = {}
            for impl_name, impl_info in gate_info.implementations.items():
                loci = tuple(locus for locus in impl_info.loci if components_set.issuperset(locus))
                if loci:
                    # TODO: Consider assigning a new default implementation if the current one has no valid loci.
                    implementations[impl_name] = GateImplementationInfo(loci=loci)
            if implementations:
                new_gates[gate_name] = GateInfo(
                    implementations=implementations,
                    default_implementation=gate_info.default_implementation,
                    override_default_implementation={
                        locus: impl_name
                        for locus, impl_name in gate_info.override_default_implementation.items()
                        if components_set.issuperset(locus) and impl_name in implementations
                    },
                )
        # sets for faster membership check
        q_set = frozenset(self.qubits)
        r_set = frozenset(self.computational_resonators)
        return DynamicQuantumArchitecture(
            calibration_set_id=self.calibration_set_id,
            qubits=[c for c in components if c in q_set],
            computational_resonators=[c for c in components if c in r_set],
            gates=new_gates,
        )

    def get_implementations(self, gate_name: str) -> dict[str, GateImplementationInfo]:
        """Return all implementations of the given gate in the DQA.

        Args:
            gate_name: Name of the gate to query.

        Returns:
            Mapping from implementation names to their details. May be empty.

        """
        if (gate_info := self.gates.get(gate_name)) is not None:
            return gate_info.implementations
        return {}

    def sanitize(
        self,
        *,
        required_1q_gates_on_qubits: Iterable[str] = (),
        connectivity_gates: Collection[str] = (),
    ) -> list[DynamicQuantumArchitecture]:
        """Restrict the DQA to a subset that fills the given requirements.

        For connectivity purposes, the DQA can be understood as an undirected (hyper)graph with QPU
        components as the edges, and the loci of the multicomponent gates in ``connectivity_gates``
        as the (hyper)edges.

        A QPU component is considered to have a gate if the component appears in at least one locus
        of that gate, regardless of which other QPU components that locus involves.

        Args:
            required_1q_gates_on_qubits: The names of single qubit gates that every qubit in the returned DQA
                must have.
            connectivity_gates: Iff not empty, split the DQA to connected graph components.
                The loci of the multiqubit gates whose names are listed here determine the graph edges.

        Returns:
            Sanitized DQA(s), will always return at least one DQA. The DQA may not contain any QPU components.
            If ``connectivity_gates`` is not empty and the resulting sanitized DQA is disconnected, returns one DQA
            per connected graph component, sorted by the number of QPU components, largest to smallest.

        """
        # Determine which QPU components have the required gates
        qubits = set(self.qubits)
        for gate_name in required_1q_gates_on_qubits:
            qubits &= {
                qpu_component
                for impl in self.get_implementations(gate_name).values()
                for locus in impl.loci
                for qpu_component in locus
            }

        def build_dqa(qpu_components: set[str]) -> DynamicQuantumArchitecture:
            """Build the new DQA restricted to a set of QPU components, preserving the relative order."""
            return self._restrict_to_components(
                [c for c in self.qubits + self.computational_resonators if c in qpu_components]
            )

        # Return simple cases
        qpu_components = qubits.union(self.computational_resonators)
        if not qpu_components:
            return [build_dqa(set())]
        if not connectivity_gates:
            return [build_dqa(qpu_components)]

        # Split the graph into connected components
        connected_components = self._connected_components(qpu_components, set(connectivity_gates))
        # Build and return the restricted DQAs for each connected component
        dqas = [build_dqa(connected_component) for connected_component in connected_components]
        dqas.sort(key=lambda dqa: len(dqa.components), reverse=True)
        return dqas

    def _connected_components(
        self,
        qpu_components: set[str],
        connectivity_gates: set[str],
    ) -> list[set[str]]:
        """Partition ``qpu_components`` based on the multi-component loci of ``connectivity_gates``."""
        # build adjacency information based on connectivity_gates
        neighbours: dict[str, set[str]] = {}
        for gate_name in connectivity_gates:
            for impl in self.get_implementations(gate_name).values():
                for locus in impl.loci:
                    if len(locus) < 2 or not qpu_components.issuperset(locus):
                        continue
                    for component in locus:
                        neighbours.setdefault(component, set()).update(set(locus) - {component})

        # build connected components using a depth-first search
        connected_components: list[set[str]] = []
        remaining = set(qpu_components)
        while remaining:
            connected_component: set[str] = set()
            to_visit = [remaining.pop()]
            while to_visit:
                current = to_visit.pop()
                if current in connected_component:
                    continue
                connected_component.add(current)
                to_visit.extend(neighbours.get(current, set()) - connected_component)
            connected_components.append(connected_component)
            remaining -= connected_component
        return connected_components

    def simplify_star(self, *, remove_resonators: bool = True) -> DynamicQuantumArchitecture:
        """Convert this IQM Star architecture into the equivalent simplified quantum architecture.

        Computational resonators are abstracted away: for each pair of supported native qubit-resonator
        gates ``(G(q1, r), MOVE(q2, r))`` the *fictional* gate ``G(q1, q2)`` is added, since it can be
        implemented as ``[MOVE(q2, r), G(q1, r), MOVE(q2, r)]``. Gate implementation information is lost
        for the fictional gates.

        Returns ``self`` if the architecture has no computational resonators.

        Args:
            remove_resonators: iff False, return the union of the simplified and real architectures

        Returns:
            Equivalent quantum architecture with fictional gates.

        Raises:
            ValueError: a MOVE or two-component gate locus is not of the form ``(qubit, *)``

        """
        # NOTE: assumes all qubit-resonator gates have the locus order (q, r)
        if not self.computational_resonators:
            return self

        r_set = frozenset(self.computational_resonators)
        q_set = frozenset(self.qubits)

        moves: dict[str, set[str]] = {}  # maps resonator r to qubits q for which we have MOVE(q, r) available
        for q, r in self.gates["move"].loci if "move" in self.gates else []:
            if q not in q_set or r not in r_set:
                raise ValueError(f"MOVE locus {q, r} is not of the form (qubit, resonator)")
            moves.setdefault(r, set()).add(q)

        def simplify_gate(gate_name: str, gate_info: GateInfo) -> GateInfo:
            """Convert the loci of the given gate."""
            new_loci: dict[str, tuple[Locus, ...]] = {}  # mapping from implementation to its new loci
            # loci for fictional gates, a set because multiple resonators can produce the same fictional locus
            fictional_loci: set[Locus] = set()

            for impl_name, impl_info in gate_info.implementations.items():
                kept_impl_loci: list[Locus] = []  # these real loci we keep for this implementation
                for locus in impl_info.loci:
                    if len(locus) == 2:  # noqa: PLR2004
                        # two-component op
                        q1, r = locus
                        if q1 not in q_set:
                            raise ValueError(f"Unexpected '{gate_name}' locus: {locus}")

                        if r in r_set:
                            if not remove_resonators:
                                kept_impl_loci.append(locus)
                            # for each G(q1, r), MOVE(q2, r) pair add the fictional gate G(q1, q2)
                            for q2 in moves.get(r, []):
                                if q1 != q2:
                                    fictional_loci.add((q1, q2))
                        else:
                            # does not involve a resonator, keep
                            kept_impl_loci.append(locus)
                    # other arities: keep as long as it does not involve a resonator
                    elif not set(locus) & r_set:
                        kept_impl_loci.append(locus)
                new_loci[impl_name] = tuple(kept_impl_loci)

            # implementation info is lost in the simplification
            if fictional_loci:
                new_loci["__fictional"] = tuple(fictional_loci)

            return GateInfo(
                implementations={impl_name: GateImplementationInfo(loci=loci) for impl_name, loci in new_loci.items()},
                default_implementation=gate_info.default_implementation,
                override_default_implementation={
                    locus: impl_name
                    for locus, impl_name in gate_info.override_default_implementation.items()
                    if all(c not in r_set for c in locus)
                },
            )

        # create fictional gates, remove real gate loci that involve a resonator
        new_gates: dict[str, GateInfo] = {}
        for gate_name, gate_info in self.gates.items():
            if gate_name == "move":
                # MOVE gates do not have fictional versions
                if not remove_resonators:
                    # keep the gate_info as is
                    new_gates[gate_name] = gate_info
                continue
            new_gates[gate_name] = simplify_gate(gate_name, gate_info)

        return DynamicQuantumArchitecture(
            calibration_set_id=self.calibration_set_id,
            qubits=self.qubits,
            computational_resonators=[] if remove_resonators else self.computational_resonators,
            gates=new_gates,
        )


def _component_sort_key(component_name: str) -> tuple[str, int, str]:
    """Sorting key for QPU component names."""

    def get_numeric_id(name: str) -> int:
        match = re.search(r"(\d+)", name)
        return int(match.group(1)) if match else 0

    return re.sub(r"[^a-zA-Z]", "", component_name), get_numeric_id(component_name), component_name
