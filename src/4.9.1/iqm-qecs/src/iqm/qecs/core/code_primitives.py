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

"""Code primitives: passes that build a :class:`Primitive` for a whole stabilizer code."""

from __future__ import annotations

import abc
from typing import Any

from iqm.qecs import core
from iqm.qecs.core.primitive import (
    FlowSpec,
    Layer,
    Primitive,
    boundary_flows,
    measure_stabilizer,
    reset_in_state_layers,
    zip_primitives,
)
from iqm.qecs.enums import LogicalProductBasis, LogicalProductState, LogicalState, PauliBasis


class CodePrimitive(abc.ABC):
    """Abstract base for primitives applied across all tiles."""

    @abc.abstractmethod
    def to_primitive(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        **kwargs: Any,
    ) -> Primitive:
        """Build the declarative tiles/layers/flows for this primitive."""

    def to_chunk(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        boundary_tag_suffix: str | None = None,
        **kwargs: Any,
    ) -> core.Chunk:
        """Build a chunk implementing the primitive, via :meth:`to_primitive`."""
        return self.to_primitive(code, basis, **kwargs).to_chunk(boundary_tag_suffix=boundary_tag_suffix)


class CyclePrimitive(CodePrimitive):
    """Code primitive representing a single QEC cycle, measuring all stabilizers of a code."""

    def to_primitives(
        self,
        code: core.StabilizerCode,
    ) -> list[Primitive]:
        """Return the primitives to zip together in parallel.

        Args:
            code: The stabilizer code whose tiles are iterated.

        Returns:
            A list of :class:`Primitive` instances to zip.

        """
        return [measure_stabilizer(tile) for tile in code.tiles]

    def to_primitive(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        **_kwargs: Any,
    ) -> Primitive:
        """Zip this cycle's per-tile primitives and attach the logical observable flows.

        Args:
            code: The stabilizer code whose tiles are iterated.
            basis: Pauli basis to track logical observables in, either a single letter shared
                by every logical qubit or one letter per logical qubit. Each logical qubit
                gets a flow through the chunk for its observable in its own basis.

        Returns:
            The merged primitive.

        Raises:
            ValueError: If no tile produced a primitive, or the primitives'
                tiles do not match the code's tiles.

        """
        primitives = self.to_primitives(code)
        if not primitives:
            raise ValueError("No tile produced a primitive.")
        merged = zip_primitives(primitives)

        if set(merged.tiles) != set(code.tiles):
            raise ValueError("Primitives' tiles do not match code tiles.")

        num_logicals = len(code.logicals)
        bases = LogicalProductBasis.parse(basis, num_logicals)
        observable_flows = [
            FlowSpec(start=obs, end=obs)
            for i in range(num_logicals)
            if (obs := code.get_observable_by_basis(i, bases[i], default=None)) is not None
        ]
        return Primitive(
            tiles=core.Patch(merged.tiles),
            layers=merged.layers,
            flows=[*merged.flows, *observable_flows],
        )


def _uniform_basis(pauli_map: core.PauliMap, basis: PauliBasis) -> bool:
    """Whether every qubit in *pauli_map* has Pauli type *basis*."""
    return all(p == basis for p in pauli_map.values())


class TransversalInitPrimitive(CodePrimitive):
    """Prepare a stabilizer code data qubits in the chosen state.

    All data qubits are reset in the chosen basis, then a bit-flip is applied
    for states "1" or "-".
    """

    def to_primitive(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        *,
        state: LogicalState | str | LogicalProductState = LogicalState.ZERO,
        **_kwargs: Any,
    ) -> Primitive:
        """Build the declarative primitive that prepares the logical state.

        An additional code cycle is required to project into a valid code state!

        Args:
            code: The stabilizer code to initialize.
            basis: Pauli basis to track logical observables in. Only a basis shared by every
                logical qubit is supported, and it must agree with *state*: ``"Z"`` for
                ``"0"``/``"1"``, ``"X"`` for ``"+"``/``"-"``.
            state: Logical state to prepare, either ``"0"``, ``"1"``, ``"+"`` or ``"-"``. A
                product state is accepted only if every logical qubit is in the same state.

        Returns:
            A primitive that resets every data qubit and optionally flips
            the logical observable.

        Raises:
            ValueError: If *state* is a Y-basis state, differs between logical qubits, or does not
                agree with *basis*, or if the code has no logical observable in the state's basis.

        """
        product_state = LogicalProductState.parse(state, len(code.logicals))
        state = product_state.as_single()
        init_basis = state.basis
        if init_basis == "Y":
            raise ValueError("Y-basis initialization is not supported.")
        product_state.resolve_basis(basis)
        if not any(code.get_observable_by_basis(i, init_basis, default=None) for i in range(len(code.logicals))):
            raise ValueError(f"Code has no logical observable in basis {init_basis!r}.")

        all_data = core.sorted_complex(code.data_set)
        layers = reset_in_state_layers(all_data, init_basis, state)

        flows = boundary_flows(code, at="end", basis=init_basis)

        return Primitive(tiles=core.Patch(code.tiles), layers=layers, flows=flows)


class TransversalMeasurePrimitive(CodePrimitive):
    """Default measure: transversal measurement of all data qubits in the given basis.

    Tiles and logical observables that don't commute with the measurement basis
    become discarded flows.
    """

    def to_primitive(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        **_kwargs: Any,
    ) -> Primitive:
        """Build the declarative primitive that measures every data qubit in *basis*.

        Args:
            code: The stabilizer code to measure.
            basis: Pauli basis to track logical observables in. Only a basis shared by every
                logical qubit is supported.

        Returns:
            A primitive with a single measurement layer and a boundary flow per
            tile and logical observable, discarded where they don't match *basis*.

        """
        tracked_basis = LogicalProductBasis.parse(basis, len(code.logicals)).as_single()
        tiles = [t for t in code.tiles if t.data_set]
        flows = [FlowSpec(start=t, discarded=not _uniform_basis(t.to_pauli_map(), tracked_basis)) for t in tiles]
        flows += [FlowSpec(start=obs, discarded=not _uniform_basis(obs, tracked_basis)) for obs in code.flat_logicals]
        return Primitive(
            tiles=core.Patch(code.tiles),
            layers=[Layer(ops={f"M{tracked_basis}": core.sorted_complex(code.data_set)})],
            flows=flows,
        )
