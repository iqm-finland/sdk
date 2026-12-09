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

"""The primitive objects: layers, flow specs, and utils that build them."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import dataclasses
from typing import Any, Literal

from iqm.qecs import core
from iqm.qecs.core import emit_chunk
from iqm.qecs.enums import LogicalState


@dataclasses.dataclass(frozen=True)
class Layer:
    """A single time-step in a syndrome-extraction primitive."""

    ops: dict[str, list[complex]] = dataclasses.field(default_factory=dict)
    """Gate names mapped to the qubits they act on. For single-target operations (``RX``, ``MZ``, ...)
    the list contains one entry per target, for multi-target operations it contains flattened tuples."""

    measure_key_map: dict[complex, Any] = dataclasses.field(default_factory=dict)
    """Optional remapping of physical measurement qubits to tracker keys. When a single physical measure qubit
    is measured multiple times (e.g. ``MX`` then ``MZ`` in the same extraction cycle), each measurement
    layer can provide its own mapping so that the tracker records each result under a distinct key."""

    @property
    def is_empty(self) -> bool:
        """Whether this layer has no operations."""
        return not self.ops

    @property
    def support(self) -> set[complex]:
        """All qubits involved in any op in this layer."""
        return {q for qs in self.ops.values() for q in qs}


@dataclasses.dataclass(frozen=True)
class FlowSpec:
    """Stabilizer flow declaration which can be consumed by a :meth:`core.ChunkBuilder.add_flow`."""

    start: core.Tile | core.PauliMap | None = None
    """The stabilizer the flow starts as, at the beginning of the circuit."""

    end: core.Tile | core.PauliMap | None = None
    """The stabilizer the flow ends as, at the end of the circuit."""

    measurements: tuple[Any, ...] = ()
    """Keys identifying the measurements that mediate the flow. Empty means "auto" which resolves measurements
    automatically when the circuit is constructed with a ChunkBuilder.."""

    flags: frozenset[str] = frozenset()
    """Custom flags associated with the flow (e.g. tile color)."""

    discarded: bool = False
    """Whether this flow is explicitly discarded rather than attached normally.

    Set alongside ``start`` to discard an incoming flow (see
    :meth:`core.ChunkBuilder.add_discarded_flow_input`), or alongside ``end`` to
    discard an outgoing flow (see :meth:`core.ChunkBuilder.add_discarded_flow_output`).
    ``measurements`` and ``flags`` are unused when discarded.
    """

    @classmethod
    def at_boundary(
        cls, at: Literal["start", "end"], stabilizer: core.Tile | core.PauliMap, *, discarded: bool
    ) -> FlowSpec:
        """Build a flow anchored on one side of a data-qubit preparation or readout.

        Args:
            at: Which end of the flow *stabilizer* sits on: "start" for a measurement
                boundary, "end" for a preparation boundary.
            stabilizer: The stabilizer or observable the flow carries.
            discarded: Whether the flow is discarded rather than attached.

        Returns:
            A :class:`FlowSpec` with *stabilizer* set as its ``start`` or ``end``.

        """
        if at == "start":
            return cls(start=stabilizer, discarded=discarded)
        return cls(end=stabilizer, discarded=discarded)


class Primitive:
    r"""A primitive is a noiseless quantum circuit where all measurements (if any)
    are mutually independent.

    Primitives are the atomic building blocks from which QEC protocols are
    constructed. They can represent stabilizer measurement circuits, logical
    operations, or more complex procedures such as magic-state preparation.

    A primitive consists of three components:

    - A list of **layers** representing the quantum circuit acting on data and
      measurement qubits.
    - A set of **tiles** describing the data qubits and optional measurement qubits
      (used for measuring stabilizers).
    - An optional set of **stabilizer flows** describing how stabilizers propagate
      through the circuit. These are used for detector generation and verification.
      See :cite:`McEwen2023`, pp. 41–44, for a formal definition.

    Examples:
        (1) The circuit::

                R 0

            consists of a single qubit which is being reset in the Z-basis, a single
            layer and the flow :math:`[1 \to Z]` and forms a valid Primitive.

        (2) The circuit::

                R 2
                CX 0 2
                CX 1 2
                M 2

            measures the Z-stabilizer :math:`Z_0 Z_1` using measure qubit 2: one tile
            (data={0,1}, measure=2), four layers, and the pair of flows
            :math:`[Z_0 Z_1 \to 1]` and :math:`[1 \to Z_0 Z_1]`, both mediated by the
            measurement of qubit 2, forming a valid Primitive.

        (3) The measurement of an X-stabilizer :math:`X_3 X_4` on measure qubit 5 can be
            folded into the same primitive as (2), regardless of basis::

                R 2
                CX 0 2
                CX 1 2
                M 2
                RX 5
                CX 5 3
                CX 5 4
                MX 5

            The two measurement outcomes are independent of one another absent noise,
            so concatenating the primitives is valid.

        (4) The Primitive with circuit::

                M 0
                M 0

            is invalid: under the absence of noise the second outcome is guaranteed to
            equal the first, so the two measurements are not independent. The same
            holds for running (2)'s circuit twice: the second measurement of
            :math:`Z_0 Z_1` is fully determined by the first.

    """

    def __init__(
        self,
        tiles: core.Patch | core.Tile,
        layers: Iterable[Layer] = (),
        flows: Iterable[FlowSpec] | None = None,
    ) -> None:
        """Initializes a Primitive from its tiles, layers, and flows.

        Args:
            tiles: The tile(s) this primitive extracts syndromes for, either
                a single tile or a patch of tiles.
            layers: The extraction layers, in temporal order.
            flows: Flow specs to attach when building a chunk. Defaults to a
                start/end flow per tile, keyed by its measure qubit.

        """
        self._tiles: tuple[core.Tile, ...] = (tiles,) if isinstance(tiles, core.Tile) else tuple(tiles)
        self._layers: tuple[Layer, ...] = tuple(layers)
        self._flows: tuple[FlowSpec, ...] = tuple(flows) if flows is not None else self._default_flows()

    @property
    def tiles(self) -> tuple[core.Tile, ...]:
        """The tiles this primitive extracts syndromes for."""
        return self._tiles

    @property
    def layers(self) -> tuple[Layer, ...]:
        """Flat sequence of extraction layers."""
        return self._layers

    @property
    def flows(self) -> tuple[FlowSpec, ...]:
        """Flow specs for all tiles, to be attached to a builder later."""
        return self._flows

    @property
    def arity(self) -> int:
        """Number of tiles this primitive operates on."""
        return len(self.tiles)

    def _default_flows(self) -> tuple[FlowSpec, ...]:
        """Build the default start/end flow specs, keyed by each tile's measure qubit."""
        flows: list[FlowSpec] = []
        for tile in self.tiles:
            flows.append(FlowSpec(start=tile, measurements=(tile.measure_qubit,)))
            flows.append(FlowSpec(end=tile, measurements=(tile.measure_qubit,)))
        return tuple(flows)

    def to_chunk(self, boundary_tag_suffix: str | None = None) -> core.Chunk:
        """Build a chunk implementing this primitive's tiles, layers, and flows.

        Args:
            boundary_tag_suffix: Optional tag text shared by both boundary ticks, forwarded to
                :func:`.emit_chunk.to_chunk`. If this argument is set then extra tick instructions
                are added to the circuit at the start and end of each primitive, see
                :func:`.emit_chunk.to_chunk` for details.

        Returns:
            A finished chunk.

        """
        return emit_chunk.to_chunk(self, boundary_tag_suffix=boundary_tag_suffix)

    def __add__(self, other: Primitive) -> Primitive:
        """Concatenates two primitives sequentially.

        Tiles, layers, and flows are concatenated in order.

        Args:
            other: The primitive to run after this one.

        Returns:
            A single :class:`Primitive` covering both.

        Raises:
            ValueError: If the same tile appears in both primitives.

        """
        if not isinstance(other, Primitive):
            return NotImplemented
        combined_tiles = (*self.tiles, *other.tiles)
        if len(combined_tiles) != len(set(combined_tiles)):
            raise ValueError("Duplicate tiles across primitives.")
        return Primitive(
            tiles=core.Patch(combined_tiles),
            layers=(*self.layers, *other.layers),
            flows=(*self.flows, *other.flows),
        )


def merge_primitive_layers(
    primitives: list[Primitive],
) -> list[Layer]:
    """Merge layers from multiple primitives, aligned by index.

    For each layer index the ops from all primitives are combined into a
    single :class:`Layer` and we check for collisions (i.e. two primitives
    apply operations in the same layer that have overlapping qubit support).

    Args:
        primitives: The tile primitives whose layers are merged.

    Returns:
        A list of merged :class:`Layer` instances, one per time-step.

    Raises:
        ValueError: If two primitives use the same qubit in any operation
            within the same layer index.

    """
    num_layers = max((len(prim.layers) for prim in primitives), default=0)
    merged: list[Layer] = []

    for layer_idx in range(num_layers):
        merged_ops: dict[str, list[complex]] = {}
        merged_key_map: dict[complex, complex] = {}
        qubits_seen: set[complex] = set()

        for prim in primitives:
            if layer_idx >= len(prim.layers):
                continue
            layer = prim.layers[layer_idx]
            merged_key_map.update(layer.measure_key_map)
            prim_qubits = layer.support
            overlap = prim_qubits & qubits_seen
            if overlap:
                raise ValueError(f"Layer {layer_idx}: qubit collision on {overlap}")
            qubits_seen |= prim_qubits
            for gate, qubits in layer.ops.items():
                merged_ops.setdefault(gate, []).extend(qubits)

        merged.append(Layer(ops=merged_ops, measure_key_map=merged_key_map))

    return merged


def reset_in_state_layers(
    qubits: Iterable[complex],
    basis: Literal["X", "Z"],
    state: LogicalState,
) -> tuple[Layer, ...]:
    """Build the layers that reset qubits into a Pauli-basis eigenstate.

    Args:
        qubits: The qubits to reset.
        basis: The reset basis, "X" or "Z".
        state: The logical state being prepared. States "1"/"-" get an extra
            bit-flip after the reset; "0"/"+" don't.

    Returns:
        A reset layer, followed by a flip layer for states "1" or "-".

    """
    qubits = list(qubits)
    layers = [Layer(ops={f"R{basis}": qubits})]
    if state in (LogicalState.ONE, LogicalState.MINUS):
        flip_gate = "Z" if basis == "X" else "X"
        layers.append(Layer(ops={flip_gate: qubits}))
    return tuple(layers)


def measure_stabilizer(
    tile: core.Tile,
    schedule: Iterable[complex] | None = None,
    *,
    measure_key: Any = None,
) -> Primitive:
    """Single-measure-qubit syndrome extraction for one stabilizer tile.

    The layer sequence is: reset the measure qubit in the stabilizer basis, one
    interaction layer per candidate neighbor (idle if no data qubit sits
    there), then measure the measure qubit. For each data qubit the gate direction
    is determined by that qubit's own basis: X-type interactions have the
    measure qubit as control, Z-type have the measure qubit as target.

    Mixed-basis tiles (``tile.basis`` is None) reset and measure the measure
    qubit in the X basis, and interact with Z-type data qubits through a CZ
    instead of a CX.

    Args:
        tile: The stabilizer tile to extract.
        schedule: Offsets from the measure qubit to each candidate
            neighboring data qubit, in interaction order. If omitted,
            the tile's data qubits are iterated without order guarantees.
        measure_key: Key for the measure qubit's measurement. Defaults to
            the measure qubit itself. Used to differentiate measurement result
            where the same physical measure qubit is measured more than once within a Primitive.

    Returns:
        A primitive that contains a quantum circuit measuring the stabilizer and
        associated flows.

    Raises:
        ValueError: If the tile has no measure qubit, or the schedule misses a data qubit of the tile.

    """
    m = tile.measure_qubit
    if m is None:
        raise ValueError("Tile must define a measure qubit.")

    basis = tile.basis if tile.basis is not None else "X"
    is_mixed_basis = tile.basis is None
    qubit_basis = {q: b for q, b in zip(tile.data_qubits, tile.bases) if q is not None}
    data_set = tile.data_set

    reset_layer = Layer(ops={f"R{basis}": [m]})

    candidates = list(tile.data_qubits) if schedule is None else [m + offset for offset in schedule]
    if not tile.data_set <= set(candidates):
        raise ValueError("Schedule must target all data qubits of stabilizer.")

    interaction_layers: list[Layer] = []
    for d in candidates:
        if d in data_set:
            qb = qubit_basis[d]
            pair: tuple[complex, complex] = (m, d) if qb == "X" else (d, m)
            gate = "CZ" if is_mixed_basis and qb == "Z" else "CX"
            interaction_layers.append(Layer(ops={gate: list(pair)}))
        else:
            interaction_layers.append(Layer())

    measure_layer = Layer(ops={f"M{basis}": [m]}, measure_key_map={} if measure_key is None else {m: measure_key})
    # None here defers to Primitive._default_flows(), keyed by the plain measure qubit.
    flows = (
        None
        if measure_key is None
        else (
            FlowSpec(start=tile, measurements=(measure_key,), flags=tile.flags),
            FlowSpec(end=tile, measurements=(measure_key,), flags=tile.flags),
        )
    )

    return Primitive(tiles=tile, layers=(reset_layer, *interaction_layers, measure_layer), flows=flows)


def cx_layer(pairs: list[tuple[complex, complex]]) -> Layer:
    """Return a CX :class:`Layer` for the given control-target pairs, or an idle layer if empty."""
    if not pairs:
        return Layer()
    return Layer(ops={"CX": [q for pair in pairs for q in pair]})


class SuperdensePrimitive(Primitive):
    """Bell-pair (superdense) extraction of an X/Z stabilizer tile pair sharing their measure qubits.

    The layer sequence is: reset both measure qubits (RX on mx, RZ on mz), a CX bell-pair
    prep, the caller-supplied X-basis interaction layers, the caller-supplied Z-basis
    interaction layers, a CX bell-pair unprep, then measure both measure qubits (MX on mx,
    MZ on mz). Callers only need to compute the geometry-specific interaction layers.
    """

    def __init__(
        self,
        x_tile: core.Tile,
        z_tile: core.Tile,
        x_layers: Iterable[Layer],
        z_layers: Iterable[Layer],
    ) -> None:
        """Initializes a superdense extraction from precomputed per-basis interaction layers.

        Args:
            x_tile: The X-basis stabilizer tile.
            z_tile: The Z-basis stabilizer tile.
            x_layers: CX interaction layers coupling the X-tile measure qubit to data qubits.
            z_layers: CX interaction layers coupling the Z-tile measure qubit to data qubits.

        Raises:
            ValueError: If either tile has no measure qubit.

        """
        if x_tile.measure_qubit is None or z_tile.measure_qubit is None:
            raise ValueError("Both x_tile and z_tile must define a measure qubit for superdense extraction.")
        mx, mz = x_tile.measure_qubit, z_tile.measure_qubit

        bell_cx = cx_layer([(mx, mz)])
        layers = (
            Layer(ops={"RX": [mx], "RZ": [mz]}),
            bell_cx,
            *x_layers,
            *z_layers,
            bell_cx,
            Layer(ops={"MX": [mx], "MZ": [mz]}),
        )

        # The Bell pair entangles mx and mz, so each stabilizer flow's mediating
        # measurement depends on both measure qubits; leave measurements empty for "auto".
        flows = (
            FlowSpec(start=x_tile, flags=x_tile.flags),
            FlowSpec(end=x_tile, flags=x_tile.flags),
            FlowSpec(start=z_tile, flags=z_tile.flags),
            FlowSpec(end=z_tile, flags=z_tile.flags),
        )
        super().__init__(tiles=core.Patch([x_tile, z_tile]), layers=layers, flows=flows)


def boundary_flows(
    code: core.StabilizerCode,
    *,
    at: Literal["start", "end"],
    basis: Literal["X", "Z"],
    select: Callable[[core.Tile], str | None] = lambda t: t.basis,
) -> list[FlowSpec]:
    """Build the boundary flows for a primitive that prepares or measures the data qubits.

    When data qubits are measured or prepared we are at a boundary in our logical
    computation. This requires special handling of stabilizer flows, since we have
    to discard some of the flows.

    This function builds one boundary flow per tile (stabilizer) and per logical observable.
    We use "at" to indicate a reset boundary ("end") or a measurement boundary ("start").
    "end" means that there is an outgoing flow, while "start" means there is an incoming flow.

    To decide whether to discard stabilizer flows, we use ``select(tile) != basis``.

    Args:
        code: The stabilizer code the primitive is built for.
        at: Which end of the flow these items anchor: "start" for a measure
            boundary, "end" for a prepare boundary.
        basis: The Pauli basis being tracked through this boundary.
        select: Returns a tile's basis/color. Defaults to ``tile.basis``,
            appropriate for codes where every tile has a uniform per-qubit
            basis; codes with mixed-basis tiles (e.g. XZZX surface codes)
            must supply their own.

    Returns:
        One :class:`FlowSpec` per tile and per logical observable.

    """
    tile_flows = [FlowSpec.at_boundary(at, tile, discarded=select(tile) != basis) for tile in code.tiles]
    logical_flows = [
        FlowSpec.at_boundary(at, item, discarded=discarded)
        for logical in code.logicals
        for item, discarded in (
            [(logical[0], basis != "X"), (logical[1], basis != "Z")]
            if isinstance(logical, tuple)
            else [(logical, set(logical.values()) != {basis})]
        )
    ]
    return [*tile_flows, *logical_flows]


def zip_primitives(primitives: list[Primitive]) -> Primitive:
    """Merge primitives that execute in parallel into a single primitive.

    Layers are aligned by index and merged (checked for qubit collisions);
    tiles and flows from every primitive are accumulated. Use
    :meth:`Primitive.__add__` instead to concatenate primitives that run
    sequentially.

    Args:
        primitives: The primitives executing simultaneously.

    Returns:
        A single :class:`Primitive` whose tiles, layers, and flows are the
        union of the inputs.

    Raises:
        ValueError: If the same tile appears in more than one primitive.

    """
    all_tiles: list[core.Tile] = []
    all_flows: list[FlowSpec] = []
    for prim in primitives:
        all_tiles.extend(prim.tiles)
        all_flows.extend(prim.flows)
    if len(all_tiles) != len(set(all_tiles)):
        raise ValueError("Duplicate tiles across primitives.")

    all_layers = merge_primitive_layers(primitives)

    return Primitive(tiles=core.Patch(all_tiles), layers=all_layers, flows=all_flows)
