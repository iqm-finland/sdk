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

"""Utils to emit stimflow.Chunk from Primitive."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import stim

from iqm.qecs import core
from iqm.qecs.enums import BoundaryRole

if TYPE_CHECKING:
    from iqm.qecs.core.primitive import FlowSpec, Layer


def to_chunk(primitive: core.primitive.Primitive, boundary_tag_suffix: str | None = None) -> core.Chunk:
    """Build a chunk implementing a primitive's tiles, layers, and flows.

    When boundary_tag_suffix is given, a TICK tagged f"{BoundaryRole.START}|{boundary_tag_suffix}" is inserted
    immediately before the primitive's own instructions, and one tagged f"{BoundaryRole.END}|{boundary_tag_suffix}"
    immediately after. This lets a later pass recover which instructions came from this primitive
    occurrence. Note that subsequent ChunkCompiler.finish_circuit() calls (as in
    LogicalCircuitBuilder.compile()) will remove the final end-region tick.

    Args:
        primitive: The primitive to emit.
        boundary_tag_suffix: Optional tag text shared by both boundary ticks (e.g. "op=cycle|code=SurfaceCode").

    Returns:
        A finished chunk.

    """
    all_qubits: set[complex] = set()
    for tile in primitive.tiles:
        all_qubits |= tile.data_set
    for layer in primitive.layers:
        all_qubits |= layer.support

    builder = core.ChunkBuilder(allowed_qubits=all_qubits)

    if boundary_tag_suffix is not None:
        builder.append("TICK", tag=f"{BoundaryRole.START}|{boundary_tag_suffix}")

    for layer in primitive.layers:
        _append_layer_to_builder(builder, layer)

    if boundary_tag_suffix is not None:
        builder.append("TICK", tag=f"{BoundaryRole.END}|{boundary_tag_suffix}")

    for flow in primitive.flows:
        _attach_flow_spec(builder, flow)

    return builder.finish_chunk()


_LAYER_OP_TO_STIM: dict[str, tuple[str, str]] = {
    "MOVE": ("CZSWAP", ""),
}
"""Translation rules for `Layer.ops` keys that name a custom op rather than a stim gate directly."""


def _layer_op_to_stim(op: str) -> tuple[str, str]:
    """Translates a `Layer.ops` key to the (stim gate, tag) it compiles to.

    Ops not in `_LAYER_OP_TO_STIM` are assumed to already be stim gate names, with no tag.
    """
    return _LAYER_OP_TO_STIM.get(op, (op, ""))


def _append_layer_to_builder(builder: core.ChunkBuilder, layer: Layer) -> None:
    """Translate a single merged layer into ChunkBuilder instructions."""
    has_content = False
    for op, qubits in layer.ops.items():
        if not qubits:
            continue
        gate, tag = _layer_op_to_stim(op)
        gate_data = stim.gate_data(gate)

        def measure_key_func(e: complex) -> Any:
            return e

        if gate_data.produces_measurements and layer.measure_key_map:
            _m = dict(layer.measure_key_map)

            def measure_key_func(e: complex) -> Any:
                return _m.get(e, e)

        if gate_data.is_two_qubit_gate:
            pairs = [(qubits[i], qubits[i + 1]) for i in range(0, len(qubits), 2)]
            builder.append(gate, pairs, measure_key_func=measure_key_func, tag=tag)
        else:
            builder.append(gate, qubits, measure_key_func=measure_key_func, tag=tag)
        has_content = True

    if has_content:
        builder.append("TICK")


def _attach_flow_spec(builder: core.ChunkBuilder, flow: FlowSpec) -> None:
    """Attach a single flow spec to the builder, resolving empty measurements to "auto"."""
    if flow.discarded:
        if flow.start is not None:
            builder.add_discarded_flow_input(flow.start)
        if flow.end is not None:
            builder.add_discarded_flow_output(flow.end)
        return
    builder.add_flow(
        start=flow.start,
        end=flow.end,
        measurements=flow.measurements if flow.measurements else "auto",
        flags=flow.flags,
    )
