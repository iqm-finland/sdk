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

"""Helper functions for extracting information from stabilizer codes or stim Circuits derived from stabilizer codes."""

from collections.abc import Sequence

import stim

from iqm.qecs.core import StabilizerCode, Tile


def code_has_overlapping_tiles(code: StabilizerCode) -> bool:
    """Check whether any tile's data-qubit support is included in another tile's support."""
    tiles = [t for t in code.tiles if t.data_set]
    for i, a in enumerate(tiles):
        for j, b in enumerate(tiles):
            if i != j and a.data_set <= b.data_set:
                # FIXME This is a heuristic, a proper convex hull intersection test is needed.
                return len(a.data_set) != 2
    return False


def get_qubit_to_tile_map(
    circuit: stim.Circuit,
    code: StabilizerCode,
    qubit_names: Sequence[str] | None = None,
) -> dict[str, Tile]:
    """Map qubit identifiers to their code tiles via stim coordinates.

    For a stim.Circuit that has been constructed from a stimflow.StabilizerCode with
    the stimflow.ChunkBuilder, the QUBIT_COORDS annotation is derived from the qubit
    coordinates in the stimflow.StabilizerCode.

    This method parses ``QUBIT_COORDS`` instructions from the stim circuit
    to obtain the ``(x, y)`` position of each stim qubit, then matches
    those positions against measure-qubit coordinates of the code tiles.

    When ``qubit_names`` is provided the returned dictionary maps physical
    qubit names to tiles.  When omitted (or ``None``), the returned
    dictionary maps the string representation of the stim qubit index to
    tiles.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` annotations.
        code: The stabilizer code instance.
        qubit_names: Optional qubit names ordered by index they appear in
            the stim circuit.  When ``None``, the string representation of
            the stim qubit index is used as key instead.

    Returns:
        Dictionary mapping qubit identifier (name or stim index string) to its ``Tile``.

    """
    coord_to_tile = {
        (tile.measure_qubit.real, tile.measure_qubit.imag): tile
        for tile in code.tiles
        if tile.measure_qubit is not None
    }

    qubit_to_tile: dict[str, Tile] = {}
    for qb_idx, qb_coords in circuit.get_final_qubit_coordinates().items():
        tile = coord_to_tile.get((qb_coords[0], qb_coords[1]))
        if tile is not None:
            key = qubit_names[qb_idx] if qubit_names is not None else str(qb_idx)
            qubit_to_tile[key] = tile

    return qubit_to_tile
