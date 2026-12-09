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

"""Implementations of surface code stabilizer measurement primitives."""

from enum import Enum
from typing import Any, Literal

from iqm.qecs import core
from iqm.qecs.core.code_primitives import CodePrimitive, CyclePrimitive
from iqm.qecs.core.primitive import Layer, Primitive, boundary_flows, measure_stabilizer
from iqm.qecs.enums import LogicalProductBasis, LogicalProductState, LogicalState


def _tile_color(tile: core.Tile) -> str:
    """Return the color of the surface code tile from its flags.

    The color is determined by the type of stabilizer the tile
    would measure in a surface code with stabilizer type 'CSS'.
    """
    for flag in tile.flags:
        if flag.startswith("basis="):
            return flag[len("basis=") :]
    raise ValueError("Tile missing color flag")


class Orientation(Enum):
    """Gate-ordering orientation for surface-code stabilizer extraction."""

    N = 0
    """И-shaped gate order NW, SW, NE, SE."""

    Z = 1
    """Z-shaped gate order NW, NE, SW, SE."""


# Offsets from the measure qubit to its four neighboring data qubits,
# listed in the order prescribed by each orientation.
_OFFSETS: dict[Orientation, list[complex]] = {
    Orientation.Z: [
        -0.5 + 0.5j,  # NW
        0.5 + 0.5j,  # NE
        -0.5 - 0.5j,  # SW
        0.5 - 0.5j,  # SE
    ],
    Orientation.N: [
        -0.5 + 0.5j,  # NW
        -0.5 - 0.5j,  # SW
        0.5 + 0.5j,  # NE
        0.5 - 0.5j,  # SE
    ],
}


def _per_qubit_basis(
    code: core.StabilizerCode,
    logical_basis: Literal["X", "Z"],
) -> dict[complex, str]:
    """Collects the individual basis of each data qubit from stabilizer tiles
    whose color matches the logical basis.

    Args:
        code: The stabilizer code whose data qubits are queried.
        logical_basis: The logical basis driving the operation ("X" or "Z").

    Returns:
        A mapping from data-qubit coordinate to its single-qubit basis.

    """
    result: dict[complex, str] = {}
    for tile in code.tiles:
        color = _tile_color(tile)
        if color != logical_basis:
            continue
        result.update({q: b for q, b in zip(tile.data_qubits, tile.bases) if q is not None})
    return result


class SurfaceCodeCyclePrimitive(CyclePrimitive):
    """Implements a single surface-code syndrome extraction cycle
    by mapping each tile to a single-ancilla stabilizer measurement.

    The entangling gate ordering is configured per tile 'color', where the
    tile color is determined by the type of stabilizer the tile would
    measure in a surface code with stabilizer type 'CSS'.

    Args:
        x_tile_orientation: CX/CZ-gate ordering for X-color tiles.
        z_tile_orientation: CX/CZ-gate ordering for Z-color tiles.

    """

    def __init__(
        self,
        x_tile_orientation: Orientation = Orientation.Z,
        z_tile_orientation: Orientation = Orientation.N,
    ) -> None:
        self.tile_color_to_orientation = {
            "X": x_tile_orientation,
            "Z": z_tile_orientation,
        }

    def to_primitives(self, code: core.StabilizerCode) -> list[Primitive]:
        """Map each tile to a stabilizer measurement, to be zipped in parallel.

        Args:
            code: The stabilizer code whose tiles are iterated.

        Returns:
            A list containing all per-tile primitives.

        """
        primitives: list[Primitive] = []
        for tile in code.tiles:
            orientation = self.tile_color_to_orientation[_tile_color(tile)]
            primitives.append(measure_stabilizer(tile, _OFFSETS[orientation]))
        return primitives


class SurfaceCodeInitPrimitive(CodePrimitive):
    """Prepare a surface code in the chosen logical state.

    For CSS codes all data qubits are reset in the same basis (Z for states
    "0"/"1", X for states "+"/"-").  For mixed-basis codes, each data qubit's
    reset basis is determined by its per-qubit basis within the stabilizer
    tiles whose stabilizer basis matches the logical-state basis.
    """

    def to_primitive(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        *,
        state: LogicalState | str | LogicalProductState = LogicalState.ZERO,
        **_kwargs: Any,
    ) -> Primitive:
        """Build the declarative primitive that prepares the surface-code logical state.

        Note: An additional code cycle is required to project into a valid code state!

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
                agree with *basis*.

        """
        product_state = LogicalProductState.parse(state, len(code.logicals))
        state = product_state.as_single()
        init_basis = state.basis
        if init_basis == "Y":
            raise ValueError("Y-basis initialization is not supported for the surface code.")
        product_state.resolve_basis(basis)

        qubit_reset_basis = _per_qubit_basis(code, init_basis)
        x_qubits = core.sorted_complex([q for q, b in qubit_reset_basis.items() if b == "X"])
        z_qubits = core.sorted_complex([q for q, b in qubit_reset_basis.items() if b == "Z"])

        rotation_ops: dict[str, list[complex]] = {}
        if state in (LogicalState.ONE, LogicalState.MINUS):
            if z_qubits:
                rotation_ops["X"] = z_qubits
            if x_qubits:
                rotation_ops["H_NXZ"] = x_qubits
        elif x_qubits:
            rotation_ops["H"] = x_qubits
        layers = (Layer(ops={"RZ": core.sorted_complex(code.data_set)}), Layer(ops=rotation_ops))

        flows = boundary_flows(code, at="end", basis=init_basis, select=_tile_color)

        return Primitive(tiles=core.Patch(code.tiles), layers=layers, flows=flows)


class SurfaceCodeMeasurePrimitive(CodePrimitive):
    """Measure a surface-code in the chosen logical basis.

    For CSS codes all data qubits are measured in the same basis.
    For mixed-basis codes, each data qubit's measurement basis is determined
    by its per-qubit basis within the stabilizer tiles whose stabilizer
    matches the logical measurement basis.
    """

    def to_primitive(
        self,
        code: core.StabilizerCode,
        basis: LogicalProductBasis | str,
        **_kwargs: Any,
    ) -> Primitive:
        """Build the declarative primitive that measures all data qubits in the appropriate basis.

        Args:
            code: The stabilizer code to measure.
            basis: Pauli basis to track logical observables in, determining which stabilizers
                produce measurement flows. Only a basis shared by every logical qubit is
                supported. ``"Y"`` is not supported and is treated as ``"Z"``.

        Returns:
            A primitive that measures every data qubit in Z, after an H on every data qubit
            whose measurement basis is X (all of them for CSS codes measured in X).

        """
        tracked_basis = LogicalProductBasis.parse(basis, len(code.logicals)).as_single()
        measure_basis: Literal["X", "Z"] = "X" if tracked_basis == "X" else "Z"

        qubit_measure_basis = _per_qubit_basis(code, measure_basis)
        x_qubits = core.sorted_complex([q for q, b in qubit_measure_basis.items() if b == "X"])

        layers = (
            Layer(ops={"H": x_qubits} if x_qubits else {}),
            Layer(ops={"MZ": core.sorted_complex(code.data_set)}),
        )

        flows = boundary_flows(code, at="start", basis=measure_basis, select=_tile_color)

        return Primitive(tiles=core.Patch(code.tiles), layers=layers, flows=flows)
