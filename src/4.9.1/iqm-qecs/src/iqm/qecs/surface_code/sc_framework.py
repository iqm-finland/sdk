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

"""Framework for surface code experiments."""

from collections.abc import Iterator
from typing import Any, Literal

import networkx as nx
import numpy as np

from iqm.qecs.codes import SurfaceCode, SurfaceCodeStability
from iqm.qecs.enums import LogicalState
from iqm.qecs.surface_code.utils.framework import SurfaceExperimentType, SurfaceStabilizerType

_NW, _NE, _SW, _SE = (-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5)
"""Offsets of the four corners of a stabilizer from its ancilla."""

_HOOK_ORDER = ((_NW, _SW, _NE, _SE), (_NW, _NE, _SW, _SE))
"""Order in which an ancilla meets its corners, one per CZ layer.

N-shaped (NW, SW, NE, SE) for stabilizer index 0, Z-shaped (NW, NE, SW, SE) for index 1.
"""

_PAULI_POSITION = {_NW: 0, _NE: 1, _SW: 2, _SE: 3}
"""Position in a stabilizer string of the Pauli acting on each corner."""

_STABILIZERS = {
    SurfaceStabilizerType.CSS: ("ZZZZ", "XXXX"),
    SurfaceStabilizerType.ZXXZ: ("ZXXZ", "ZXXZ"),
    SurfaceStabilizerType.XZZX: ("XZZX", "XZZX"),
}
"""Stabilizer string of stabilizer index 0 and 1 for each stabilizer type."""


class SurfaceFramework:
    """Framework for the surface code for arbitrary code distance, even and odd.

    Uses the rotated surface code as introduced in :cite:`Horsman2012Lattice`.

    Args:
        distance: Distance of the surface code.
        initial_state: Ideal logical state after the first QEC cycle.
        stabilizer_type: ``"CSS"``, ``"XZZX"`` or ``"ZXXZ"``. Stability experiments always use a CSS patch.
        experiment: ``"memory"``, ``"stability_x"``, ``"stability_z"``, ``"half_stability_x"`` or
            ``"half_stability_z"``. ``None`` means ``"memory"``.

    Raises:
        ValueError: If ``initial_state`` is not ``"0"``, ``"1"``, ``"+"`` or ``"-"``, if ``stabilizer_type`` is not a
            :class:`SurfaceStabilizerType` value, if ``experiment`` is not a :class:`SurfaceExperimentType` value, or
            if ``experiment`` is ``"stability_x"`` with ``"ZXXZ"`` stabilizers, whose circuit has non-deterministic
            detectors.

    TODO Add an optimal plotting functionality for visualization.

    """

    def __init__(
        self,
        distance: int,
        initial_state: Literal["0", "1", "+", "-"] = "0",
        stabilizer_type: str | SurfaceStabilizerType = SurfaceStabilizerType.CSS,
        experiment: str | SurfaceExperimentType | None = SurfaceExperimentType.MEMORY,
    ) -> None:
        """Initializes the framework."""
        self.distance: int = distance

        self.stabilizer_type = SurfaceStabilizerType(stabilizer_type)
        """Stabilizer type of the circuit. A stability patch's stabilizers are CSS, but its circuit uses this type."""
        self._stabilizers = _STABILIZERS[self.stabilizer_type]
        if LogicalState(initial_state).basis == "Y":
            raise ValueError(f"Initial state must be '0', '1', '+' or '-', got '{initial_state}'.")
        self.initial_state: Literal["0", "1", "+", "-"] = initial_state  # We have four options "0", "1", "+", "-"
        self.experiment = SurfaceExperimentType(experiment or SurfaceExperimentType.MEMORY)
        """The experiment the lattice and circuit are built for, memory if ``experiment`` is None."""
        if (self.experiment, self.stabilizer_type) == (SurfaceExperimentType.STABILITY_X, SurfaceStabilizerType.ZXXZ):
            raise ValueError(
                "The stability_x experiment with ZXXZ stabilizers is not supported: its circuit has non-deterministic "
                "detectors."
            )

        self.code: SurfaceCode | SurfaceCodeStability
        """The code of the experiment. A stability code is CSS, whatever ``stabilizer_type``.

        Its tiles, in order, are the ancillas, and its data qubits sorted by coordinates the data qubits.
        """
        boundary_type: Literal["X", "Z"] = "X" if self.experiment.value.endswith("x") else "Z"
        half = "half" in self.experiment.value
        self.basis: list[str] = [boundary_type] if half else ["X", "Z"]
        """Stabilizer bases present in the code: only the boundary basis for half stability, else both."""
        if self.experiment == SurfaceExperimentType.MEMORY:
            self.code = SurfaceCode(distance, stabilizer_type=SurfaceStabilizerType(stabilizer_type))
        else:
            self.code = SurfaceCodeStability(width=distance, boundary_type=boundary_type, half_stability=half)
        self.syndrome_index_to_coords: dict[int, tuple[float, float]] = {
            i: (tile.measure_qubit.real, tile.measure_qubit.imag) for i, tile in enumerate(self.code.tiles)
        }
        self.syndrome_coords_to_index = {coords: i for i, coords in self.syndrome_index_to_coords.items()}
        # The tile flag holds its checkerboard type, which is also its basis for a CSS code.
        self.syndrome_index_to_parity = {i: "basis=X" in tile.flags for i, tile in enumerate(self.code.tiles)}
        self.data_index_to_coords = {
            i: (int(q.real), int(q.imag))
            for i, q in enumerate(sorted(self.code.data_set, key=lambda q: (q.real, q.imag)))
        }
        self.data_coords_to_index = {coords: i for i, coords in self.data_index_to_coords.items()}
        # Filled NW, NE, SW, SE: set iteration order depends on it, and leaks into stored run properties.
        self.data_connection = {
            i: {
                self.data_coords_to_index[int(x + dx), int(y + dy)]
                for dx, dy in ((-0.5, 0.5), (0.5, 0.5), (-0.5, -0.5), (0.5, -0.5))
                if (int(x + dx), int(y + dy)) in self.data_coords_to_index
            }
            for i, (x, y) in self.syndrome_index_to_coords.items()
        }

    def _corners(self, coordinates: tuple[float, float], stab_index: int) -> list[tuple[int, str] | None]:
        """Data qubit and Pauli at each corner of the ancilla at ``coordinates`` in hook order, None if empty."""
        x, y = coordinates
        stabilizer = self._stabilizers[stab_index]
        return [
            (self.data_coords_to_index[x + dx, y + dy], stabilizer[_PAULI_POSITION[dx, dy]])  # type: ignore[index]
            if (x + dx, y + dy) in self.data_coords_to_index
            else None
            for dx, dy in _HOOK_ORDER[stab_index]
        ]

    def _initial_basis_corners(self) -> Iterator[tuple[int, str]]:
        """Data qubit index and Pauli of every corner of the stabilizers in the basis of the initial state."""
        initial_parity = LogicalState(self.initial_state).basis == "X"
        for index, parity in self.syndrome_index_to_parity.items():
            if parity == initial_parity:
                yield from filter(None, self._corners(self.syndrome_index_to_coords[index], int(parity)))

    def get_stabilizer_string(self, coordinates: tuple[float, float]) -> str:
        """Get the stabilizer string from its coordinates.

        Args:
            coordinates: Coordinates of the ancilla qubit.

        Returns:
            Concatenated pauli string representing the stabilizer.

        """
        return "".join(pauli for _, pauli in filter(None, self._corners(coordinates, int(sum(coordinates) % 2))))

    def get_ancilla_to_stabilizer_map(self) -> dict[str, str]:
        """Get a map from ancilla index to the stabilizer string.

        Returns:
            A dictionary containing the map.

        """
        stabilizer_map: dict[str, str] = {}

        for ancilla_idx, coordinates in self.syndrome_index_to_coords.items():
            stabilizer_map[f"A_{ancilla_idx}"] = self.get_stabilizer_string(coordinates=coordinates)

        return stabilizer_map

    def get_connection_graph(self) -> tuple[nx.Graph, dict[str, tuple[float, float]]]:
        """Get ``networkx`` graph for all active qubits and required connection between them.

        Returns:
            A tuple containing a ``networkx`` graph and a dictionary with qubit positions.

        """
        positions: dict[str, tuple[float, float]] = {}
        connections: list[tuple[str, str]] = []

        for ancilla_idx, coordinates in self.syndrome_index_to_coords.items():
            positions[f"A_{ancilla_idx}"] = coordinates

        for data_qubit_idx, coordinates in self.data_index_to_coords.items():
            positions[f"D_{data_qubit_idx}"] = coordinates

        for layered_connection in self.cz_generation_func():
            for ancilla_index, data_qubit_index in layered_connection:
                connections.append((f"A_{ancilla_index}", f"D_{data_qubit_index}"))

        graph: nx.Graph = nx.Graph()
        graph.add_nodes_from(list(positions.keys()))
        graph.add_edges_from(connections)

        return graph, positions

    def get_stabilizer_product(
        self,
        ancilla_results: np.ndarray,
        reset_ancilla: bool,
        observable_cycle: int = -1,
    ) -> tuple[np.ndarray, dict[str, np.ndarray[Any, np.dtype[np.float64]]]]:
        """Get all flips of the product of all stabilizers of one basis.

        For stability experiments, this product for one of the basis is an invariant 1.

        Args:
            ancilla_results: Boolean array of ancilla results of the shape ``(num_ancilla, cycle_count, repetitions)``.
            reset_ancilla: True, if ancilla is being reset after each QEC cycle.
            observable_cycle: The cycle we take the observable from.

        Returns:
            Tuple of the logical observable, i.e. the stabilizer product at ``observable_cycle``, and the
            stabilizer flip probability per cycle.

        """
        num_filter = 0 if reset_ancilla else 1

        if num_filter:
            padded = np.pad(ancilla_results, [(0, 0), (num_filter, 0), (0, 0)])
            stabilizers = np.bitwise_xor(padded[:, num_filter:, :], padded[:, :-num_filter, :])
        else:
            stabilizers = ancilla_results.copy()

        # Remove stabilizer results from the wrong basis
        stability_basis = self.experiment.value[-1].upper()
        stabilizer_flip_probability = {}
        first_product = {}
        index_to_parity = self.syndrome_index_to_parity
        for stabilizer_basis in self.basis:
            index = [
                measure_index
                for measure_index, parity in index_to_parity.items()
                if (stabilizer_basis == "X") == parity
            ]
            stabilizers_filtered = stabilizers[np.array(index), :, :]

            # make product of stabilizers
            stabilizer_product = np.bitwise_xor.reduce(stabilizers_filtered, axis=0)

            padded = np.pad(stabilizer_product, [(1, 0), (0, 0)])
            stabilizer_flips = np.bitwise_xor(padded[1:, :], padded[:-1, :])

            stabilizer_flip_probability[stabilizer_basis] = np.mean(stabilizer_flips, axis=1, keepdims=False)
            first_product[stabilizer_basis] = stabilizer_product[observable_cycle, :]

        observable = first_product[stability_basis]
        return observable, stabilizer_flip_probability

    def initial_data_gates(self) -> dict[int, str]:
        """Stim gates on the data qubits preparing the initial state.

        A data qubit in several stabilizers of the initial basis gets the gate of the last one.

        Returns:
            Stim gate name by data qubit index, without the data qubits needing no gate.

        """
        gates: dict[str, str | None] = (
            {"X": "H_NXZ", "Z": "X"} if self.initial_state in ("1", "-") else {"X": "H", "Z": None}
        )
        paulis = dict(self._initial_basis_corners())
        return {data: gate for data, pauli in paulis.items() if (gate := gates[pauli])}

    def data_measured_in_x_basis(self) -> set[int]:
        """Data qubits rotated into the X basis before the final measurement.

        Returns:
            Indices of the data qubits on which a stabilizer of the initial basis acts with X.

        """
        return {data for data, pauli in self._initial_basis_corners() if pauli == "X"}

    def cz_generation_func(self) -> list[set[tuple[int, int]]]:
        """Generate qubit index pair for CZ gates in four layer.

        Returns:
            List of sets, where each set contains pairs of qubits that require a CZ gate in each layer.

        """
        corners = {
            index: self._corners(coords, int(sum(coords) % 2))
            for index, coords in self.syndrome_index_to_coords.items()
        }
        return [
            {(index, corner[0]) for index, ancilla_corners in corners.items() if (corner := ancilla_corners[layer])}
            for layer in range(4)
        ]

    def data_hadamard_generation_func(self) -> list[set[tuple[int, int]]]:
        """Generate data qubit indices for single qubit gates around the four CZ layers.

        Returns:
            Five sets, one before each of the four CZ layers and one after the last, each holding the
            ``(data_index, stabilizer_parity)`` pairs that require a single qubit gate there. ``stabilizer_parity``
            is ``int`` of ``syndrome_index_to_parity`` of the stabilizer the gate belongs to, 1 for X-type.

        """
        data_hadamard_index: list[set[tuple[int, int]]] = [set() for _ in range(5)]
        stab_indices = [int(self.syndrome_index_to_parity[index]) for index in self.syndrome_index_to_coords]
        corners = [
            (stab_index, self._corners(coords, stab_index))
            for stab_index, coords in zip(stab_indices, self.syndrome_index_to_coords.values(), strict=True)
        ]
        for layer_index in range(4):
            for stab_index, ancilla_corners in corners:
                corner = ancilla_corners[layer_index]
                if corner and corner[1] == "X":
                    # An H closing the previous CZ and one opening this CZ on the same qubit cancel.
                    data_hadamard_index[layer_index] ^= {(corner[0], stab_index)}
                    data_hadamard_index[layer_index + 1].add((corner[0], stab_index))

        return data_hadamard_index

    def number_ancilla(self) -> int:
        """Number of ancilla qubits in the code."""
        return len(self.code.tiles)
