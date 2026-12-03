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
#
# The tile layout of the rotated surface code is adapted from stimflow
# (``stimflow/_chunk/_chunk_builder_test.py``, https://github.com/quantumlib/Stim)
# by Craig Gidney, Copyright Google LLC, licensed under the Apache License,
# Version 2.0. Modified by IQM Quantum Computers: rectangular patches, XZZX/ZXXZ
# stabilizers and a stability variant added.

"""Implementations of the surface code."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from iqm.qecs import core
from iqm.qecs.enums import SurfaceStabilizerType

from ..utils.stim_tools import pauli_map_from_qubits, pauli_map_from_xs, pauli_map_from_zs


class SurfaceCodeOptions(BaseModel):
    """Configuration options for :class:`SurfaceCode`."""

    model_config = ConfigDict(validate_assignment=True)

    width: int = Field(default=3, description="Number of data-qubit columns.")
    """Number of data-qubit columns."""

    height: int | None = Field(default=None, description="Number of data-qubit rows, defaults to width.")
    """Number of data-qubit rows. ``None`` makes the patch square, i.e. ``height == width``."""

    stabilizer_type: SurfaceStabilizerType = Field(
        default=SurfaceStabilizerType.CSS, description="Stabilizer type: 'CSS', 'XZZX', or 'ZXXZ'."
    )
    """Stabilizer type, one of ``"CSS"``, ``"XZZX"``, or ``"ZXXZ"``."""


class SurfaceCodeStabilityOptions(BaseModel):
    """Configuration options for :class:`SurfaceCodeStability`."""

    model_config = ConfigDict(validate_assignment=True)

    width: int = Field(default=3, description="Number of data-qubit columns.")
    """Number of data-qubit columns."""

    height: int | None = Field(default=None, description="Number of data-qubit rows, defaults to width.")
    """Number of data-qubit rows. ``None`` makes the patch square, i.e. ``height == width``."""

    boundary_type: Literal["X", "Z"] = Field(default="X", description="Pauli type shared by all four boundaries.")
    """Pauli type shared by all four boundaries."""

    half_stability: bool = Field(default=False, description="If True, keep only boundary-type stabilizers.")
    """Whether to keep only the boundary-type stabilizers."""


def _non_css_bases_for_data(m: complex, data: list[complex], stabilizer_type: SurfaceStabilizerType) -> str:
    """Return per-qubit basis string for non-CSS (XZZX or ZXXZ) stabilizers.

    For XZZX, anti-diagonal neighbors get X and diagonal neighbors get Z.
    For ZXXZ the assignment is the complement: diagonal neighbors get X and
    anti-diagonal neighbors get Z.

    Args:
        m: Measure qubit coordinate.
        data: Data qubit coordinates of the tile.
        stabilizer_type: ``"XZZX"`` or ``"ZXXZ"``.

    Returns:
        A string of single-character Pauli labels, one per data qubit.

    """
    bases = []
    for d in data:
        dx = d.real - m.real
        dy = d.imag - m.imag
        anti_diagonal = dx * dy < 0
        if stabilizer_type == SurfaceStabilizerType.XZZX:
            bases.append("X" if anti_diagonal else "Z")
        elif stabilizer_type == SurfaceStabilizerType.ZXXZ:
            bases.append("Z" if anti_diagonal else "X")
        else:
            raise ValueError("")
    return "".join(bases)


def _build_observables(
    patch: core.Patch,
    stabilizer_type: SurfaceStabilizerType,
) -> tuple[core.PauliMap, core.PauliMap]:
    """Build logical observables for the rotated surface code.

    Args:
        patch: Stabilizer patch of the code.
        stabilizer_type: ``"CSS"``, ``"XZZX"``, or ``"ZXXZ"``.

    Returns:
        A tuple ``(obs_x, obs_z)`` of logical X and Z observables.

    """
    if stabilizer_type == SurfaceStabilizerType.CSS:
        obs_x = pauli_map_from_xs([q for q in patch.data_set if q.real == 0], obs_name="LX")
        obs_z = pauli_map_from_zs([q for q in patch.data_set if q.imag == 0], obs_name="LZ")
    elif stabilizer_type == SurfaceStabilizerType.XZZX:
        obs_x = pauli_map_from_qubits(
            {q: "X" if int(q.imag) % 2 else "Z" for q in patch.data_set if q.real == 0}, obs_name="LX"
        )
        obs_z = pauli_map_from_qubits(
            {q: "Z" if int(q.real) % 2 else "X" for q in patch.data_set if q.imag == 0}, obs_name="LZ"
        )
    elif stabilizer_type == SurfaceStabilizerType.ZXXZ:
        obs_x = pauli_map_from_qubits(
            {q: "Z" if int(q.imag) % 2 else "X" for q in patch.data_set if q.real == 0}, obs_name="LX"
        )
        obs_z = pauli_map_from_qubits(
            {q: "X" if int(q.real) % 2 else "Z" for q in patch.data_set if q.imag == 0}, obs_name="LZ"
        )
    else:
        raise ValueError(f"stabilizer_type must be 'CSS', 'XZZX', or 'ZXXZ', got {stabilizer_type!r}")

    return obs_x, obs_z


class SurfaceCode(core.StabilizerCode):
    """Rotated surface code supporting CSS, XZZX and ZXXZ-type stabilizers."""

    options = SurfaceCodeOptions()

    def __init__(
        self,
        width: int = 3,
        *,
        height: int | None = None,
        stabilizer_type: SurfaceStabilizerType = SurfaceStabilizerType.CSS,
    ) -> None:
        """Initialize a rotated surface code.

        Args:
            width: Number of data-qubit columns.
            height: Number of data-qubit rows. If not specified: same as ``width``.
            stabilizer_type: ``"CSS"`` for the standard surface code with
                uniform X / Z stabilizers, ``"XZZX"`` for the XZZX variant,
                or ``"ZXXZ"`` for the complementary ZXXZ variant.

        Returns: None.

        """
        self.options = self.options.model_validate(
            {"width": width, "height": height, "stabilizer_type": stabilizer_type}
        )
        stabilizer_type = self.options.stabilizer_type

        if height is None:
            height = width

        stabilizers = []
        for x in range(-1, width):
            for y in range(-1, height):
                m = x + 1j * y + 0.5 + 0.5j
                data = [m + 1j**k * (0.5 + 0.5j) for k in range(4)]
                data = [d for d in data if 0 <= d.real < width]
                data = [d for d in data if 0 <= d.imag < height]
                # X tile on the bulk plaquette at the bottom-left corner, as in SurfaceFramework.
                tile_color = "ZX"[(x + y) % 2 == 0]
                if (m.real < 0 or m.real > width - 1) and tile_color == "X":
                    continue
                if (m.imag < 0 or m.imag > height - 1) and tile_color == "Z":
                    continue
                if len(data) not in [2, 4]:
                    continue

                if stabilizer_type == SurfaceStabilizerType.CSS:
                    bases = tile_color
                else:
                    bases = _non_css_bases_for_data(m, data, stabilizer_type)

                stabilizers.append(
                    core.Tile(
                        measure_qubit=m,
                        data_qubits=data,
                        bases=bases,
                        flags=[f"basis={tile_color}"],
                    )
                )

        patch = core.Patch(stabilizers)
        obs_x, obs_z = _build_observables(patch, stabilizer_type)
        super().__init__(stabilizers=patch, logicals=[(obs_x, obs_z)], name="surface_code")

    @property
    def distance(self) -> int:
        """Distance of the code, equal to the smaller of ``width`` and ``height``."""
        return min(self.options.width, self.options.height or self.options.width)

    def get_observable_by_basis(
        self,
        index: int,
        basis: Literal["X", "Y", "Z"],
        *,
        default: Any = "__!not_specified",
    ) -> core.PauliMap:
        """Return the PauliMap representing a logical observable of the surface code.

        It assumes the first logical observable to be logical Pauli-X.

        Args:
             index: Index of the logical qubit. Surface code has only a single logical qubit.
             basis: Which basis to return.
             default: Accepted for compatibility with the parent class but unused.

        Returns:
              Logical observable of the surface code in the requested basis.

        Raises:
            ValueError: If *basis* is not ``"X"`` or ``"Z"``.

        """
        obs = self.logicals[index]
        assert isinstance(obs, tuple)
        l1, l2 = obs
        if basis == "X":
            return l1
        elif basis == "Z":
            return l2
        raise ValueError(f"Basis must be 'X' or 'Z', got {basis!r}")


class SurfaceCodeStability(core.StabilizerCode):
    """Rotated surface code for stability experiments.

    The stability experiment, described in :cite:`Gidney2022stability`, uses a surface code
    where all four boundaries are of the same Pauli type (X or Z).

    The ``width`` and ``height`` parameters control the dimensions of the
    data-qubit lattice.  Corner data qubits that would create weight-1
    boundary stabilizers are automatically removed.
    """

    options = SurfaceCodeStabilityOptions()

    def __init__(
        self,
        *,
        width: int = 3,
        height: int | None = None,
        boundary_type: Literal["X", "Z"] = "X",
        half_stability: bool = False,
    ) -> None:
        """Initialize a rotated surface code for a stability experiment.

        Args:
            width: Number of data-qubit columns.
            height: Number of data-qubit rows.  When ``None``, defaults to
                ``width`` (square lattice).
            boundary_type: Pauli type shared by all four boundaries, ``"X"`` or ``"Z"``.
            half_stability: If ``True``, omit all tiles whose Pauli type is
                opposite to ``boundary_type``, keeping only the boundary-type
                stabilizers.

        Returns: None.

        """
        self.options = self.options.model_validate(
            {"width": width, "height": height, "boundary_type": boundary_type, "half_stability": half_stability}
        )
        if height is None:
            height = width

        data_qubits = {x + 1j * y for x in range(width) for y in range(height)}

        # Iteratively remove data qubits that create weight-1 boundary stabilizers.
        changed = True
        while changed:
            changed = False
            for x in range(-1, width):
                for y in range(-1, height):
                    m = x + 1j * y + 0.5 + 0.5j
                    data = [d for d in (m + 1j**k * (0.5 + 0.5j) for k in range(4)) if d in data_qubits]
                    even_parity = (x + y) % 2 == 0
                    flip = even_parity if boundary_type == "X" else not even_parity
                    tc = "Z" if flip else "X"
                    is_boundary = len(data) < 4
                    if is_boundary and tc == boundary_type and len(data) == 1:
                        data_qubits -= set(data)
                        changed = True

        # Build all stabilizer tiles. For the stability experiment all
        # boundaries are of the same type, so we keep weight-2 tiles
        # on every edge for the boundary basis but drop weight-2 tiles for the other basis.
        stabilizers: list[core.Tile] = []
        for x in range(-1, width):
            for y in range(-1, height):
                m = x + 1j * y + 0.5 + 0.5j
                data = [m + 1j**k * (0.5 + 0.5j) for k in range(4)]
                data = [d for d in data if d in data_qubits]

                if not data:
                    continue

                # The checkerboard coloring must place the boundary_type on
                # edge positions. Use default coloring for X-type flip for Z.
                even_parity = (x + y) % 2 == 0
                flip = even_parity if boundary_type == "X" else not even_parity
                tile_color: Literal["X", "Z"] = "Z" if flip else "X"

                is_boundary = len(data) < 4
                if is_boundary and tile_color != boundary_type:
                    continue
                if len(data) < 2:
                    continue

                stabilizers.append(
                    core.Tile(
                        measure_qubit=m,
                        data_qubits=data,
                        bases=tile_color,
                        flags={f"basis={tile_color}"},
                    )
                )

        if half_stability:
            stabilizers = [t for t in stabilizers if t.basis == boundary_type]

        patch = core.Patch(stabilizers)

        super().__init__(
            stabilizers=patch,
            logicals=[],
            name="surface_code_stability",
        )

    @property
    def distance(self) -> int:
        """Distance of the code, always 0.

        Stability experiments have no logical observable and the relevant distance depends on the number of
        rounds rather than the code geometry.
        """
        return 0

    def get_stability_observable(self) -> list[core.PauliMap]:
        """Return the stabilizers whose product is the observable of the stability experiment.

        The boundary-type stabilizers of the stability patch multiply to the identity, so their
        joint measurement parity is deterministic and can be tracked as an observable even though
        the code carries no logical qubit.

        Returns:
            The :class:`~stimflow.PauliMap` of every boundary-type stabilizer tile.

        """
        return [t.to_pauli_map() for t in self.tiles if t.basis == self.options.boundary_type]
