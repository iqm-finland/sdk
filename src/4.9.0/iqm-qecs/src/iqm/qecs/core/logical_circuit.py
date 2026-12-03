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

"""High-level logical circuit abstraction for QEC experiments.

Provides a LogicalCircuitBuilder class that allows defining logical circuits
via registered logical operations such as "cycle", "init" or "measure". The
logical operations are stored in an `op_table` which resolve to chosen primitives
for each code. A default `op_table` is loaded for convenience.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from typing import Any

import stim

from iqm.qecs.codes.default_logical_op_table import default_logical_op_table
from iqm.qecs.core import ChunkCompiler, ChunkLoop, Flow, FlowMetadata, PauliMap, StabilizerCode
from iqm.qecs.core.compilation_performance import warn_if_compilation_is_slow
from iqm.qecs.core.logical_op_table import LogicalOpTable
from iqm.qecs.enums import LogicalOpSymbol, LogicalProductBasis, LogicalProductState, LogicalState


@dataclasses.dataclass(frozen=True)
class PatchHandle:
    """Identifies a logical patch in a logical circuit."""

    id: int
    """Index of the patch, unique within its builder."""

    code: StabilizerCode = dataclasses.field(repr=False)
    """The stabilizer code the patch is encoded in."""


@dataclasses.dataclass(frozen=True)
class LogicalOp:
    """A single symbolic logical operation."""

    symbol: LogicalOpSymbol
    """Name of the operation, e.g. ``"init"``, ``"cycle"``, or ``"measure"``."""

    patch: PatchHandle | None = None
    """The patch this operation acts on. ``None`` for operations such as
    ``"track_observable"`` that address the compiler rather than a patch."""

    basis: LogicalProductBasis | None = None
    """The Pauli basis for observable tracking, one letter per logical qubit of the patch's
    code. ``None`` when the operation has no basis."""

    repetitions: int = 1
    """How many times this operation is repeated (mainly useful for cycles)."""

    kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)
    """Additional keyword arguments forwarded to the primitive's ``to_chunk`` method."""


class LogicalCircuitBuilder:
    """Builder for constructing a logical circuit.

    Patches are created with :meth:`init_patch`, which returns a :class:`PatchHandle` that
    identifies the patch for all subsequent operations. The builder maintains an
    operation table that resolves instructions such as "cycle" or "measure" to a QEC code
    specific implementation, validated at record time.

    To compile a stim circuit call the ``compile`` method.

    Args:
        op_table: The operation table to use.  When ``None``,
            :func:`default_logical_op_table` provides a table with all
            known codes pre-registered.

    """

    def __init__(self, op_table: LogicalOpTable | None = None) -> None:
        if op_table is None:
            op_table = default_logical_op_table()
        self._op_table = op_table
        self._ops: list[LogicalOp] = []
        self._active_patch_basis: dict[int, LogicalProductBasis] = {}
        self._patch_count = 0

    @property
    def op_table(self) -> LogicalOpTable:
        """The operation table used for validation and compilation."""
        return self._op_table

    @property
    def operations(self) -> tuple[LogicalOp, ...]:
        """Return all recorded operations."""
        return tuple(self._ops)

    def __len__(self) -> int:
        return len(self._ops)

    def init_patch(
        self,
        code: StabilizerCode,
        *,
        state: LogicalState | str | LogicalProductState = LogicalState.ZERO,
        basis: LogicalProductBasis | str | None = None,
    ) -> PatchHandle:
        """Create a new patch and initialize it in *state*.

        Args:
            code: The stabilizer code the patch is encoded in.
            state: Logical state to prepare, e.g. ``"0"`` or ``"+"``. Codes encoding several
                logical qubits may instead take a product state
                with one state per logical qubit, e.g. ``"01"`` or the mixed-basis ``"0+"``.
                Note the Y states ``"+i"`` and ``"-i"`` are single entries spanning two
                characters, so ``"0+i"`` is a two-logical-qubit product state.
            basis: Pauli basis to track logical observables in, either a single letter shared
                by every logical qubit or one letter per logical qubit.

        Returns:
            The handle identifying the new patch.

        Raises:
            NotImplementedError: If a patch was already initialized. Only one patch
                per circuit is currently supported.

        """
        if self._patch_count:
            raise NotImplementedError("Only a single patch per logical circuit is currently supported.")
        prepared_state = LogicalProductState.parse(state, len(code.logicals))
        tracked_basis = prepared_state.resolve_basis(basis)
        patch = PatchHandle(id=self._patch_count, code=code)
        self._patch_count += 1
        self._active_patch_basis[patch.id] = tracked_basis
        self._record(LogicalOpSymbol.INIT, patch, kwargs={"state": prepared_state})
        return patch

    def cycle(self, patch: PatchHandle, *, repetitions: int = 1) -> None:
        """Measure all stabilizers of the code in *patch* for *repetitions* rounds.

        Args:
            patch: The patch to cycle.
            repetitions: Number of cycles.

        """
        self._record(LogicalOpSymbol.CYCLE, patch, repetitions=repetitions)

    def measure(self, patch: PatchHandle) -> None:
        """Destructively measure *patch* in the basis it was initialized in.

        The patch cannot be used in further operations afterwards.

        Args:
            patch: The patch to measure.

        """
        self._record(LogicalOpSymbol.MEASURE, patch)
        del self._active_patch_basis[patch.id]

    def track_observable(self, paulis: Sequence[PauliMap], name: str = "OBS") -> None:
        """Declare the product of *paulis* to be an observable tracked from here on.

        Args:
            paulis: The stabilizer Pauli products whose joint parity forms the observable, e.g.
                from :meth:`~iqm.qecs.codes.SurfaceCodeStability.get_stability_observable`.
            name: Observable name, determining the observable index. Only matters when
                more than one observable is tracked.

        Raises:
            ValueError: If *paulis* is empty.

        """
        if not paulis:
            raise ValueError("'paulis' is required for observable tracking.")
        self._ops.append(LogicalOp(symbol=LogicalOpSymbol.TRACK_OBSERVABLE, kwargs={"paulis": paulis, "name": name}))

    def _record(
        self,
        symbol: LogicalOpSymbol,
        patch: PatchHandle,
        *,
        repetitions: int = 1,
        kwargs: dict[str, Any] | None = None,
    ) -> None:
        """Validate a patch operation against the op table and record it."""
        self._op_table.lookup(type(patch.code), symbol)
        basis = self._active_patch_basis.get(patch.id)
        if basis is None:
            raise ValueError(f"{patch} is not active. Patches are created by 'init' and retired by 'measure'.")
        self._ops.append(
            LogicalOp(symbol=symbol, patch=patch, basis=basis, repetitions=repetitions, kwargs=kwargs or {})
        )

    def compile(
        self,
        *,
        metadata_func: Callable[[Flow], FlowMetadata] | None = None,
        add_region_boundary_ticks: bool = False,
    ) -> tuple[stim.Circuit, dict]:
        """Compile the recorded operations into a stim circuit.

        Each :class:`LogicalOp` is looked up in the operation table, converted
        to a :class:`Chunk` (or :class:`ChunkLoop` for ``repetitions > 1``),
        and appended to a :class:`ChunkCompiler`. Note that ChunkCompiler will
        unavoidably remove the final TICK of a circuit.

        Args:
            metadata_func: Forwarded to :class:`ChunkCompiler`.
            add_region_boundary_ticks: Defaults to False. When True, each operation's chunk gets
                an extra TICK inserted before and after its own instructions, tagged with the
                operation's op/code and whether it marks the region's start or end. This lets a
                later pass recover which instructions came from which operation, at the cost of
                inserting TICKs that aren't part of any primitive's own circuit. Leave this False
                to keep the TICK structure exactly as the primitives generate it.

        Returns:
            A compiled ``stim.Circuit`` and a context dictionary containing the
            mapping from complex qubit coordinates to integer stim qubit index.

        """
        warn_if_compilation_is_slow()
        compiler = ChunkCompiler(
            metadata_func=metadata_func,
        )

        for op in self._ops:
            if op.symbol == LogicalOpSymbol.TRACK_OBSERVABLE:
                _track_observable(compiler, op.kwargs["paulis"], op.kwargs["name"])
                continue

            assert op.patch is not None and op.basis is not None
            if op.symbol == LogicalOpSymbol.INIT:
                _seed_observable_indices(compiler, op.patch.code, op.basis)
            primitive = self._op_table.lookup(type(op.patch.code), op.symbol)
            boundary_tag_suffix = f"op={op.symbol}|code={op.patch.code.name}" if add_region_boundary_ticks else None
            chunk = primitive.to_chunk(op.patch.code, op.basis, boundary_tag_suffix=boundary_tag_suffix, **op.kwargs)

            if op.repetitions > 1:
                compiler.append(ChunkLoop([chunk], repetitions=op.repetitions))
            else:
                compiler.append(chunk)

        context = {"mapping": compiler.q2i}

        return compiler.finish_circuit(), context


def _seed_observable_indices(compiler: ChunkCompiler, code: StabilizerCode, basis: LogicalProductBasis) -> None:
    """Claim one observable index per logical qubit of *code*, in logical-qubit order.

    The compiler otherwise numbers observables by first appearance, which depends on which
    chunk first has to include a measurement record for them. For a mixed-basis patch that
    is not the logical-qubit order: an X observable crossing a superdense cycle is included
    there, while a Z observable of the same patch waits until the final readout.
    """
    observables = (
        observable
        for index in range(len(code.logicals))
        if (observable := code.get_observable_by_basis(index, basis[index], default=None)) is not None
    )
    compiler.ensure_observables_included([obs.obs_name for obs in observables if obs.obs_name is not None])


def _track_observable(
    compiler: ChunkCompiler,
    paulis: Sequence[PauliMap],
    name: str = "OBS",
) -> None:
    """Declare the product of *paulis* to be an observable and resolve it into the circuit.

    Each Pauli product is looked up among the compiler's open stabilizer flows and their
    measurement records are combined into a single ``OBSERVABLE_INCLUDE`` instruction under
    the observable index that *name* maps to. All flows pass through unchanged.

    Args:
        compiler: The chunk compiler with open flows from preceding operations.
        paulis: The stabilizer Pauli products whose joint parity forms the observable, e.g.
            from :meth:`~iqm.qecs.codes.SurfaceCodeStability.get_stability_observable`.
        name: Observable name. Determines the observable index via the compiler's ``o2i``.
            Only matters when more than one observable is tracked.

    Raises:
        ValueError: If a product has no matching open flow, or no measurements have been
            recorded for the products yet.

    """
    measurement_indices: set[int] = set()
    for pauli in paulis:
        flow = compiler.open_flows.get(pauli)
        if flow is None or flow == "discard":
            raise ValueError(
                f"{pauli} has no matching open stabilizer flow. Make sure to measure it before tracking the observable."
            )
        measurement_indices ^= set(flow.measurement_indices)

    if not measurement_indices:
        raise ValueError(
            "No measurements available for selected stabilizer product. "
            "Make sure to measure them before tracking the observable."
        )

    obs_index = compiler.o2i.setdefault(name, len(compiler.o2i))
    rec_targets = [stim.target_rec(m - compiler.num_measurements) for m in sorted(measurement_indices)]
    compiler.circuit.append("OBSERVABLE_INCLUDE", rec_targets, obs_index)
