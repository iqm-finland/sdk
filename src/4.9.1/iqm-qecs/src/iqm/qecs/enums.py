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

"""Named enumerations for logical operations, logical states, and Surface Code stabilizer types,
plus the per-logical-qubit product types built on top of :class:`LogicalState`.
"""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
import re
from typing import Literal, cast


class LogicalOpSymbol(StrEnum):
    """Allowed values for the symbols representing logical operations."""

    INIT = "init"
    """Initialize the logical qubit in a chosen state."""

    CYCLE = "cycle"
    """Perform one round of stabilizer measurements."""

    MEASURE = "measure"
    """Measure the logical qubit state destructively."""

    TRACK_OBSERVABLE = "track_observable"
    """Declares a product of stabilizers to be an observable the compiler tracks from here on."""


PauliBasis = Literal["X", "Y", "Z"]
"""One of the three single-qubit Pauli bases a logical observable can be tracked in."""


class LogicalState(StrEnum):
    """Logical qubit state for initialization or measurement.

    The six states correspond to the eigenstates of the Pauli operators.
    """

    ZERO = "0"
    r"""Z-basis eigenstate :math:`|0\rangle`."""

    ONE = "1"
    r"""Z-basis eigenstate :math:`|1\rangle`."""

    PLUS = "+"
    r"""X-basis eigenstate :math:`|+\rangle = (|0\rangle + |1\rangle)/\sqrt{2}`."""

    MINUS = "-"
    r"""X-basis eigenstate :math:`|-\rangle = (|0\rangle - |1\rangle)/\sqrt{2}`."""

    PLUS_I = "+i"
    r"""Y-basis eigenstate :math:`|i\rangle = (|0\rangle + i|1\rangle)/\sqrt{2}`."""

    MINUS_I = "-i"
    r"""Y-basis eigenstate :math:`|-i\rangle = (|0\rangle - i|1\rangle)/\sqrt{2}`."""

    @property
    def basis(self) -> PauliBasis:
        """The Pauli basis associated with this logical state."""
        if self in (LogicalState.ZERO, LogicalState.ONE):
            return "Z"
        if self in (LogicalState.PLUS, LogicalState.MINUS):
            return "X"
        return "Y"


_STATE_TOKEN = re.compile(r"[+-]i|[01+-]")
"""Matches one :class:`LogicalState` value. The Y states are two characters long, so the
two-character alternative must come first for the match to be greedy."""


class LogicalProductBasis(tuple[PauliBasis, ...]):
    """The Pauli basis tracked for each logical qubit of a code, one letter per qubit.

    Instances built by :meth:`parse` are always as long as the code has logical qubits, so
    ``basis[i]`` is the basis of logical qubit ``i``. A code encoding no logical qubit at all
    (e.g. :class:`~iqm.qecs.codes.SurfaceCodeStability`) has nothing to broadcast to, and is
    represented by the single letter it was given.
    """

    @classmethod
    def parse(cls, basis: PauliBasis | str | Iterable[PauliBasis], num_logicals: int) -> LogicalProductBasis:
        """Build one basis per logical qubit, broadcasting a single shared basis.

        Args:
            basis: A single Pauli letter shared by every logical qubit or Pauli letter per qubit.
            num_logicals: Number of logical qubits the code encodes.

        Returns:
            The basis of every logical qubit, in the order of the code's logicals.

        Raises:
            ValueError: If *basis* is empty, holds a letter other than X, Y or Z, or its length is
                neither one nor *num_logicals*.

        """
        given = tuple(basis)
        if not given:
            raise ValueError("A basis must name at least one Pauli letter.")
        if any(letter not in ("X", "Y", "Z") for letter in given):
            raise ValueError(f"Basis {''.join(given)!r} may only hold the Pauli letters 'X', 'Y' and 'Z'.")
        letters = cast(tuple[PauliBasis, ...], given)
        if len(letters) == 1:
            return cls(letters * num_logicals if num_logicals else letters)
        if len(letters) != num_logicals:
            raise ValueError(
                f"Basis {''.join(letters)!r} covers {len(letters)} logical qubits, but the code encodes "
                f"{num_logicals}. Give a single Pauli letter or one per logical qubit."
            )
        return cls(letters)

    def as_single(self) -> PauliBasis:
        """Narrow to the Pauli basis shared by every logical qubit.

        Returns:
            The basis every logical qubit is tracked in.

        """
        shared = set(self)
        if len(shared) != 1:
            raise ValueError(f"Expected a single Pauli basis shared by every logical qubit, got {self!s}.")
        return self[0]

    def __str__(self) -> str:
        return "".join(self)


class LogicalProductState(tuple[LogicalState, ...]):
    """A product state over the logical qubits of a code, one :class:`LogicalState` each."""

    @classmethod
    def parse(
        cls,
        state: LogicalState | str | Iterable[LogicalState],
        num_logicals: int | None = None,
    ) -> LogicalProductState:
        """Build a product state from a state string, a single state, or a sequence of states.

        Args:
            state: A string with one state per logical qubit (e.g. ``"0+"`` or ``"0+i"``), a
                single :class:`LogicalState`, an existing :class:`LogicalProductState`, or any
                other iterable of :class:`LogicalState`.
            num_logicals: Number of logical qubits the code encodes. When given, a single state
                is broadcast to every logical qubit and any other length is rejected, mirroring
                :meth:`LogicalProductBasis.parse`. When ``None`` the states are taken as they
                come, which is what callers that have no code at hand want.

        Returns:
            The parsed product state.

        Raises:
            ValueError: If *state* is not a valid product state, is empty, or, with *num_logicals*
                given, its length is neither one nor *num_logicals*.

        """
        if isinstance(state, str):
            tokens = _STATE_TOKEN.findall(state)
            if not tokens or "".join(tokens) != state:
                raise ValueError(f"{state!r} is not a valid product state.")
            states = tuple(LogicalState(token) for token in tokens)
        else:
            states = tuple(LogicalState(single) for single in state)
        if not states:
            raise ValueError("A product state must name at least one logical state.")
        if num_logicals is None:
            return cls(states)
        if len(states) == 1:
            return cls(states * num_logicals if num_logicals else states)
        if len(states) != num_logicals:
            raise ValueError(
                f"State {''.join(states)!r} covers {len(states)} logical qubits, but the code encodes "
                f"{num_logicals}. Give a single state or one per logical qubit."
            )
        return cls(states)

    @property
    def bases(self) -> LogicalProductBasis:
        """The Pauli basis of each logical qubit, in the order of the states."""
        return LogicalProductBasis(single.basis for single in self)

    def resolve_basis(self, basis: LogicalProductBasis | str | None = None) -> LogicalProductBasis:
        """The basis to track this state in, defaulting to and validated against the state itself.

        Args:
            basis: Pauli basis to track logical observables in, either a single letter shared
                by every logical qubit or one letter per logical qubit. When ``None`` the
                basis this state implies is used, so ``"0+"`` gives ``"ZX"``.

        Returns:
            The basis of every logical qubit this state covers.

        Raises:
            ValueError: If *basis* cannot be parsed or differs from the basis this state implies.

        """
        implied = self.bases
        if basis is None:
            return implied
        requested = LogicalProductBasis.parse(basis, len(self))
        if requested != implied:
            raise ValueError(f"State {self!s} implies bases {implied!s}, but basis {requested!s} was given.")
        return requested

    def as_single(self) -> LogicalState:
        """Narrow to the logical state shared by every logical qubit.

        Returns:
            The state every logical qubit is prepared in.

        """
        if len(set(self)) != 1:
            raise ValueError(f"Expected a single logical state shared by every logical qubit, got {self!s}.")
        return self[0]

    def __str__(self) -> str:
        return "".join(self)


class BoundaryRole(StrEnum):
    """Which end of a tagged region a boundary TICK marks."""

    START = "start"
    """Marks the TICK inserted immediately before the first instruction of a tagged region."""

    END = "end"
    """Marks the TICK inserted immediately after the last instruction of a tagged region."""


class SurfaceStabilizerType(StrEnum):
    """Allowed values for the surface-code stabilizer type."""

    CSS = "CSS"
    """Standard surface code circuit with ZZZZ and XXXX stabilizers."""

    ZXXZ = "ZXXZ"
    """Symmetric surface code where every stabilizer is ZXXZ."""

    XZZX = "XZZX"
    """Another symmetric surface code where every stabilizer is XZZX."""
