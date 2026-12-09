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

"""Registry resolving a logical operation on a given code to its implementation."""

from __future__ import annotations

from iqm.qecs.core.code_primitives import CodePrimitive
from iqm.qecs.enums import LogicalOpSymbol


class LogicalOpTable:
    """Registry mapping ``(code_type, symbol)`` pairs to :class:`CodePrimitive` instances."""

    def __init__(self) -> None:
        self._table: dict[tuple[type, LogicalOpSymbol], CodePrimitive] = {}

    def register(self, code_type: type, symbol: LogicalOpSymbol, primitive: CodePrimitive) -> None:
        """Register a primitive for a given code type and symbol.

        Args:
            code_type: The class of the stabilizer code (e.g. ``SurfaceCode``).
            symbol: Operation name (e.g. ``"init"``, ``"cycle"``, ``"measure"``).
            primitive: The :class:`CodePrimitive` that implements the operation.

        """
        self._table[(code_type, symbol)] = primitive

    def lookup(self, code_type: type, symbol: LogicalOpSymbol) -> CodePrimitive:
        """Look up the primitive for a code type and symbol.

        Args:
            code_type: The class of the stabilizer code.
            symbol: Operation name.

        Returns:
            The registered :class:`CodePrimitive`.

        Raises:
            KeyError: If no primitive is registered for the code type and symbol.

        """
        key = (code_type, symbol)
        if key not in self._table:
            raise KeyError(f"No primitive registered for ({code_type.__name__!r}, {symbol!r}).")
        return self._table[key]

    def symbols_for(self, code_type: type) -> list[LogicalOpSymbol]:
        """Return a list of all registered logical operation symbols for a given code.

        Args:
            code_type: The class of the stabilizer code (e.g. ``SurfaceCode``).

        Returns:
            A sorted list of logical operation symbol names.

        """
        return sorted(sym for ct, sym in self._table if ct is code_type)

    def registered_code_types(self) -> set[type]:
        """Return all code types that have at least one registered symbol."""
        return {ct for ct, _ in self._table}

    def __repr__(self) -> str:
        """Returns a multi-line string showing code types, symbols, and their primitive classes."""
        lines = ["LogicalOpTable({"]
        for code_type in sorted(self.registered_code_types(), key=lambda ct: ct.__name__):
            lines.append(f"  {code_type.__name__}: {{")
            for sym in self.symbols_for(code_type):
                prim_name = self._table[(code_type, sym)].__class__.__name__
                lines.append(f"    {sym!r}: {prim_name},")
            lines.append("  },")
        lines.append("})")
        return "\n".join(lines)
