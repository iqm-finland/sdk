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

"""The physical qubits of a QPU."""

from typing import Annotated, ClassVar, TypeAlias

from pydantic import AfterValidator

from iqm.qecs.qpu.components.component_base import _ComponentBase


class Qubit(_ComponentBase):
    """A qubit inside a QPU, named ``QBX`` at physical index `X-1`, where X is a positive integer."""

    _prefix: ClassVar[str] = "QB"

    @property
    def physical_index(self) -> int:
        """0-indexed qubit index, one less than :attr:`component_index`, so that ``QB7`` is 6."""
        return self.component_index - 1

    @staticmethod
    def _component_index_of(physical_index: int) -> int:
        """One more than *physical_index*, inverting :attr:`physical_index`."""
        return physical_index + 1


QubitCollection: TypeAlias = Annotated[tuple[Qubit, ...], AfterValidator(Qubit._sort_by_physical_index)]
"""Qubits on a QPU, sorted by physical index."""
