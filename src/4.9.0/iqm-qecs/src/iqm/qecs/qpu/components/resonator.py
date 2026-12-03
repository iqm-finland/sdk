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

"""The computational resonators of a QPU."""

from typing import Annotated, ClassVar, TypeAlias

from pydantic import AfterValidator

from iqm.qecs.qpu.components.component_base import _ComponentBase


class Resonator(_ComponentBase):
    """A computational resonator inside a QPU, named ``COMPRX`` at physical index -X where X is a positive integer."""

    _prefix: ClassVar[str] = "COMPR"

    @property
    def physical_index(self) -> int:
        """Negated :attr:`component_index`, so that ``COMPR3`` is physical index -3."""
        return -self.component_index

    @staticmethod
    def _component_index_of(physical_index: int) -> int:
        """Negated *physical_index*, so that the resonator at physical index `-3` corresponds to "COMPR3"."""
        return -physical_index


ResonatorCollection: TypeAlias = Annotated[tuple[Resonator, ...], AfterValidator(Resonator._sort_by_physical_index)]
"""Computational resonators on a QPU, sorted by physical index."""
