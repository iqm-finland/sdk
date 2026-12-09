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

"""Default logical operation table for known QEC codes.

Provides pre-built :class:`LogicalOpTable` instance so that users do
not have to manually register every primitive.
"""

from collections.abc import Callable

from iqm.qecs.codes.repetition_code import RepetitionCode
from iqm.qecs.codes.surface_code import SurfaceCode, SurfaceCodeStability
from iqm.qecs.codes.surface_code_primitives import (
    SurfaceCodeCyclePrimitive,
    SurfaceCodeInitPrimitive,
    SurfaceCodeMeasurePrimitive,
)
from iqm.qecs.core.code_primitives import (
    CodePrimitive,
    CyclePrimitive,
    TransversalInitPrimitive,
    TransversalMeasurePrimitive,
)
from iqm.qecs.core.logical_op_table import LogicalOpTable
from iqm.qecs.enums import LogicalOpSymbol

DEFAULT_LOGICAL_OPS: dict[type, dict[LogicalOpSymbol, Callable[[], CodePrimitive]]] = {
    SurfaceCode: {
        LogicalOpSymbol.INIT: SurfaceCodeInitPrimitive,
        LogicalOpSymbol.CYCLE: SurfaceCodeCyclePrimitive,
        LogicalOpSymbol.MEASURE: SurfaceCodeMeasurePrimitive,
    },
    SurfaceCodeStability: {
        LogicalOpSymbol.INIT: SurfaceCodeInitPrimitive,
        LogicalOpSymbol.CYCLE: SurfaceCodeCyclePrimitive,
        LogicalOpSymbol.MEASURE: SurfaceCodeMeasurePrimitive,
    },
    RepetitionCode: {
        LogicalOpSymbol.INIT: TransversalInitPrimitive,
        LogicalOpSymbol.CYCLE: CyclePrimitive,
        LogicalOpSymbol.MEASURE: TransversalMeasurePrimitive,
    },
}
"""For each stabilizer code class, maps operation symbols to their default
:class:`CodePrimitive` classes or factory callables.

The first entry for each code type is considered the canonical set. Packages defining further codes
add their entries here.
"""


def default_logical_op_table() -> LogicalOpTable:
    """Build an :class:`LogicalOpTable` pre-populated with default primitives for all known codes.

    Returns:
        A fully populated :class:`LogicalOpTable`.

    """
    table = LogicalOpTable()
    for code_type, ops in DEFAULT_LOGICAL_OPS.items():
        for symbol, factory in ops.items():
            table.register(code_type, symbol, factory())
    return table
