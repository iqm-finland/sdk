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

"""A key-value pair data structure, where the keys are all the (sorted) pairs of components of the QPU
corresponding to a two-component locus.

A pair is the one key form pydantic cannot read or write on its own: a component reads from its own
name or index and dumps back to its name, but the two names of a pair have to be joined into the one
label a calibration source writes, ``"QB4-QB10"``, for the pair to survive a JSON round trip.
"""

from typing import Annotated, Any, TypeAlias

from pydantic import BeforeValidator, PlainSerializer

from iqm.qecs.qpu.base import QPU
from iqm.qecs.qpu.components import Component
from iqm.qecs.qpu.components.coupler import ComponentPair
from iqm.qecs.qpu.mappings.qpu_mapping import Value, _QpuMapping

PAIR_LABEL_SEPARATOR = "-"
"""Separator joining the two component names in the string form of a pair, e.g. ``"QB4-QB10"``."""


def _read_pair_label(key: Any) -> Any:
    """Read the two components a label names, leaving every other form of a pair to pydantic.

    Args:
        key: The two component names joined by :data:`PAIR_LABEL_SEPARATOR` (``"QB4-QB10"``), or the
            pair written any way pydantic reads one.

    Returns:
        The two names that label holds, or *key* untouched when it is no label.

    Raises:
        ValueError: The label names anything other than two components.

    """
    if not isinstance(key, str):
        return key
    if len(names := key.split(PAIR_LABEL_SEPARATOR)) != 2:
        raise ValueError(f"A two-qubit key names two components, got {key!r}.")

    return names


def _serialize_tqb(pair: tuple[Component, Component]) -> str:
    """Serialize a pair of components as their two names, joined the way a coupler is named."""
    return PAIR_LABEL_SEPARATOR.join(component.name for component in pair)


ComponentPairKey: TypeAlias = Annotated[
    ComponentPair,
    BeforeValidator(_read_pair_label),
    PlainSerializer(_serialize_tqb),
]
"""The pair of components (either qubits or resonators) sorted by physical index."""


class ComponentPairMapping(_QpuMapping[ComponentPairKey, Value]):
    """Key-value pair data structure holding a value of a given type for each key, representing a pair of components.

    A key is sorted by physical index, so either order of the same two qubits reaches one value::

        values[("QB4", "QB10")] == values[(9, 3)] == values["QB4-QB10"]

    """

    @staticmethod
    def _qpu_keys(qpu: QPU) -> tuple[tuple[Component, Component], ...]:
        """Return the pair of components each coupler of the QPU joins, sorted by physical index."""
        return tuple(coupler.components for coupler in qpu.couplers)
