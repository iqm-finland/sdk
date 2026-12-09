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

"""A key-value pair data structure, where the keys are the QPU's components."""

from iqm.qecs.qpu.base import QPU
from iqm.qecs.qpu.components import Component
from iqm.qecs.qpu.mappings.qpu_mapping import Value, _QpuMapping


class ComponentMapping(_QpuMapping[Component, Value]):
    """Key-value pair data structure holding a value of a given type for each key, representing a component.

    A key is written as the qubit itself, its name, or its physical index, so one value is
    reachable three ways::

        values[Qubit(name="QB7")] == values["QB7"] == values[6]

    """

    @staticmethod
    def _qpu_keys(qpu: QPU) -> tuple[Component, ...]:
        """Return every component of the QPU, qubits first and then computational resonators."""
        return (*qpu.qubits, *qpu.computational_resonators)
