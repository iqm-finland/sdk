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

"""Key-value pair data structures for QPU metrics.

The keys are either a collection of qubits or a collection of qubit pairs. A pair is sorted, so that
either order of two qubits names one key.
"""

from iqm.qecs.qpu.mappings.component_mapping import ComponentMapping
from iqm.qecs.qpu.mappings.component_pair_mapping import ComponentPairMapping
from iqm.qecs.qpu.mappings.qpu_mapping import QPUMappingKey

__all__ = [
    "ComponentMapping",
    "ComponentPairMapping",
    "QPUMappingKey",
]
