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

"""Pre-defined QPU geometries compatible with IQM."""

from iqm.qecs.qpu.topologies.crystal_20 import crystal_20_qpu
from iqm.qecs.qpu.topologies.crystal_54 import crystal_54_qpu
from iqm.qecs.qpu.topologies.star_24 import star_24_qpu

__all__ = [
    "crystal_20_qpu",
    "crystal_54_qpu",
    "star_24_qpu",
]
