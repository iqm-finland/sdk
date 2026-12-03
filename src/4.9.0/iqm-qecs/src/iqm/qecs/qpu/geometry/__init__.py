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

"""QPU abstractions used to instantiate QPUs with provided geometry."""

from iqm.qecs.qpu.geometry.constellation import ConstellationQPU
from iqm.qecs.qpu.geometry.full import FullQPU
from iqm.qecs.qpu.geometry.lattice import LatticeQPU
from iqm.qecs.qpu.geometry.star import StarQPU

__all__ = [
    "LatticeQPU",
    "FullQPU",
    "StarQPU",
    "ConstellationQPU",
]
