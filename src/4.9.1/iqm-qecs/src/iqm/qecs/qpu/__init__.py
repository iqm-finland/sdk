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

"""QPU logic describing the position and relationships between the qubits."""

from iqm.qecs.qpu.base import QPU, QPUPosition
from iqm.qecs.qpu.circuit_layout import CircuitLayout
from iqm.qecs.qpu.components import (
    Component,
    Coupler,
    CouplerCollection,
    Qubit,
    QubitCollection,
    Resonator,
    ResonatorCollection,
)
from iqm.qecs.qpu.geometry import ConstellationQPU, FullQPU, LatticeQPU, StarQPU
from iqm.qecs.qpu.topologies import crystal_20_qpu, crystal_54_qpu, star_24_qpu

__all__ = [
    "CircuitLayout",
    "LatticeQPU",
    "FullQPU",
    "Resonator",
    "ResonatorCollection",
    "Component",
    "ConstellationQPU",
    "Coupler",
    "CouplerCollection",
    "QPU",
    "QPUPosition",
    "Qubit",
    "QubitCollection",
    "StarQPU",
    "crystal_20_qpu",
    "crystal_54_qpu",
    "star_24_qpu",
]
