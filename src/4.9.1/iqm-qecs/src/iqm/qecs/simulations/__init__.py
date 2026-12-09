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

"""Classes and utilities for performing simulations of QEC experiments."""

from iqm.qecs.simulations.base import Simulation
from iqm.qecs.simulations.constants import (
    DEFAULT_ERROR_RATES,
    DISTANCE,
    NOISE_MODEL,
    PHYSICAL_ERROR,
)
from iqm.qecs.simulations.error_budget import ErrorBudget, ErrorBudgetData
from iqm.qecs.simulations.lambda_simulation import LambdaSimulation, LambdaSimulationData
from iqm.qecs.simulations.memory import (
    MemorySimulation,
    MemorySimulationData,
    MemorySimulationOptions,
)
from iqm.qecs.simulations.noise_scale_scan import (
    DEFAULT_SCALES,
    NoiseScaleScan,
    NoiseScaleScanData,
)

__all__ = [
    "Simulation",
    "MemorySimulation",
    "MemorySimulationData",
    "MemorySimulationOptions",
    "ErrorBudget",
    "ErrorBudgetData",
    "LambdaSimulation",
    "LambdaSimulationData",
    "NoiseScaleScan",
    "NoiseScaleScanData",
    "DEFAULT_SCALES",
    "DEFAULT_ERROR_RATES",
    "DISTANCE",
    "NOISE_MODEL",
    "PHYSICAL_ERROR",
]
