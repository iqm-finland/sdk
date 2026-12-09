# Copyright 2024 IQM Quantum Computers Oyj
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

"""Base class for sweep options."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

from exa.common.control.sweep.sweep_values import SweepValues


@dataclass(frozen=True)
class SweepOptions(ABC):
    """Base immutable class for sweep options."""

    @property
    @abstractmethod
    def data(self) -> SweepValues:
        """List of values for :attr:`parameter`"""
