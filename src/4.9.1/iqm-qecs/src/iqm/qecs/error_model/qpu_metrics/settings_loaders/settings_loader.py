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

"""Base loader class extracting QPU metrics from an EXA settings tree."""

from abc import ABC, abstractmethod
from functools import cached_property
from typing import TypeAlias

from pydantic import BaseModel, ConfigDict, PrivateAttr

from exa.common.data import Setting, SettingNode, SettingValue
from exa.common.errors import NotFoundError, ValidationError
from exa.common.qcm_data import ChipTopology
from iqm.qecs.qpu import QPU

SerializedLocusKey: TypeAlias = str | tuple[str, ...]
"""A serialized locus used as a key for QPU mappings:
- Single component: the name of the single component a value was measured on, ``"QB1"``.
- Two components: the names of the two components a coupler joins, ``("QB1", "QB2")``.
"""


class SettingsLoader(BaseModel, ABC):
    """Loads QPU metrics (either from a station hosting a QPU or mocked metrics) from an EXA settings tree based on a
    QPU and its chip topology.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    qpu: QPU
    """The QPU used to produce the metrics."""
    chip_topology: ChipTopology
    """Topology of the chip implementing the QPU."""

    _settings: SettingNode = PrivateAttr()
    """The EXA settings tree currently being read, assigned by :meth:`load_metrics`."""

    @abstractmethod
    def load_metrics(self, settings: SettingNode) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Load the metrics of a QPU from an EXA settings tree, indexed the way the metric models index them."""

    @staticmethod
    def _node_value(node: SettingNode, *path: str) -> SettingValue:
        """Return the value at the given path below a settings node. If the path is invalid, it returns ``None``."""
        try:
            setting: SettingNode | Setting = node[".".join(path)]
            return setting.value
        except (NotFoundError, ValidationError):
            return None

    def _value(self, *path: str) -> SettingValue:
        """Return the value at the given path. If the path is invalid, returns ``None``."""
        return self._node_value(self._settings, *path)

    def _gate_node_value(self, gate: str, locus: SerializedLocusKey, *path: str) -> SettingValue:
        """Return a value from the calibration locus of a gate. If the path is invalid, it returns ``None``."""
        try:
            node = self._settings.get_gate_node_for_locus(gate, locus)
        except NotFoundError:
            return None

        return self._node_value(node, *path)

    def _gate_property_value(self, gate: str, locus: SerializedLocusKey, *path: str) -> SettingValue:
        """Return the value of a property of a gate at a locus. If the path is invalid, it returns ``None``."""
        try:
            node = self._settings.get_gate_properties_for_locus(gate, locus)
        except NotFoundError:
            return None

        return self._node_value(node, *path)

    @cached_property
    def _qubit_names(self) -> list[str]:
        """Names of all qubits of the QPU."""
        return [qubit.name for qubit in self.qpu.qubits]

    @cached_property
    def _component_names(self) -> list[str]:
        """Names of all components of the QPU (qubits & resonators), with qubits first, resonators second."""
        return [component.name for component in self.qpu.components]

    @cached_property
    def _coupler_names(self) -> dict[tuple[str, ...], str]:
        """Name of every coupler of the QPU as given by the chip topology.

        Returns:
            A dictionary associating each qubit pair connected by a coupler to that coupler's name.

        Raises:
            ValidationError: The chip topology has no coupler, or more than one, joining a pair
                the QPU has a coupler for.

        """
        return {
            (first.name, second.name): self.chip_topology.get_coupler_for(first.name, second.name)
            for first, second in (coupler.components for coupler in self.qpu.couplers)
        }

    def _has_gate(self, gate: str) -> bool:
        """Answers the question of whether the settings tree holds a node for a gate."""
        try:
            return gate in self._settings.gates.children
        except NotFoundError:
            return False

    def _move_locus(self, pair: tuple[str, ...]) -> tuple[str, ...]:
        """The order of a pair the settings tree holds MOVE properties for. If it holds them for neither order, the pair
        is returned reversed.
        """
        try:
            self._settings.get_gate_properties_for_locus("move", pair)
        except NotFoundError:
            return pair[::-1]

        return pair
