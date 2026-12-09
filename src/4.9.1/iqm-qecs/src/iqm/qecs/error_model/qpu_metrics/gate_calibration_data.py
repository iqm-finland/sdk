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

"""Gate calibration data of a station hosting a QPU. The QPU can be a real backend or an IQM fake backend."""

from typing import Self

from pydantic import Field

from exa.common.data import SettingNode
from exa.common.qcm_data import ChipTopology
from iqm.qecs.error_model.qpu_metrics.qpu_metrics import QPUMetrics
from iqm.qecs.error_model.qpu_metrics.settings_loaders.gate_calibration_data_loader import GateCalibrationDataLoader
from iqm.qecs.qpu import QPU
from iqm.qecs.qpu.mappings import ComponentMapping, ComponentPairMapping

MOCK_GATE_CALIBRATION_DATA: dict[str, float] = {
    "measure_duration": 600e-9,
    "prx_duration": 12e-9,
    "cz_duration": 40e-9,
    "reset_duration": 500e-9,
}


class GateCalibrationDataModel(QPUMetrics):
    """Data model for the collection of (locus -> calibration value) mappings describing the gate calibration data of
    either a station hosting a QPU or a mocked QPU.
    """

    prx_duration: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Duration of a PRX gate (in seconds)."""
    measure_duration: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Duration of a measurement (in seconds)."""
    cz_duration: ComponentPairMapping[float] = Field(default_factory=ComponentPairMapping[float])
    """Duration of a CZ gate (in seconds)."""
    move_duration: ComponentPairMapping[float] = Field(default_factory=ComponentPairMapping[float])
    """Duration of a MOVE gate (in seconds)."""
    reset_duration: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Duration of a reset (in seconds)."""


class GateCalibrationData(GateCalibrationDataModel):
    """Collection of (locus -> calibration value) mappings describing the gate calibration data of either a station
    hosting a QPU or a mocked QPU.
    """

    @classmethod
    def from_mock(cls, layout_qpu: QPU) -> Self:
        """Build gate calibration data with (fixed) mocked values covering every component of a QPU.

        Args:
            layout_qpu: QPU restricted to the subset of components that a circuit acts on to build the gate calibration
                data for.

        Returns:
            The corresponding GateCalibrationData instance.

        """
        qubits, pairs = cls._keys(layout_qpu=layout_qpu)

        return cls(
            qpu=layout_qpu,
            measure_duration=dict.fromkeys(qubits, MOCK_GATE_CALIBRATION_DATA["measure_duration"]),
            prx_duration=dict.fromkeys(qubits, MOCK_GATE_CALIBRATION_DATA["prx_duration"]),
            cz_duration=dict.fromkeys(pairs, MOCK_GATE_CALIBRATION_DATA["cz_duration"]),
            reset_duration=dict.fromkeys(qubits, MOCK_GATE_CALIBRATION_DATA["reset_duration"]),
        )

    @classmethod
    def from_settings(cls, layout_qpu: QPU, settings: SettingNode, chip_topology: ChipTopology) -> Self:
        """Build the gate calibration data of a station hosting a QPU from an EXA settings tree.

        Args:
            layout_qpu: QPU restricted to the subset of components that a circuit acts on.
            settings: EXA settings tree containing the calibration values.
            chip_topology: Topology of the chip implementing the QPU.

        Returns:
            The gate calibration data object holding the metrics extracted from the EXA settings tree.

        Raises:
            ValidationError: The chip topology has no coupler, or more than one, joining a pair
                the QPU has a coupler for.

        """
        loader = GateCalibrationDataLoader(qpu=layout_qpu, chip_topology=chip_topology)

        return cls.model_validate({"qpu": layout_qpu, **loader.load_metrics(settings)})
