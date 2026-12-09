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

"""Calibration of a station hosting a QPU, gathering its quality metrics and its gate calibration data."""

from typing import Self

from exa.common.data import SettingNode
from exa.common.qcm_data import ChipTopology
from iqm.qecs.error_model.qpu_metrics.gate_calibration_data import GateCalibrationData, GateCalibrationDataModel
from iqm.qecs.error_model.qpu_metrics.quality_metrics import QualityMetrics, QualityMetricsDataModel
from iqm.qecs.qpu import QPU


class CalibrationDataModel(GateCalibrationDataModel, QualityMetricsDataModel):
    """Data model for the collection of (locus -> calibration value) mappings holding both the quality metrics and the
    gate calibration data of a station hosting a QPU or a mock QPU.
    """


class Calibration(CalibrationDataModel):
    """Collection of (locus -> calibration value) mappings holding both the quality metrics and the gate calibration
    data of a station hosting a QPU or a mock QPU.
    """

    @classmethod
    def from_settings(cls, layout_qpu: QPU, settings: SettingNode, chip_topology: ChipTopology) -> Self:
        """Build the calibration of a station hosting a QPU from an EXA settings tree.

        Args:
            layout_qpu: The layout QPU determining with which settings to build the calibration.
            settings: EXA settings tree containing the calibration values.
            chip_topology: Topology of the chip implementing the QPU.

        Returns:
            The calibration object holding the quality metrics and the gate calibration data extracted from the EXA
            settings tree.

        Raises:
            ValidationError: The chip topology has no coupler, or more than one, joining a pair
                the QPU has a coupler for.

        """
        gate_calibration_data = GateCalibrationData.from_settings(
            layout_qpu=layout_qpu, settings=settings, chip_topology=chip_topology
        )
        quality_metrics = QualityMetrics.from_settings(
            layout_qpu=layout_qpu, settings=settings, chip_topology=chip_topology
        )

        return cls(qpu=layout_qpu, **dict(gate_calibration_data), **dict(quality_metrics))
