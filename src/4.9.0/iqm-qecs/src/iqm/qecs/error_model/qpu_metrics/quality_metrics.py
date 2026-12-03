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

"""Quality metrics of a station hosting a QPU, containing measurements related to the station's performance. The QPU can
be a real backend or an IQM fake backend.
"""

from typing import Self

from pydantic import Field

from exa.common.data import SettingNode
from exa.common.qcm_data import ChipTopology
from iqm.qecs.error_model.qpu_metrics.qpu_metrics import QPUMetrics
from iqm.qecs.error_model.qpu_metrics.settings_loaders.quality_metrics_loader import QualityMetricsLoader
from iqm.qecs.qpu import QPU
from iqm.qecs.qpu.mappings import ComponentMapping, ComponentPairMapping

MOCK_QUALITY_METRICS: dict[str, float] = {
    "t1_time": 40e-6,
    "t2_time": 10e-6,
    "t2_echo_time": 30e-6,
    "e_error": 0.05,
    "g_error": 0.01,
    "prx_gate_fidelity": 0.999,
    "cz_gate_fidelity": 0.99,
    "reset_gate_fidelity": 0.95,
}


class QualityMetricsDataModel(QPUMetrics):
    """Data model for the collection of (locus -> quality metric) mappings describing quality metrics about a QPU's
    performance.
    """

    t1_time: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """T1 relaxation time (in seconds)."""
    t2_time: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """T2 dephasing time (in seconds)."""
    t2_echo_time: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """T2-echo time (in seconds)."""

    e_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability of measuring an excited qubit in the ground state."""
    g_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability of measuring a qubit prepared in the ground state in the excited state."""
    e_error_final: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Excited-state assignment error of a terminal measurement."""
    g_error_final: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Ground-state assignment error of a terminal measurement."""
    qndness_g_state: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability measuring a ground-state qubit leaves it in that state. Loaded from a settings tree, it holds the
    state-averaged QNDness, so it equals :attr:`qndness_e_state`."""
    qndness_e_state: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability measuring an excited qubit leaves it in that state. Loaded from a settings tree, it holds the
    state-averaged QNDness, so it equals :attr:`qndness_g_state`."""
    init_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability that a qubit is not in the ground state at the beginning of a circuit."""

    prx_gate_fidelity: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """PRX gate fidelity."""
    cz_gate_fidelity: ComponentPairMapping[float] = Field(default_factory=ComponentPairMapping[float])
    """CZ gate fidelity."""
    move_gate_fidelity: ComponentPairMapping[float] = Field(default_factory=ComponentPairMapping[float])
    """MOVE gate fidelity."""
    reset_gate_fidelity: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Reset gate fidelity."""


class QualityMetrics(QualityMetricsDataModel):
    """Collection of (locus -> quality metric) mappings describing quality metrics about a QPU's performance."""

    @classmethod
    def from_mock(cls, layout_qpu: QPU) -> Self:
        """Build quality metrics with (fixed) mocked values covering every component of a QPU.

        Args:
            layout_qpu: QPU restricted to the subset of components that a circuit acts on to generate mock quality
                metrics data for.

        Returns:
            The corresponding QualityMetrics instance.

        """
        qubits, pairs = cls._keys(layout_qpu=layout_qpu)

        return cls(
            qpu=layout_qpu,
            t1_time=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["t1_time"]),
            t2_time=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["t2_time"]),
            t2_echo_time=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["t2_echo_time"]),
            e_error=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["e_error"]),
            g_error=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["g_error"]),
            prx_gate_fidelity=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["prx_gate_fidelity"]),
            cz_gate_fidelity=dict.fromkeys(pairs, MOCK_QUALITY_METRICS["cz_gate_fidelity"]),
            reset_gate_fidelity=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["reset_gate_fidelity"]),
        )

    @classmethod
    def from_settings(cls, layout_qpu: QPU, settings: SettingNode, chip_topology: ChipTopology) -> Self:
        """Build the quality metrics of a station hosting a QPU from an EXA settings tree.

        Args:
            layout_qpu: The layout QPU determining with which settings to build the quality metrics.
            settings: EXA settings tree containing the quality metric values.
            chip_topology: Topology of the chip implementing the QPU.

        Returns:
            The quality metrics object holding the values extracted from the EXA settings tree.

        Raises:
            ValidationError: The chip topology has no coupler, or more than one, joining a pair
                the QPU has a coupler for.

        """
        loader = QualityMetricsLoader(qpu=layout_qpu, chip_topology=chip_topology)

        return cls.model_validate({"qpu": layout_qpu, **loader.load_metrics(settings)})
