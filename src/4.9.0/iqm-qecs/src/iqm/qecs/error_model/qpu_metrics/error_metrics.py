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

"""Error metrics used to simulate a noise model."""

from collections.abc import Sequence
import logging
from typing import Self

from pydantic import Field

from exa.common.data import SettingNode
from exa.common.qcm_data import ChipTopology
from exa.core.plotting import QPUPlot
from iqm.qecs.error_model.physics import (
    get_depolarizing_error_parameters_cz,
    get_depolarizing_error_parameters_prx,
)
from iqm.qecs.error_model.qpu_metrics.calibration import Calibration
from iqm.qecs.error_model.qpu_metrics.gate_calibration_data import GateCalibrationData, GateCalibrationDataModel
from iqm.qecs.error_model.qpu_metrics.quality_metrics import MOCK_QUALITY_METRICS
from iqm.qecs.qpu import QPU, CircuitLayout, Component
from iqm.qecs.qpu.mappings import ComponentMapping, ComponentPairMapping
from iqm.station_control.interface.models import RunDefinition

logger = logging.getLogger(__name__)

MOCK_ERROR_METRICS: dict[str, float | tuple[float, float]] = {
    "e_error": 0.05,
    "g_error": 0.01,
    "init_error": 0.001,
    "prx_gate_error": 0.001,
    "cz_gate_error": 0.01,
    "qnd_error": (0.05, 0.05),
    "reset_error": 0.05,
}
"""Mock values used to parametrize an :class:`ErrorMetrics` instance via the :meth:`ErrorMetrics.from_mock` method.
"""


class ErrorMetricsDataModel(GateCalibrationDataModel):
    """Data model for the collection of (locus -> error metric) mappings describing the error rates used to simulate a
    noise model, along with the coherence times and gate calibration data (gate durations) those rates were derived
    with.
    """

    t1_time: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """T1 relaxation time (in seconds)."""
    t2_time: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """T2 dephasing time (in seconds)."""
    t2_echo_time: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """T2-echo time (in seconds)."""
    e_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability an excited qubit is read as being in the ground state."""
    g_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability a ground-state qubit is read as being excited."""
    e_error_final: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Excited-state assignment error of a terminal measurement."""
    g_error_final: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Ground-state assignment error of a terminal measurement."""
    qnd_error: ComponentMapping[tuple[float, float]] = Field(default_factory=ComponentMapping[tuple[float, float]])
    """Ground- and excited-state QND errors of a measurement, in that order."""
    qndness_g_state: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability measuring a ground-state qubit leaves it in that state."""
    qndness_e_state: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability measuring an excited qubit leaves it in that state."""
    init_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability a qubit is excited when it is initialized."""
    prx_gate_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Single-qubit depolarizing rate of a phased RX gate, on top of thermal relaxation during the gate."""
    cz_gate_error: ComponentPairMapping[float] = Field(default_factory=ComponentPairMapping[float])
    """Two-qubit depolarizing rate of a CZ gate, on top of thermal relaxation during the gate."""
    move_gate_error: ComponentPairMapping[float] = Field(default_factory=ComponentPairMapping[float])
    """Depolarizing rate of a MOVE gate, on top of thermal relaxation during the gate."""
    reset_error: ComponentMapping[float] = Field(default_factory=ComponentMapping[float])
    """Probability a reset fails to leave a qubit in the ground state."""


class ErrorMetrics(ErrorMetricsDataModel):
    """Collection of (locus -> error metric) mappings describing the error rates used to simulate a noise model, along
    with the coherence times and gate calibration data (gate durations) those rates were derived with.
    """

    @classmethod
    def from_mock(cls, layout_qpu: QPU) -> Self:
        """Build error metrics with (fixed) mocked values covering every component of a QPU.

        Args:
            layout_qpu: The layout QPU determining with which components to build the error metrics.

        Returns:
            The error metrics object holding those values.

        """
        qubits, pairs = cls._keys(layout_qpu=layout_qpu)
        durations = dict(GateCalibrationData.from_mock(layout_qpu=layout_qpu))

        return cls(
            qpu=layout_qpu,
            **durations,
            t1_time=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["t1_time"]),
            t2_time=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["t2_time"]),
            t2_echo_time=dict.fromkeys(qubits, MOCK_QUALITY_METRICS["t2_echo_time"]),
            e_error=dict.fromkeys(qubits, MOCK_ERROR_METRICS["e_error"]),
            g_error=dict.fromkeys(qubits, MOCK_ERROR_METRICS["g_error"]),
            init_error=dict.fromkeys(qubits, MOCK_ERROR_METRICS["init_error"]),
            prx_gate_error=dict.fromkeys(qubits, MOCK_ERROR_METRICS["prx_gate_error"]),
            cz_gate_error=dict.fromkeys(pairs, MOCK_ERROR_METRICS["cz_gate_error"]),
            qnd_error=dict.fromkeys(qubits, MOCK_ERROR_METRICS["qnd_error"]),
            reset_error=dict.fromkeys(qubits, MOCK_ERROR_METRICS["reset_error"]),
        )

    @classmethod
    def uniform(cls, probability: float, layout_qpu: QPU) -> Self:
        """Build error metrics giving every error the same probability on every component.

        The coherence times are left out, so a noise model built from these metrics adds no idling noise, which
        would not scale with ``probability``. ``init_error`` and ``move_gate_error`` are left out too, so they carry
        no error. The gate durations are the mocked ones.

        Args:
            probability: The error probability to be assigned to every metric.
            layout_qpu: The layout QPU determining with which components to build the error metrics.

        Returns:
            The corresponding ErrorMetrics instance.

        """
        qubits, pairs = cls._keys(layout_qpu=layout_qpu)
        durations = dict(GateCalibrationData.from_mock(layout_qpu=layout_qpu))

        return cls(
            qpu=layout_qpu,
            **durations,
            prx_gate_error=dict.fromkeys(qubits, probability),
            e_error=dict.fromkeys(qubits, probability),
            g_error=dict.fromkeys(qubits, probability),
            e_error_final=dict.fromkeys(qubits, probability),
            g_error_final=dict.fromkeys(qubits, probability),
            cz_gate_error=dict.fromkeys(pairs, probability),
            qnd_error=dict.fromkeys(qubits, (probability, probability)),
            reset_error=dict.fromkeys(qubits, probability),
        )

    @classmethod
    def from_settings(cls, layout: CircuitLayout, settings: SettingNode, chip_topology: ChipTopology) -> Self:
        """Build the error metrics of a station hosting a QPU (or a mocked QPU) from an EXA settings tree.

        Args:
            layout: Circuit layout in terms of qubit index, determining with which components to build the error
                metrics. An empty layout places no restriction, so every component of the chip is covered.
            settings: EXA settings tree containing the calibration values.
            chip_topology: Topology of the chip implementing the QPU.

        Returns:
            The error metrics derived from the calibration found in the EXA settings tree.

        Raises:
            ValidationError: The chip topology has no coupler, or more than one, joining a pair
                the QPU has a coupler for.
            ValueError: If a gate has a measured fidelity but a coherence time it depends on is missing, or a PRX or
                CZ gate lacks its duration. A MOVE gate with no measured duration is taken to last 0.0 s instead.

        """
        layout_qpu = QPU.from_circuit_layout(layout=layout, chip_topology=chip_topology)
        calibration = Calibration.from_settings(layout_qpu=layout_qpu, settings=settings, chip_topology=chip_topology)

        return cls.from_calibration(calibration=calibration)

    @classmethod
    def from_run_definition(
        cls,
        run_definition: RunDefinition,
        group: Sequence[str],
        chip_topology: ChipTopology | None = None,
    ) -> Self:
        """Build the error metrics of a run, for the qubits of one group and the couplers its circuits use.

        The calibration comes from the settings of the run, one for all its sweep spots, so a sweep over calibration
        settings is not reflected in the noise.

        Args:
            run_definition: Run definition of the run, carrying the settings and the compiled circuits.
            group: Physical qubits the circuits were executed on, in the order of the Stim qubit indices.
            chip_topology: Topology of the chip, which maps the qubit pairs of the circuits to their couplers. ``None``
                looks it up from the chip label of the run.

        Returns:
            The error metrics derived from the calibration in the settings of the run.

        """
        if chip_topology is None:
            chip_topology = QPUPlot(run_definition.sweep_definition.dut_label).chip_topology
        layout = CircuitLayout.from_component_names(component_names=group)
        return cls.from_settings(
            layout=layout, settings=run_definition.sweep_definition.settings, chip_topology=chip_topology
        )

    @classmethod
    def from_calibration(cls, calibration: Calibration) -> Self:
        """Calculate the error metrics from the quality metrics and gate calibration data of a calibration.

        The gate calibration data (gate durations) of the calibration is carried over as-is.

        A ``t2_time`` or ``t2_echo_time`` above twice the ``t1_time`` of its component is clipped to ``2 * t1_time``,
        with a warning. No qubit dephases slower than that, but measurement noise can put a measured value above it, and
        neither the thermal relaxation channel of the gate errors nor the idling noise is defined there.

        Args:
            calibration: Quality metrics and gate calibration data (durations) measured for the device.

        Returns:
            The error metrics derived from the given calibration.

        Raises:
            ValueError: If a gate has a measured fidelity but a coherence time it depends on is missing, or a PRX or
                CZ gate lacks its duration. A MOVE gate with no measured duration is taken to last 0.0 s instead.

        """
        calibration = cls._clip_dephasing_times(calibration)
        layout_qpu = calibration.qpu

        return cls(
            qpu=layout_qpu,
            **{name: getattr(calibration, name) for name in GateCalibrationDataModel.metric_names()},
            t1_time=calibration.t1_time,
            t2_time=calibration.t2_time,
            t2_echo_time=calibration.t2_echo_time,
            prx_gate_error=cls._prx_gate_error(calibration),
            cz_gate_error=cls._cz_gate_error(calibration),
            move_gate_error=cls._move_gate_error(calibration),
            qnd_error=cls._qnd_error(calibration),
            e_error=calibration.e_error.fill_with_default(0.0),
            g_error=calibration.g_error.fill_with_default(0.0),
            e_error_final=calibration.e_error_final.fill_with_default(0.0),
            g_error_final=calibration.g_error_final.fill_with_default(0.0),
            init_error=calibration.init_error,
            reset_error=cls._reset_error(calibration),
        )

    @staticmethod
    def _clip_dephasing_times(calibration: Calibration) -> Calibration:
        """Return a copy of the calibration with every T2 and echo T2 above ``2 * t1_time`` clipped to it."""
        clipped = calibration.model_copy(deep=True)
        for name in ("t2_time", "t2_echo_time"):
            times = getattr(clipped, name)
            for component, t2 in times.items():
                t1 = clipped.t1_time.get(component)
                if t2 is not None and t1 is not None and t2 > 2 * t1:
                    logger.warning("%s of %s is %g s, above 2 * t1_time = %g s; clipped.", name, component, t2, 2 * t1)
                    times[component] = 2 * t1
        return clipped

    @staticmethod
    def _measured_value(value: float | None, metric: str, component: object) -> float:
        """Return a measured value, raising if the component carries no value for the metric."""
        if value is None:
            raise ValueError(f"{component!r} has no measured {metric!r}, required to compute its depolarizing error.")
        return value

    @classmethod
    def _get_metric_value(
        cls, calibration: Calibration, metric: str, key: Component | tuple[Component, Component]
    ) -> float:
        """Return the value a metric holds on a qubit or a pair, raising if it was not measured."""
        return cls._measured_value(getattr(calibration, metric)[key], metric, key)

    @classmethod
    def _pair_coherence_times(
        cls, calibration: Calibration, pair: tuple[Component, Component]
    ) -> tuple[float, float, float, float]:
        """Return the T1 and T2 times of both components of a pair, as ``(t1_1, t2_1, t1_2, t2_2)``."""
        first, second = pair
        return (
            cls._measured_value(calibration.t1_time[first], "t1_time", first),
            cls._measured_value(calibration.t2_time[first], "t2_time", first),
            cls._measured_value(calibration.t1_time[second], "t1_time", second),
            cls._measured_value(calibration.t2_time[second], "t2_time", second),
        )

    @classmethod
    def _prx_gate_error(cls, calibration: Calibration) -> dict[Component, float]:
        """Return the depolarizing rate of the PRX gate of every qubit with a measured PRX fidelity."""
        measured_prx_fidelities = (
            (component, gate_fidelity)
            for component, gate_fidelity in calibration.prx_gate_fidelity.items()
            if gate_fidelity is not None
        )

        return {
            component: get_depolarizing_error_parameters_prx(
                cls._get_metric_value(calibration, "t1_time", component),
                cls._get_metric_value(calibration, "t2_time", component),
                cls._get_metric_value(calibration, "prx_duration", component),
                gate_fidelity,
            )
            for component, gate_fidelity in measured_prx_fidelities
        }

    @classmethod
    def _cz_gate_error(cls, calibration: Calibration) -> dict[tuple[Component, Component], float]:
        """Return the depolarizing rate of the CZ gate of every pair with a measured CZ fidelity."""
        measured_cz_fidelities = (
            (pair, gate_fidelity)
            for pair, gate_fidelity in calibration.cz_gate_fidelity.items()
            if gate_fidelity is not None
        )

        return {
            pair: get_depolarizing_error_parameters_cz(
                *cls._pair_coherence_times(calibration, pair),
                cls._get_metric_value(calibration, "cz_duration", pair),
                gate_fidelity,
            )
            for pair, gate_fidelity in measured_cz_fidelities
        }

    @classmethod
    def _move_gate_error(cls, calibration: Calibration) -> dict[tuple[Component, Component], float]:
        """Return the depolarizing rate of the MOVE gate for every pair with a measured MOVE fidelity."""
        measured_move_fidelities = [
            (pair, gate_fidelity)
            for pair, gate_fidelity in calibration.move_gate_fidelity.items()
            if gate_fidelity is not None
        ]

        # factor 1/2 from double move. depolarization is correct from the single qubit RB,
        # fidelity is incorrect. so we get the depolarization and use it as two-qubit error
        return {
            pair: 1
            / 2
            * get_depolarizing_error_parameters_cz(
                *cls._pair_coherence_times(calibration, pair),
                2 * (calibration.move_duration[pair] or 0.0),
                gate_fidelity,
            )
            for pair, gate_fidelity in measured_move_fidelities
        }

    @staticmethod
    def _qnd_error(calibration: Calibration) -> dict[Component, tuple[float, float]]:
        """Return the ground- and excited-state QND errors of every component, treating an unmeasured one as perfectly
        QND.
        """

        def error(qndness: float | None) -> float:
            """Return the error of a QNDness, which is none when it was not measured."""
            return 1 - qndness if qndness is not None else 0.0

        return {
            component: (
                error(calibration.qndness_g_state.get(component)),
                error(calibration.qndness_e_state.get(component)),
            )
            for component in calibration.qpu.components
        }

    @classmethod
    def _reset_error(cls, calibration: Calibration) -> ComponentMapping[float]:
        """Return the infidelity of the reset of every qubit, treating an uncharacterized reset as having no error."""
        reset_error = {
            component: None if fidelity is None else 1 - fidelity
            for component, fidelity in calibration.reset_gate_fidelity.items()
        }
        return ComponentMapping[float](reset_error).fill_with_default(0.0)
