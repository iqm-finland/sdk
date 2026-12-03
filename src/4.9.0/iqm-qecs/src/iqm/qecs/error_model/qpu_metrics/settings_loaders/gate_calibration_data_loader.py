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

"""Loader extracting gate calibration data from an EXA settings tree."""

from exa.common.data import SettingNode, SettingValue
from exa.common.errors import NotFoundError
from iqm.qecs.error_model.qpu_metrics.settings_loaders.settings_loader import SerializedLocusKey, SettingsLoader


class GateCalibrationDataLoader(SettingsLoader):
    """Loads gate calibration data (either from a station hosting a QPU or mocked metrics) from an EXA settings tree
    based on a QPU and its chip topology.
    """

    def load_metrics(self, settings: SettingNode) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Load the gate calibration data of a QPU from an EXA settings tree.

        Args:
            settings: EXA settings tree containing the calibration values.

        Returns:
            The metrics extracted from the EXA settings tree. Metrics are indexed by name and
            are key-value pairs of loci keys (serialized as str) and their corresponding value(s).
            All loci are present; ``None`` is used for missing values. A metric only measured
            on some chips (currently MOVE and reset) is left out entirely where the settings tree
            holds no node for its gate.

        """
        self._settings = settings
        return {
            **self._prx_durations(),
            **self._measure_durations(),
            **self._cz_durations(),
            **self._move_durations(),
            **self._reset_durations(),
        }

    def _prx_durations(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the PRX gate duration for every qubit."""
        return {"prx_duration": {qubit: self._gate_node_value("prx", qubit, "duration") for qubit in self._qubit_names}}

    def _measure_durations(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the measurement duration for every qubit."""
        return {"measure_duration": {qubit: self._measure_duration(qubit) for qubit in self._qubit_names}}

    def _cz_durations(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the CZ gate duration for every coupled pair."""
        return {"cz_duration": {pair: self._gate_node_value("cz", pair, "duration") for pair in self._coupler_names}}

    def _move_durations(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the MOVE gate duration for every coupled pair, where the settings tree holds the gate."""
        if not self._has_gate("move"):
            return {}

        return {
            "move_duration": {
                (locus := self._move_locus(pair)): self._gate_node_value("move", locus, "duration")
                for pair in self._coupler_names
            }
        }

    def _reset_durations(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the reset gate duration for every qubit, where the settings tree holds the gate."""
        if not self._has_gate("reset"):
            return {}

        return {
            "reset_duration": {qubit: self._gate_node_value("reset", qubit, "duration") for qubit in self._qubit_names}
        }

    def _measure_duration(self, qubit: str) -> float | None:
        """Duration of the measurement operation on a qubit.

        Args:
            qubit: Name of the qubit the duration measurement is taken on.

        Returns:
            The sum of the delay before acquisition starts, the integration window, and the time the probe
            line stays busy afterwards. If the settings hold no measure gate for the qubit, the delay and the
            window count as zero and only the probe line dead time remains. If the settings report no value
            for one or more of the parts, it returns ``None``.

        """
        has_gate_node = self._has_gate_node("measure", qubit)
        acquisition_delay = (
            self._coerce_to_float(self._gate_node_value("measure", qubit, "acquisition_delay"))
            if has_gate_node
            else 0.0
        )
        integration_length = (
            self._coerce_to_float(self._gate_node_value("measure", qubit, "integration_length"))
            if has_gate_node
            else 0.0
        )
        dead_time = self._integration_dead_time(qubit)

        return (
            sum((acquisition_delay, integration_length, dead_time))
            if acquisition_delay is not None and integration_length is not None and dead_time is not None
            else None
        )

    def _has_gate_node(self, gate: str, locus: SerializedLocusKey) -> bool:
        """Answers the question of whether the settings tree holds a calibration node for a gate at a locus."""
        try:
            self._settings.get_gate_node_for_locus(gate, locus)
        except NotFoundError:
            return False

        return True

    def _integration_dead_time(self, qubit: str) -> float | None:
        """Duration the probe line of a qubit stays busy after integration stops.

        Args:
            qubit: Name of the qubit related to that probe line.

        Returns:
            The time the probe line stays busy after integration stops (in seconds). If the
            settings report no probe line, no sampling rate or no dead time, it returns ``None``.

        """
        qubit_probe_line = self.chip_topology.component_to_probe_line.get(qubit)
        if qubit_probe_line is None:
            return None

        sampling_rate = self._coerce_to_float(self._value("controllers", qubit_probe_line, "readout", "sampling_rate"))
        integration_stop_dead_time = self._coerce_to_float(
            self._value("controllers", qubit_probe_line, "readout", "integration_stop_dead_time")
        )

        return (
            integration_stop_dead_time / sampling_rate
            if integration_stop_dead_time is not None and sampling_rate
            else None
        )

    @staticmethod
    def _coerce_to_float(value: SettingValue) -> float | None:
        """Coerce an int or a float value to a float. If not possible, ``None`` is used as a fallback."""
        return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None
