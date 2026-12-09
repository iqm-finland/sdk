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

"""Loader extracting quality metrics from an EXA settings tree."""

from typing import cast

from exa.common.data import SettingNode, SettingValue
from iqm.qecs.error_model.physics import get_population_from_temperature
from iqm.qecs.error_model.qpu_metrics.settings_loaders.settings_loader import SerializedLocusKey, SettingsLoader


class QualityMetricsLoader(SettingsLoader):
    """Loads quality metrics (either from a station hosting a QPU or mocked metrics) from an EXA settings tree based on
    a QPU and its chip topology.
    """

    _COHERENCE_TIMES: tuple[str, ...] = ("t1_time", "t2_time", "t2_echo_time")
    """Metric names of relaxation times stored under ``characterization.model`` in the settings tree."""

    _READOUT_ASSIGNMENT_ERRORS: tuple[dict[str, str], ...] = (
        {"name": "g_error", "gate": "measure", "property": "single_shot_01_error"},
        {"name": "e_error", "gate": "measure", "property": "single_shot_10_error"},
        {"name": "g_error_final", "gate": "measure_fidelity", "property": "single_shot_01_error"},
        {"name": "e_error_final", "gate": "measure_fidelity", "property": "single_shot_10_error"},
    )
    """All readout assignment error metrics, each a dict with the keys:
    - ``name``: the metric's name
    - ``gate``: its benchmarked gate name
    - ``property``: its settings tree property name.
    """

    def load_metrics(self, settings: SettingNode) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Load the quality metrics of a QPU from an EXA settings tree.

        Args:
            settings: EXA settings tree containing the quality metric values.

        Returns:
            The metrics extracted from the EXA settings tree. Metrics are indexed by name and
            are key-value pairs of loci keys (serialized as str) and their corresponding value(s).
            All loci are present; ``None`` is used for missing values. A metric only measured
            on some chips (currently MOVE and reset) is left out entirely where the settings tree
            holds no node for its gate.

        """
        self._settings = settings
        return {
            **self._coherence_times(),
            **self._readout_assignment_errors(),
            **self._qndness(),
            **self._init_error(),
            **self._prx_gate_fidelity(),
            **self._cz_gate_fidelity(),
            **self._move_gate_fidelity(),
            **self._reset_gate_fidelity(),
        }

    def _coherence_times(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the relaxation times held in ``characterization.model`` for every component."""
        return {
            metric: {name: self._value("characterization", "model", name, metric) for name in self._component_names}
            for metric in self._COHERENCE_TIMES
        }

    def _readout_assignment_errors(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read each assignment error from the measure gate benchmark for every qubit."""
        return {
            error["name"]: {
                qubit: self._gate_property_value(error["gate"], qubit, error["property"]) for qubit in self._qubit_names
            }
            for error in self._READOUT_ASSIGNMENT_ERRORS
        }

    def _qndness(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the benchmarked QND-ness of every qubit.

        Note: The values ``qndness_e_state`` and ``qndness_g_state`` are extracted from the same source.
        """
        qndness: dict[SerializedLocusKey, SettingValue] = {
            qubit: self._gate_property_value("measure", qubit, "qndness") for qubit in self._qubit_names
        }

        return {"qndness_g_state": {**qndness}, "qndness_e_state": {**qndness}}

    def _init_error(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the initialization error of every qubit: the probability that it is not in the ground state at the
        beginning of a circuit, e.g. from residual thermal excitation. The error model applies it as a bit flip before
        the first layer.
        """
        return {"init_error": {qubit: self._initialization_error(qubit) for qubit in self._qubit_names}}

    def _initialization_error(self, qubit: str) -> float:
        """Initialization error of ``qubit``: the probability that it is not in the ground state at the beginning of a
        circuit, e.g. from residual thermal excitation. The error model applies it as a bit flip before the first layer.

        Taken from the first of these that is available:

        1. The measured ``characterization.model.{qubit}.init_error``.
        2. Fallback to the thermal excited-state population, computed from the qubit drive frequency
           ``controllers.{qubit}.drive.frequency`` and the qubit temperature
           ``characterization.other.{qubit}.temperature`` (or its ``temperature_upper_limit``). Nothing loads these
           anymore, so this only applies to settings trees saved by older experiment runs.
        3. Fallback, ``0.0``, assuming perfect initialization.

        Args:
            qubit: Name of the qubit.

        Returns:
            Probability of a bit flip at the beginning of a circuit.

        """
        settings = self._settings
        init_error = settings.find_by_name(f"characterization.model.{qubit}.init_error")
        if init_error is not None and init_error.value is not None:
            return cast(float, init_error.value)

        # Fallback to estimating initialization error from qubit temperature and frequency.
        temperature = settings.find_by_name(f"characterization.other.{qubit}.temperature")
        upper_limit = settings.find_by_name(f"characterization.other.{qubit}.temperature_upper_limit")
        if qubit_temp := (temperature and temperature.value) or (upper_limit and upper_limit.value):
            return get_population_from_temperature(
                settings.controllers[qubit].drive.frequency.value, cast(float, qubit_temp)
            )

        return 0.0

    def _prx_gate_fidelity(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the benchmarked fidelity of the PRX gate for every qubit."""
        return {
            "prx_gate_fidelity": {
                qubit: self._gate_property_value("prx", qubit, "fidelity") for qubit in self._qubit_names
            }
        }

    def _cz_gate_fidelity(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the benchmarked fidelity of the CZ gate for every coupled pair."""
        return {
            "cz_gate_fidelity": {
                pair: self._gate_property_value("cz", pair, "fidelity") for pair in self._coupler_names
            }
        }

    def _move_gate_fidelity(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the benchmarked fidelity of the MOVE gate for every coupled pair, where the settings tree holds
        the gate.
        """
        if not self._has_gate("move"):
            return {}

        return {
            "move_gate_fidelity": {
                (locus := self._move_locus(pair)): self._gate_property_value("move", locus, "fidelity")
                for pair in self._coupler_names
            }
        }

    def _reset_gate_fidelity(self) -> dict[str, dict[SerializedLocusKey, SettingValue]]:
        """Read the benchmarked fidelity of the reset gate for every qubit, where the settings tree holds the gate."""
        if not self._has_gate("reset"):
            return {}

        return {
            "reset_gate_fidelity": {
                qubit: self._gate_property_value("reset", qubit, "fidelity") for qubit in self._qubit_names
            }
        }
