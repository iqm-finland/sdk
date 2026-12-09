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

"""Parameters of the surface code experiments."""

from enum import StrEnum
from typing import Any, Literal, TypeAlias
import warnings

import numpy as np
from pydantic import AliasChoices, Field

from exa.common.data import DataType, Parameter
from exa.core import ExperimentOptions
from exa.core.experiment_definitions import ReadoutMode, ReadoutProgrammingMode
from exa.core.multistate_classifier import MultiStateClassifierOptions

ResultArrays: TypeAlias = dict[int, tuple[np.ndarray, np.ndarray]]
"""Results in numpy format"""

CYCLE_COUNT = Parameter("cycle_count", "Number of QEC cycle", unit="", data_type=DataType.FLOAT)

CODE_DISTANCE = Parameter("code_distance", "Distance of the code", unit="", data_type=DataType.FLOAT)

WAIT_TIME = Parameter("wait_time", "Wait time", unit="s")

MOVE_CENTRAL = Parameter(
    "move_central",
    "Use MOVE gates to measure central element",
    unit="",
    data_type=DataType.BOOLEAN,
)

INITIAL_STATE = Parameter("initial_state", "Initial state", unit="", data_type=DataType.STRING)
"""Initial state of the logical qubit."""

PIPELINE = Parameter("pipeline", "Pipelined circuit", unit="", data_type=DataType.BOOLEAN)
"""If yes, pipeline circuit will be executed."""

QUBIT_INDEX_A_0 = Parameter("qubit_index_a_0", "Physical qubit name", unit="", data_type=DataType.STRING)
"""Physical qubit corresponds to framework index label A_0"""

QUBIT_INDEX_D_0 = Parameter("qubit_index_d_0", "Physical qubit name", unit="", data_type=DataType.STRING)
"""Physical qubit corresponds to framework index label D_0"""

QUBIT_INDEX_D_1 = Parameter("qubit_index_d_1", "Physical qubit name", unit="", data_type=DataType.STRING)
"""Physical qubit corresponds to framework index label D_1"""

TERMINAL_MEASURE = Parameter(
    "terminal_measure_gate_name",
    "Terminal measurement gate name",
    unit="",
    data_type=DataType.STRING,
)
"""Name of the measure gate to play to measure all qubits at the end of the experiment."""

DYNAMICAL_DECOUPLING = Parameter(
    "dynamical_decoupling",
    "Whether to add dynamical decoupling pulses",
    unit="",
    data_type=DataType.BOOLEAN,
)

DD_GATE_SEQUENCE = Parameter(
    "dd_gate_sequence",
    "Gate string for the dynamical decoupling (dd) pulse sequence",
    unit="",
    data_type=DataType.STRING,
)

LRU_DATA = Parameter(
    "lru_data",
    "Whether to add LRU pulses on data qubits",
    unit="",
    data_type=DataType.BOOLEAN,
)

LRU_ANCILLA = Parameter(
    "lru_ancilla",
    "Whether to add LRU pulses on ancilla qubits",
    unit="",
    data_type=DataType.BOOLEAN,
)

PARITY_FLIP_PROBABILITY = Parameter(
    "parity_flip_probability",
    "Probability of the parity flip",
    unit="",
    data_type=DataType.ANYTHING,
)

STABILIZER_TYPE = Parameter(
    "stabilizer_type",
    "Type of the stabilizer circuit",
    unit="",
    data_type=DataType.STRING,
)

STABILIZER_WEIGHT = Parameter(
    "stabilizer_weight",
    "Weight of the stabilizer circuit",
    unit="",
    data_type=DataType.FLOAT,
)

CLASSIFIER = Parameter(
    "classifier",
    "Name of the classifier used to detect leaked (|2>, f state) qubits",
    unit="",
    data_type=DataType.STRING,
)

DETECT_LEAKAGE = Parameter(
    "detect_leakage",
    "Detect leaked (|2>, f state) qubits from single shot readout",
    unit="",
    data_type=DataType.BOOLEAN,
)

HERALDED = Parameter(
    "heralded",
    "If yes, measure pulse is added for all qubits before the circuit",
    unit="",
    data_type=DataType.BOOLEAN,
)

RESET_ANCILLA = Parameter(
    "reset_ancilla",
    "If yes, reset ancilla before next QEC cycle",
    unit="",
    data_type=DataType.BOOLEAN,
)
DETECTION_PROBABILITY = Parameter(
    "detection_probability",
    "Detection Probability",
    unit="",
    data_type=DataType.FLOAT,
)
EXPERIMENT_TYPE = Parameter(
    "experiment_type",
    "Type of the experiment",
    unit="",
    data_type=DataType.STRING,
)


LEGACY_OPTION_NAMES = {DETECT_LEAKAGE.name: "detect_f", DYNAMICAL_DECOUPLING.name: "dd_pulse"}
"""Names that runs stored before the alignment of the QECS experiment options used, keyed by the current name."""


def get_run_option(options: dict[str, Any], name: str, default: Any = None) -> Any:
    """Read option ``name`` of a stored run, falling back to its legacy name for runs stored before the rename.

    Args:
        options: Stored options of a run, ``run_definition.options``.
        name: Current name of the option.
        default: Value if the run stored the option under neither name.

    Returns:
        The stored value of the option.

    """
    return options.get(name, options.get(LEGACY_OPTION_NAMES.get(name, name), default))


def _legacy_alias(name: str) -> AliasChoices:
    """Accept option ``name`` also under its legacy name when validating stored or keyword options."""
    return AliasChoices(name, LEGACY_OPTION_NAMES[name])


def _warn_legacy(name: str, stacklevel: int) -> None:
    """Warn that the legacy name of option ``name`` is deprecated."""
    warnings.warn(
        f"Experiment option {LEGACY_OPTION_NAMES[name]} is deprecated, use {name}.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


class QECExperimentOptions(ExperimentOptions):
    """Experiment options shared by all QECS experiments.

    The options renamed in :data:`LEGACY_OPTION_NAMES` still accept their legacy name as keyword and attribute.
    """

    readout_programming_mode: str = ReadoutProgrammingMode.CUSTOM.value
    """QECS circuits place their own measurements, so nothing is added automatically."""

    readout_mode: str = ReadoutMode.SINGLE_SHOT_THRESHOLD.value
    """Decoders need the thresholded outcome of every shot."""

    repetitions: int = 2048
    """Number of shots."""

    dynamical_decoupling: bool = Field(False, validation_alias=_legacy_alias(DYNAMICAL_DECOUPLING.name))
    """If set, apply dynamical decoupling during idling times."""

    detect_leakage: bool = Field(False, validation_alias=_legacy_alias(DETECT_LEAKAGE.name))
    """If set, apply a three-state classifier to the raw IQ data to classify each shot as 0, 1 or
    leaked (``|2>``, f state)."""

    classifier: str = MultiStateClassifierOptions.DistanceClassifier.name
    """Classifier used for three-state readout when ``detect_leakage`` is set.

    Can be ``DistanceClassifier``, ``LDAClassifier`` or ``SVMClassifier``.
    """

    @property
    def dd_pulse(self) -> bool:
        """Deprecated, use :attr:`dynamical_decoupling`."""
        _warn_legacy(DYNAMICAL_DECOUPLING.name, stacklevel=3)
        return self.dynamical_decoupling

    @dd_pulse.setter
    def dd_pulse(self, value: bool) -> None:
        _warn_legacy(DYNAMICAL_DECOUPLING.name, stacklevel=5)
        self.dynamical_decoupling = value

    @property
    def detect_f(self) -> bool:
        """Deprecated, use :attr:`detect_leakage`."""
        _warn_legacy(DETECT_LEAKAGE.name, stacklevel=3)
        return self.detect_leakage

    @detect_f.setter
    def detect_f(self, value: bool) -> None:
        _warn_legacy(DETECT_LEAKAGE.name, stacklevel=5)
        self.detect_leakage = value


class CycleSweepOptions(ExperimentOptions):
    """Experiment options of experiments sweeping the QEC cycle count from ``cycle_start`` to ``cycle_count``."""

    cycle_start: int = 2
    """First cycle count in the sweep."""

    cycle_step: int = 2
    """Step size of the cycle count sweep."""


class StabilizerCodeOptions(QECExperimentOptions):
    """Experiment options for QEC experiments."""

    cycle_count: int = 14
    """Number of QEC cycle to execute."""

    code_distance: int = 3
    """Distance of the surface code."""

    initial_state: Literal["0", "1", "+", "-"] = "0"
    """Initial state of the memory experiment."""

    reset_ancilla: bool = False
    """Whether to apply reset on ancilla qubits after measurement."""

    pipeline: bool = False
    """If yes, pipeline circuit will be executed."""

    dd_gate_sequence: str = "XX"
    """Gate string for the dynamical decoupling (dd) pulse sequence.

    Not in use if ``dynamical_decoupling`` is False or ``pipeline`` is True.
    """

    lru_data: bool = False
    """If True, add LRU pulses on data qubits. Mutually exclusive with ``dynamical_decoupling``."""

    lru_ancilla: bool = False
    """If True, add LRU pulses on ancilla qubits after they are measured."""

    qubit_index_a_0: str | None = None
    """Physical qubit corresponds to framework index label A_0."""

    qubit_index_d_0: str | None = None
    """Physical qubit corresponds to framework index label D_0."""

    qubit_index_d_1: str | None = None
    """Physical qubit corresponds to framework index label D_1."""

    experiment_type: str | StrEnum | None = None
    """Type of experiment, if any."""

    stabilizer_type: str | StrEnum = "CSS"
    """Type of stabilizer. We only support three options CSS, ZXXZ, XZZX."""


class StabilizerCodeSweepOptions(StabilizerCodeOptions, CycleSweepOptions):
    """Experiment options for QEC experiments sweeping the cycle count."""

    cycle_step: int = 1
    """Step size of the cycle count sweep."""
