#  ********************************************************************************
#    _____  ____ _
#   / _ \ \/ / _` |  Framework for control
#  |  __/>  < (_| |  and measurement of
#   \___/_/\_\__,_|  superconducting qubits
#
#  Copyright 2019 IQM Quantum Computers Oyj
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#  ********************************************************************************

"""Experiment for measuring fidelity of readout assignment."""

import logging

from exa.core import (
    ChipTopology,
    Experiment,
    ExperimentOptions,
    ParallelGroup,
    Parameter,
    ReadoutMode,
    ReadoutProgrammingMode,
    ScheduleBuilder,
    Setting,
    SettingNode,
    Sweep,
    Sweeps,
    TimeBox,
)
from iqm.cpc.core.observation.observation_parameters import EXCITE_PULSE
import numpy as np

from .analysis import analyze_one_qubit

logger = logging.getLogger(__name__)


def ssro_circuit(
    group: tuple[str, ...],
    builder: ScheduleBuilder,
    is_pi_pulse_on: bool,
    herald_wait: float = 0.0,
) -> TimeBox:
    """Create a pulse schedule to use in a single shot readout experiment.

    The schedule is::

        drive:   | herald_wait | pi pulse / no pulse |

    Args:
        group: The qubit for which the circuit is generated.
        builder: The schedule builder.
        is_pi_pulse_on: Whether a pi pulse or a wait pulse is played.
        herald_wait: Duration to wait for after the herald operation.

    Returns:
        The single-shot readout circuit as a list of nested timeboxes containing schedules.

    """
    qubit = group[0]
    gate = np.pi if is_pi_pulse_on else 0.0
    gates = [builder.prx([qubit]).rx(gate)]
    ringdown = builder.wait(group, herald_wait, rounding=True)
    return (ringdown + gates).set_alap()


def ssro_sweeps(group: tuple[str, ...], chip_topology: ChipTopology, settings: SettingNode) -> Sweeps:
    """Creates a sweep over `EXCITE_PULSE` for a single qubit, that is, whether to excite the qubit or not.

    Args:
        group: The qubit for which the sweep is generated.
        chip_topology: The chip topology.
        settings: The Settings tree.

    Returns:
        On/off sweep over `EXCITE_PULSE`.

    """
    return [(Sweep(parameter=EXCITE_PULSE, data=[False, True]),)]


class SSROOptions(ExperimentOptions):
    """Options to control the behavior of a single shot experiment."""

    herald_ringdown_delay: float = 1e-6
    """If heralding is used, this duration (in seconds) is inserted between the herald pulse and the drive pulses."""


class SSRO(Experiment):
    """Experiment for measuring fidelity of readout assignment.

    In the Single shot readout experiment, half of circuits have a calibrated pi pulse delivered to a
    qubit in order to place it into excited state from its initial ground state whose population is governed by thermal
    distribution.
    Another half of circuits have the amplitude of pi pulses set to zero, therefore a qubit stays
    in its original state.
    The resolved separation in detecting a qubit either in a ground or excited state yields the raw data used for
    benchmarking the readout fidelity of a qubit.

    The experiment also supports the readout programming mode "heralding", to include another readout pulse in the
    beginning of each circuit, called heralding pulse.
    The results of heralding pulse are utilized to filter the results of the readout
    pulse (i.e. the second readout pulse) when the qubit was initially prepared in the ground state.

    Args:
        label: Human-readable label for this experiment.

    """

    name = "ssro_v2"
    default_options = SSROOptions(
        readout_mode="single_shot",
        repetitions=5_000,
        readout_programming_mode=ReadoutProgrammingMode.CLASSIC.value,
        used_measure_operations={"terminal": "measure", "heralding": "measure", "reset_at_end": "measure"},
    )
    options: SSROOptions
    default_label = "Single-shot readout"
    parallel_group = ParallelGroup.SINGLES
    default_sweep_generation_function = staticmethod(ssro_sweeps)
    default_analyze_function = staticmethod(analyze_one_qubit)
    default_circuit_generation_function = staticmethod(ssro_circuit)

    def get_default_circuit_settings(self) -> list[Setting]:
        return [EXCITE_PULSE.set(False), Parameter("herald_wait", "Herald wait time", "s").set(0.0)]

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        """Pass herald_ringdown_delay from options to circuit."""
        if self.options.readout_mode != ReadoutMode.SINGLE_SHOT.value:
            logger.warning(
                "SSRO is only meant to run with the 'single_shot' readout mode, got %s.", self.options.readout_mode
            )
        if self.options.readout_programming_mode == ReadoutProgrammingMode.HERALDING.value:
            settings.stages.circuit_generation.circuit.herald_wait = self.options.herald_ringdown_delay
        else:
            settings.stages.circuit_generation.circuit.herald_wait = 0.0
