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

"""Experiment that measures the rate at which phase information is lost from a qubit."""

from exa.common.data.parameter import Parameter
from exa.core.analyze_result import AnalyzeResult
from iqm.cpc.core.observation.observation_parameters import (
    T2_ECHO_EXP_TIME_FITS,
    T2_ECHO_GAUSS_TIME_FITS,
    T2_ECHO_TIME,
    T2_ECHO_TIME_FITS,
)

from exa.public_experiments.decay_experiments.cpmg import CPMG, CPMGOptions, analyze_ramsey_one_qubit_msf
from exa.public_experiments.decay_experiments.shared import get_target_name

CPMG_DECAY_TIME = Parameter("cpmg_decay_time", "CPMG decay time", unit="s")


def analyze_t2_echo_single_qubit(group: tuple[str, ...], analyze_result: AnalyzeResult) -> None:
    """Analyze the T2 echo decay of a single qubit using :func:`.cpmg.analyze_ramsey_one_qubit_msf`.

    Makes observations :const:`.T2_ECHO_TIME`, :const:`.T2_ECHO_TIME_FITS`, :const:`.T2_ECHO_EXP_TIME_FITS` and
    :const:`.T2_ECHO_GAUSS_TIME_FITS`.

    The experiment is parallelized over single qubits (see :attr:`.ParallelGroup.SINGLES`).

    Args:
        group: The parallelisable group, containing a single qubit.
        analyze_result: The analyze result to mutate with the fit results and observations.

    """
    (qubit,) = group
    analyze_ramsey_one_qubit_msf(
        analyze_result,
        qubit,
        get_target_name(analyze_result.run_result, qubit),
        observation_parameters=(
            T2_ECHO_TIME,
            T2_ECHO_TIME_FITS,
            T2_ECHO_EXP_TIME_FITS,
            T2_ECHO_GAUSS_TIME_FITS,
        ),
    )


class ParallelT2Echo(CPMG):
    """Experiment to investigate the dephasing rate in way that is less sensitive to low-frequency drifting.

    Also known as the spin echo sequence. This experiment is a special case of :class:`.CPMG` with one echo, (N=1).
    The purpose of the pi pulse is to cancel small detunings and drifting of the drive frequency, allowing more precise
    extraction of the dephasing rate.
    """

    name = "parallel_t2_echo_v3"
    default_label = "T2 Echo"
    default_options = CPMGOptions(n_echoes=1)
    default_analyze_function = staticmethod(analyze_t2_echo_single_qubit)
