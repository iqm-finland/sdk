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

"""Interleaved randomized benchmarking experiment for benchmarking the fidelity of the single qubit gates."""

from exa.core.experiment_definitions import QPUType

from .clifford_decomposition_1qb import Clifford1QbDecompositionOption
from .randomized_benchmarking_base import RandomizedBenchmarking, RandomizedBenchmarkingOptions


class RBXGate(RandomizedBenchmarking):
    """Interleaved randomized benchmarking (RB) experiment for benchmarking the fidelity of an X gate."""

    name = "rb_x"
    default_label = "Randomized Benchmarking of the X gate"
    default_options = RandomizedBenchmarkingOptions(
        readout_mode="threshold",
        number_of_qubits=1,
        all_interleaved_sequences="x",
        all_interleaved_sequence_counts=[1],
        interleaved=False,
        clifford_decomposition_name=Clifford1QbDecompositionOption.EPSTEIN_2014.name,
        cliffords_max=1500,
        number_of_sequences=25,
        cliffords_count=25,
        repetitions=128,
        custom_scheduling=True,
    )
    options: RandomizedBenchmarkingOptions
    allowed_qpu_types = [QPUType.CRYSTAL, QPUType.STAR]


class RBSXGate(RandomizedBenchmarking):
    """Interleaved randomized benchmarking (RB) experiment for benchmarking the fidelity of an X gate."""

    name = "rb_sx"
    default_label = "Randomized Benchmarking of the SX gate"
    default_options = RandomizedBenchmarkingOptions(
        readout_mode="threshold",
        number_of_qubits=1,
        all_interleaved_sequences="sx",
        all_interleaved_sequence_counts=[1],
        interleaved=False,
        clifford_decomposition_name=Clifford1QbDecompositionOption.EPSTEIN_2014_WITH_I_X90_Y90.name,
        cliffords_max=2000,
        number_of_sequences=25,
        cliffords_count=25,
        repetitions=128,
        custom_scheduling=True,
    )
    options: RandomizedBenchmarkingOptions
    allowed_qpu_types = [QPUType.CRYSTAL, QPUType.STAR]
