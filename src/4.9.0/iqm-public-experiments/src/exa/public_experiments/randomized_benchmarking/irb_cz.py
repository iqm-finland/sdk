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

"""Interleaved randomized benchmarking experiment for benchmarking the fidelity of the CZ gate."""

from exa.core.experiment_definitions import QPUType

from .clifford_decomposition_1qb import Clifford1QbDecompositionOption
from .randomized_benchmarking_base import RandomizedBenchmarking, RandomizedBenchmarkingOptions


class IRBCZGate(RandomizedBenchmarking):
    """Interleaved randomized benchmarking (RB) experiment for benchmarking the fidelity of a CZ gate."""

    name = "irb_cz"
    default_label = "Interleaved RB CZ"
    default_options = RandomizedBenchmarkingOptions(
        readout_mode="counter",
        number_of_qubits=2,
        all_interleaved_sequences="cz",
        all_interleaved_sequence_counts=[
            1,
        ],
        clifford_decomposition_name=Clifford1QbDecompositionOption.EFFICIENT_UNITARY_VIRTUAL_Z.name,
        cliffords_max=300,
        number_of_sequences=25,
        cliffords_count=25,
        repetitions=256,
        custom_scheduling=True,
    )
    options: RandomizedBenchmarkingOptions
    allowed_qpu_types = [QPUType.CRYSTAL]
