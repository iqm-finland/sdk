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

"""Catalog of publicly-shareable EXA experiments."""

from importlib.metadata import PackageNotFoundError, version

from .decay_experiments import ParallelT1
from .decay_experiments.shared import DecayExperimentOptions, iteration_sweep
from .rabi import Rabi, RabiOptions, get_rabi_sweeps, parallel_rabi_circuit
from .randomized_benchmarking import IRBCZGate, RBSXGate, RBXGate
from .readout_randomized_correlations import CORRELATION_TYPE, ReadoutRandomizedCorrelations, ReadoutRCOptions
from .single_shot_readout import SSRO, ThreeLevelSSRO

# Change here if project is renamed and does not equal the package name
DIST_NAME = "iqm-public-experiments"

try:
    __version__ = version(DIST_NAME)
except PackageNotFoundError:
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError
