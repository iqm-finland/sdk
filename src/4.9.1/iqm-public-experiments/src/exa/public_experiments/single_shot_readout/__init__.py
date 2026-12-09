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

"""Experiments that analyze the statistics of single shot readout."""

__all__ = [
    "EXCITE_LEVEL",
    "E_ERROR",
    "FIDELITY",
    "G_ERROR",
    "INTEGRATION_THRESHOLD",
    "PHASE",
    "REPETITIONS",
    "SSRO",
    "ThreeLevelSSRO",
    "analyze_three_level_ssro",
    "build_axisdata_y",
    "calculate_error",
    "data_selector",
    "find_threshold",
    "find_threshold_cdf",
    "format_g_and_e_data",
    "lda_classifier",
    "point_metrics_ro_freq_amp",
    "principal_component_analysisdouble_gaussian",
    "process_and_fit_histogram",
    "reshape_for_dataset",
    "slice_metrics_surface",
]
from .analysis import (
    E_ERROR,
    FIDELITY,
    G_ERROR,
    INTEGRATION_THRESHOLD,
    PHASE,
    REPETITIONS,
)
from .analysis import _data_selector as data_selector
from .analysis import _reshape_for_dataset as reshape_for_dataset
from .helper import _double_gaussian as double_gaussian
from .helper import _lda_classifier as lda_classifier
from .helper import _principal_component_analysis as principal_component_analysis
from .helper import (
    build_axisdata_y,
    calculate_error,
    find_threshold,
    find_threshold_cdf,
    format_g_and_e_data,
    point_metrics_ro_freq_amp,
    process_and_fit_histogram,
    slice_metrics_surface,
)
from .ssro import SSRO
from .three_level_ssro import EXCITE_LEVEL, ThreeLevelSSRO, analyze_three_level_ssro
