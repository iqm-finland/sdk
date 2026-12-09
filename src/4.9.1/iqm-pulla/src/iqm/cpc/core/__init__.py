# Copyright 2024 IQM Quantum Computers Oyj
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

"""Core utilities for the Compiler."""

__all__ = [
    "MALFORMED_COMPONENTS_ERROR",
    "ComponentGroup",
    "ComponentGrouping",
    "ComponentGroupingMode",
    "Components",
    "DataVariables",
    "ExperimentConfiguration",
    "ExperimentDefaultsConfiguration",
    "FitResults",
    "FullTGF",
    "RunResult",
    "SubTGF",
    "SweepDefaultsConfiguration",
    "add_many_data_arrays",
    "annotate",
    "apply_along_coordinate",
    "compute_1d_fit",
    "compute_2d_fit",
    "construct_run_result",
    "convert_2d_model",
    "generate_fit_parameter",
    "generate_full_tgf",
    "get_conventional_control_mapping",
    "multifit_along_coordinates",
    "set_calibration_data_for_gate_implementation",
    "set_gate_implementation_as_default",
    "split_along_dimension",
    "stack_along_dimension",
    "turn_variable_to_coordinate",
]

from .config import (
    MALFORMED_COMPONENTS_ERROR,
    ComponentGroup,
    ComponentGrouping,
    ComponentGroupingMode,
    Components,
    ExperimentConfiguration,
    ExperimentDefaultsConfiguration,
    SweepDefaultsConfiguration,
    get_conventional_control_mapping,
    set_calibration_data_for_gate_implementation,
    set_gate_implementation_as_default,
)
from .dataset import (
    FitResults,
    add_many_data_arrays,
    annotate,
    apply_along_coordinate,
    compute_1d_fit,
    compute_2d_fit,
    convert_2d_model,
    generate_fit_parameter,
    multifit_along_coordinates,
    split_along_dimension,
    stack_along_dimension,
    turn_variable_to_coordinate,
)
from .parallel_utils import (
    FullTGF,
    SubTGF,
    generate_full_tgf,
)
from .run_result import (
    DataVariables,
    RunResult,
    construct_run_result,
)
