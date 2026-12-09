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

"""Compile quantum circuits into instruction schedules and settings that can be executed on a station."""

__all__ = [
    "CIRCUIT_SWEEP_PARAMETER",
    "COMPILER_DEFAULTS_SOURCE",
    "COUNTER_INDEX",
    "DEFAULT_CONTEXT_KEYS",
    "DEFAULT_STAGE_ARGS",
    "EXPERIMENT_DEFAULTS_SOURCE",
    "FLUX_OP_NAMES",
    "GATE_DEFAULTS_SOURCE",
    "GLOBAL_LOCUS_STRING_REPRESENTATION",
    "HERALDING_KEY",
    "ONLY_PROBE_KEY",
    "RAGGED_DATA_INDEX",
    "READOUT_SLOT_SWEEP_PARAMETER",
    "REPETITIONS",
    "STANDARD_CIRCUIT_POST_PROCESSING_STAGES",
    "STANDARD_CIRCUIT_STAGES",
    "STANDARD_CIRCUIT_STAGES_EXPERIMENT",
    "STANDARD_DD_STRATEGY",
    "STANDARD_FINAL_STAGES",
    "STANDARD_POST_PROCESSING_STAGES",
    "STANDARD_PULSE_STAGES",
    "STANDARD_PULSE_STAGES_EXPERIMENT",
    "STATION_CONFIGURATION_SOURCE",
    "TIME_TRACE_INDEX",
    "TRIGGER_INDEX",
    "AverageResponse",
    "CircuitError",
    "CircuitExecutionResults",
    "CircuitLayer",
    "ClientError",
    "CompilationStage",
    "Compiler",
    "CompilerOptions",
    "CompilerStages",
    "Components",
    "DDError",
    "IdleWindow",
    "InstructionLocation",
    "PassFunction",
    "PullaInputType",
    "StagesList",
    "apply_dd_strategy",
    "apply_move_gate_phase_corrections",
    "assign_default_gate_implementations_from",
    "classify_two_states",
    "compiler_pass",
    "compute_excitation_probability",
    "construct_circuit_execution_results",
    "construct_run_result_stage",
    "cpc_logger",
    "create_ragged_data_index",
    "extract_counter_group_data",
    "find_wait_instructions_on_channels",
    "flatten_subscribed_components",
    "format_stages",
    "gates_data_from",
    "generate_phases_of_urn_sequence",
    "get_move_sandwiched_indices",
    "identify_idle_windows_for_settings",
    "insert_dd_sequences",
    "layer_circuits",
    "layer_resolution_stage",
    "layer_schedules",
    "layering_stage",
    "limit_components_by_settings",
    "locate_instructions",
    "map_components",
    "merge_wait_instructions_in_schedule",
    "merge_wait_instructions_in_segment",
    "pass_function_idempotent",
    "principal_component_analysis",
    "process_metadata",
    "rename_data_variables",
    "replace_instruction_in_place",
    "resolve_circuit_function_and_stages",
    "resolve_layers",
    "schedule_layering_stage",
    "schedule_resolution_stage",
    "set_layer_transformations",
    "subscribe_and_probe",
    "validate_circuits",
    "validate_gate_definitions_against_settings",
]

from iqm.cpc.utils import HERALDING_KEY

from ._utils.post_process import (
    AverageResponse,
    compute_excitation_probability,
    principal_component_analysis,
)
from ._utils.settings import (
    COMPILER_DEFAULTS_SOURCE,
    GATE_DEFAULTS_SOURCE,
    GLOBAL_LOCUS_STRING_REPRESENTATION,
    STATION_CONFIGURATION_SOURCE,
    assign_default_gate_implementations_from,
    gates_data_from,
    limit_components_by_settings,
)
from ._utils.settings import _validate_gate_definitions_against_settings as validate_gate_definitions_against_settings
from ._utils.stages import (
    CIRCUIT_SWEEP_PARAMETER,
    COUNTER_INDEX,
    RAGGED_DATA_INDEX,
    READOUT_SLOT_SWEEP_PARAMETER,
    REPETITIONS,
    TIME_TRACE_INDEX,
    flatten_subscribed_components,
)
from .compilation_stage import (
    DEFAULT_CONTEXT_KEYS,
    DEFAULT_STAGE_ARGS,
    CompilationStage,
    PassFunction,
    PullaInputType,
    StagesList,
    compiler_pass,
    format_stages,
    pass_function_idempotent,
    resolve_circuit_function_and_stages,
)
from .compiler import EXPERIMENT_DEFAULTS_SOURCE, Compiler, CompilerOptions, CompilerStages, Components
from .dd import (
    STANDARD_DD_STRATEGY,
    DDError,
    IdleWindow,
    apply_dd_strategy,
    cpc_logger,
    generate_phases_of_urn_sequence,
    identify_idle_windows_for_settings,
    insert_dd_sequences,
    merge_wait_instructions_in_schedule,
)
from .dd import _find_wait_instructions_on_channels as find_wait_instructions_on_channels
from .dd import _get_move_sandwiched_indices as get_move_sandwiched_indices
from .dd import _merge_wait_instructions_in_segment as merge_wait_instructions_in_segment
from .errors import CircuitError, ClientError
from .layering_stages import _FLUX_OP_NAMES as FLUX_OP_NAMES
from .layering_stages import (
    CircuitLayer,
    layer_circuits,
    layer_resolution_stage,
    layer_schedules,
    layering_stage,
    resolve_layers,
    schedule_layering_stage,
    set_layer_transformations,
)
from .post_process import _STANDARD_CIRCUIT_POST_PROCESSING_STAGES as STANDARD_CIRCUIT_POST_PROCESSING_STAGES
from .post_process import _STANDARD_POST_PROCESSING_STAGES as STANDARD_POST_PROCESSING_STAGES
from .post_process import (
    TRIGGER_INDEX,
    CircuitExecutionResults,
    classify_two_states,
    construct_circuit_execution_results,
    construct_run_result_stage,
    create_ragged_data_index,
    extract_counter_group_data,
    process_metadata,
    rename_data_variables,
)
from .standard_stages import _STANDARD_CIRCUIT_STAGES as STANDARD_CIRCUIT_STAGES
from .standard_stages import _STANDARD_CIRCUIT_STAGES_EXPERIMENT as STANDARD_CIRCUIT_STAGES_EXPERIMENT
from .standard_stages import _STANDARD_FINAL_STAGES as STANDARD_FINAL_STAGES
from .standard_stages import _STANDARD_PULSE_STAGES as STANDARD_PULSE_STAGES
from .standard_stages import _STANDARD_PULSE_STAGES_EXPERIMENT as STANDARD_PULSE_STAGES_EXPERIMENT
from .standard_stages import (
    ONLY_PROBE_KEY,
    apply_move_gate_phase_corrections,
    map_components,
    schedule_resolution_stage,
    subscribe_and_probe,
    validate_circuits,
)
from .utils import (
    InstructionLocation,
    locate_instructions,
    replace_instruction_in_place,
)
