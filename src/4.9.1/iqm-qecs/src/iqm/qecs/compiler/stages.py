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

"""Default QEC compilation stage and its constituent compiler passes.

QEC compilation adds a single stage in front of the standard Pulla compilation stages
(see :mod:`iqm.cpc.compiler.standard_stages`):

1. Stim-to-timebox.

The output TimeBoxes are then handed over to the standard Pulla timebox stages.

1. Stim-to-timebox
******************

1. Reject circuits requiring more computational components than the chip has using
   :func:`.validate_circuit_capacity`, before costly transpilation.
2. Transpile the Stim circuit into an IQM-native one using :func:`.transpile_stim_to_iqm`: remove noise, REPEATs and
   tags, normalize the qubit indices, decompose gates into the native gate set (Z-basis measurement and reset, CZ),
   merge measurements with resets into MR, and optimize the single-qubit gates so each TICK needs at most one pulse.
3. Map the Stim qubit indices onto physical QPU components using :func:`.map_stim_circuit_to_components`, which picks
   a chip layout matching the circuit connectivity and updates the compiler context and the measurement-related
   settings accordingly.
4. Convert the transpiled circuit into TimeBoxes using :func:`.stim_to_timebox`. The Stim TICK structure is
   preserved as TimeBox layers, and the scheduled layer durations are stashed in the context, from which analysis
   builds the noisy Stim circuits for decoding.
"""

from iqm.cpc.compiler.compilation_stage import CompilationStage
from iqm.qecs.compiler.passes.mapping_passes import map_stim_circuit_to_components, validate_circuit_capacity
from iqm.qecs.compiler.passes.stim_passes import transpile_stim_to_iqm
from iqm.qecs.compiler.passes.timebox_passes import stim_to_timebox

stim_stage = CompilationStage(
    name="stim_stage",
    info="Transform a Stim Circuit to TimeBox level.",
)  # stim.Circuit -> TimeBox

stim_stage.add_passes(validate_circuit_capacity, transpile_stim_to_iqm, map_stim_circuit_to_components, stim_to_timebox)

_DEFAULT_STIM_STAGES = [stim_stage]
