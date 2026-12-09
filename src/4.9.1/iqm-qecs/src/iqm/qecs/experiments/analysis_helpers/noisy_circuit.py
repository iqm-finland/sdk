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

"""Noisy Stim circuit of a run, built from the compiled circuit and the calibration of the run."""

from collections.abc import Sequence

import stim

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_channels import (
    IdlingNoiseChannel,
    QNDBitflipNoiseChannel,
    ReadoutFlipNoiseChannel,
    SQBDepolarizeNoiseChannel,
    TQBDepolarizeNoiseChannel,
)
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.noise_rates import ErrorRateTable
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.utils.layout import get_physical_locus_from_stim_coords
from iqm.station_control.interface.models import RunDefinition


def get_noisy_circuit(
    run_definition: RunDefinition,
    sweep_spot: str,
    group: Sequence[str],
    noise_model: NoiseModel,
) -> stim.Circuit:
    """Get the noisy Stim circuit of one sweep spot of a run, executed on one qubit group.

    Adds ``noise_model`` to the compiled noiseless circuit, with the layer durations the compiler scheduled.

    A run from experimental data collected on an older version may carry its noisy circuits
    instead of layer durations, in which case the noisy circuits are returned as they are, ignoring ``noise_model``.

    Args:
        run_definition: Run definition of the run, carrying the compiled circuits and the layer durations.
        sweep_spot: Index of the hard sweep spot, as a string.
        group: Physical qubits the circuit was executed on, in the order of the Stim qubit indices.
        noise_model: Noise to add, for example from :func:`.get_run_noise_model`.

    Returns:
        The noisy circuit.

    """
    properties = run_definition.additional_run_properties
    noiseless = stim.Circuit(properties["noiseless_circuit"][sweep_spot])
    locus = get_physical_locus_from_stim_coords(tuple(group), noiseless)
    if not stores_layer_durations(run_definition):
        return stim.Circuit(properties["noisy_circuits"][sweep_spot][locus])

    layout = CircuitLayout.from_component_names(component_names=group)
    layer_durations = properties["layer_durations"][sweep_spot][locus]
    return noise_model.add_noise(noiseless, layout, layer_durations)


def stores_layer_durations(run_definition: RunDefinition) -> bool:
    """Whether a run stores its layer durations, or, recorded on an older version, its noisy circuits instead."""
    return "layer_durations" in run_definition.additional_run_properties


def get_noise_model(error_metrics: ErrorMetrics) -> NoiseModel:
    """Return a noise model given error metrics.

    The noise model consists of the following channels:

    - Single-qubit gate depolarizing noise, scaled by the gate's rotation angle.
    - Two-qubit gate depolarizing noise after CZ (and CX) gates.
    - MOVE gate depolarizing noise, after CZSWAP, which represents MOVE in a stim circuit.
    - Readout flip noise.
    - QND bitflip noise.
    - Idling noise.

    Args:
        error_metrics: Contains error probabilities, gate duration and coherence times for QPU components.

    Returns:
        The noise model, to add to the circuit with :meth:`~iqm.qecs.error_model.noise_model.NoiseModel.add_noise`.

    """
    return NoiseModel(
        [
            SQBDepolarizeNoiseChannel.from_error_metrics(error_metrics),
            TQBDepolarizeNoiseChannel.from_error_metrics(error_metrics),
            NoiseChannel[ErrorRateTable](
                name="move_depolarize",
                description="MOVE gate depolarizing noise.",
                arity=2,
                action_rule=ActionRule(
                    Placement.AFTER, GateType.TWO_QUBIT, "DEPOLARIZE2", gate_filter=frozenset({"CZSWAP"})
                ),
                rate_table=ErrorRateTable.from_error_rates(
                    {locus: value for locus, value in error_metrics.move_gate_error.items() if value is not None}
                ),
            ),
            ReadoutFlipNoiseChannel.from_error_metrics(error_metrics),
            QNDBitflipNoiseChannel.from_error_metrics(error_metrics),
            IdlingNoiseChannel.from_error_metrics(error_metrics),
        ],
        label="compiler",
    )
