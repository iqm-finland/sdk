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

"""Calibrated noise of the surface code stim circuits."""

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_channels import (
    IdlingNoiseChannel,
    InitializationNoiseChannel,
    MeasureResetNoiseChannel,
    QNDBitflipNoiseChannel,
    ReadoutFlipNoiseChannel,
    TQBDepolarizeNoiseChannel,
)
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.noise_rates import ErrorRateTable
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics


def generate_noise_model(error_metrics: ErrorMetrics, *, use_t2_echo_for_idling: bool = False) -> NoiseModel:
    """Generate the noise model of the surface code stim circuit.

    Each channel adds one noise mechanism, with per-qubit or per-pair rates from ``error_metrics``.
    A qubit or pair missing from a calibration table gets no noise from that mechanism. To leave a mechanism out,
    disable or remove its channel, by the name below, on the returned model.

    - ``"initialization"``: ``X_ERROR(init_error)`` on every qubit, once at the start of the circuit, before the
      initial data gates.
    - ``"sqb_depolarize"``: ``DEPOLARIZE1(prx_gate_error)`` after every single-qubit gate (``H``, ``H_NXZ``, ``X``).
    - ``"tqb_depolarize"``: ``DEPOLARIZE2(cz_gate_error)`` on the pair after every ``CZ``.
    - ``"idling"``: ``PAULI_CHANNEL_1(p_x, p_y, p_z)`` at the end of every ``TICK``, on every qubit not measured in
      it, including the qubits that ran a gate. A ``TICK`` lasts as long as its slowest instruction, from
      ``prx_duration``, ``cz_duration`` or ``measure_duration``.
    - ``"readout_flip"``: the assignment flip probability ``(e_error + g_error) / 2`` as the argument of every
      ``M`` and ``MR``, so the reported result flips but the qubit state does not.
    - ``"readout_qnd"``: ``X_ERROR`` after every ``M``, with the mean of the two ``qnd_error`` values: the state
      flipped by a measurement without reset, seen by the next result of the ancilla.
    - ``"measure_reset"``: ``X_ERROR(reset_error)`` after every ``MR``, the state left by an imperfect reset, in
      place of the measurement QND error.

    Args:
        error_metrics: Error metrics the error probabilities and durations come from.
        use_t2_echo_for_idling: Whether idling dephases with ``t2_echo_time``, as for example under dynamical
            decoupling, instead of ``t2_time``.

    Returns:
        The noise model, to add to a circuit from :func:`~iqm.qecs.surface_code.circuit.stim_circuit.generate_circuit`
        with :meth:`~iqm.qecs.error_model.noise_model.NoiseModel.add_noise`.

    """
    qnd_error = QNDBitflipNoiseChannel.from_error_metrics(error_metrics)
    qnd_error.action_rule.gate_filter = frozenset({"M"})
    return NoiseModel(
        [
            InitializationNoiseChannel.from_error_metrics(error_metrics),
            NoiseChannel[ErrorRateTable](
                name="sqb_depolarize",
                description="Single-qubit gate depolarizing noise.",
                arity=1,
                action_rule=ActionRule(Placement.AFTER, GateType.SINGLE_QUBIT, "DEPOLARIZE1"),
                rate_table=ErrorRateTable.from_error_rates(
                    {locus: value for locus, value in error_metrics.prx_gate_error.items() if value is not None}
                ),
            ),
            TQBDepolarizeNoiseChannel.from_error_metrics(error_metrics),
            IdlingNoiseChannel.from_error_metrics(error_metrics),
            ReadoutFlipNoiseChannel.from_error_metrics(error_metrics),
            qnd_error,
            MeasureResetNoiseChannel.from_error_metrics(error_metrics),
        ],
        use_dd_pulse=use_t2_echo_for_idling,
        label="surface framework",
    )
