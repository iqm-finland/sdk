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

"""Single-qubit gate depolarizing noise channel."""

from typing import Self

from pydantic import Field

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_rates import ThetaScaledErrorRateTable
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics


class SQBDepolarizeNoiseChannel(NoiseChannel[ThetaScaledErrorRateTable]):
    """Single-qubit gate depolarizing noise channel, applied after every single-qubit gate."""

    name: str = "sqb_depolarize"
    """Identifier of the channel."""

    description: str = "Single-qubit gate depolarizing noise (scaled by theta/pi)."
    """Human-readable summary of the physical error this channel models."""

    arity: int = 1
    """Number of qubits the channel acts on."""

    action_rule: ActionRule = Field(
        default_factory=lambda: ActionRule(Placement.AFTER, GateType.SINGLE_QUBIT, "DEPOLARIZE1")
    )
    """Emits ``DEPOLARIZE1`` after every single-qubit gate."""

    rate_table: ThetaScaledErrorRateTable = Field(default_factory=ThetaScaledErrorRateTable)
    """Per-component depolarizing rates, scaled by the gate's rotation angle."""

    @classmethod
    def from_error_metrics(cls: type[Self], error_metrics: ErrorMetrics) -> Self:
        """Build the channel from the ``prx_gate_error`` metric.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            A channel covering the components of ``prx_gate_error``, missing values taken as ``0.0``.

        """
        return cls(rate_table=cls.get_rate_table(error_metrics=error_metrics))

    @classmethod
    def get_rate_table(cls, error_metrics: ErrorMetrics) -> ThetaScaledErrorRateTable:
        """Extract the channel's rate table from the ``prx_gate_error`` metric.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            The ``prx_gate_error`` of each qubit, with ``0.0`` where it was not measured.

        """
        return ThetaScaledErrorRateTable.from_error_rates(error_metrics.prx_gate_error.to_dict(default=0.0))
