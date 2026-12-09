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

"""Two-qubit gate depolarizing noise channel."""

from typing import Self

from pydantic import Field

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_rates import ErrorRateTable
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics


class TQBDepolarizeNoiseChannel(NoiseChannel[ErrorRateTable]):
    """Two-qubit gate depolarizing noise, applied after every ``CZ`` or ``CX`` gate."""

    name: str = "tqb_depolarize"
    """Identifier of the channel."""

    description: str = "Two-qubit gate depolarizing noise."
    """Human-readable summary of the physical error this channel models."""

    arity: int = 2
    """Number of qubits the channel acts on."""

    action_rule: ActionRule = Field(
        default_factory=lambda: ActionRule(
            Placement.AFTER, GateType.TWO_QUBIT, "DEPOLARIZE2", gate_filter=frozenset({"CZ", "CX"})
        )
    )
    """Emits ``DEPOLARIZE2`` after every ``CZ`` or ``CX`` gate."""

    @classmethod
    def from_error_metrics(cls: type[Self], error_metrics: ErrorMetrics) -> Self:
        """Build the channel from the ``cz_gate_error`` metric.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            A channel covering the components of ``cz_gate_error``, missing values taken as ``0.0``.

        """
        return cls(rate_table=cls.get_rate_table(error_metrics=error_metrics))

    @classmethod
    def get_rate_table(cls, error_metrics: ErrorMetrics) -> ErrorRateTable:
        """Extract the channel's rate table from the ``cz_gate_error`` metric.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            The ``cz_gate_error`` of each pair, with ``0.0`` where it was not measured.

        """
        return ErrorRateTable.from_error_rates(error_metrics.cz_gate_error.to_dict(default=0.0))
