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

"""Post-measurement QND bit-flip noise channel."""

from typing import Self

from pydantic import Field

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_rates import ErrorRateTable
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics


class QNDBitflipNoiseChannel(NoiseChannel[ErrorRateTable]):
    """Post-measurement QND bit-flip noise, applied after every measurement."""

    name: str = "readout_qnd"
    """Identifier of the channel."""

    description: str = "Post-measurement QND bit-flip."
    """Human-readable summary of the physical error this channel models."""

    arity: int = 1
    """Number of qubits the channel acts on."""

    action_rule: ActionRule = Field(
        default_factory=lambda: ActionRule(Placement.AFTER, GateType.MEASUREMENT, "X_ERROR")
    )
    """Emits ``X_ERROR`` after every measurement."""

    @classmethod
    def from_error_metrics(cls: type[Self], error_metrics: ErrorMetrics) -> Self:
        """Build the channel from the ``qnd_error`` metric.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            A channel whose rate is the mean of each component's two QND error values, skipping the
            components without QND data.

        """
        return cls(rate_table=cls.get_rate_table(error_metrics=error_metrics))

    @classmethod
    def get_rate_table(cls, error_metrics: ErrorMetrics) -> ErrorRateTable:
        """Extract the channel's rate table from the ``qnd_error`` metric.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            The mean of the ground- and excited-state QND errors of each qubit.

        """
        return ErrorRateTable.from_error_rates(
            {locus: float(sum(value)) / 2 for locus, value in error_metrics.qnd_error.to_dict().items()}
        )
