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

"""Readout assignment-flip noise channel."""

from typing import Self

from pydantic import Field

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_rates import FlipParams, MeasurementFlipErrorRateTable
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics


class ReadoutFlipNoiseChannel(NoiseChannel[MeasurementFlipErrorRateTable]):
    """Readout assignment-flip noise, carried as the measurement's own argument."""

    name: str = "readout_flip"
    """Identifier of the channel."""

    description: str = "Readout assignment-flip on measurement."
    """Human-readable summary of the physical error this channel models."""

    arity: int = 1
    """Number of qubits the channel acts on."""

    action_rule: ActionRule = Field(default_factory=lambda: ActionRule(Placement.AT_GATE, GateType.MEASUREMENT, ""))
    """Carried as the measurement's own argument, so no separate Stim channel is emitted."""

    rate_table: MeasurementFlipErrorRateTable = Field(default_factory=MeasurementFlipErrorRateTable)
    """Per-component assignment-flip probabilities, separately for mid-round and final measurements."""

    @classmethod
    def from_error_metrics(cls: type[Self], error_metrics: ErrorMetrics) -> Self:
        """Build the channel from the ``e_error``/``g_error`` tables.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            A channel covering the components of ``e_error``, missing values taken as ``0.0``, falling back
            to the mid-round rates for components without an ``e_error_final``/``g_error_final`` entry.

        """
        return cls(rate_table=cls.get_rate_table(error_metrics=error_metrics))

    @classmethod
    def get_rate_table(cls, error_metrics: ErrorMetrics) -> MeasurementFlipErrorRateTable:
        """Extract the channel's rate table from the ``e_error``/``g_error`` error_metrics.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            The assignment errors of every component, the terminal-measurement ones falling back to the
            mid-circuit ones where not measured.

        """
        e_error = error_metrics.e_error.to_dict(default=0.0)
        g_error = error_metrics.g_error.to_dict(default=0.0)
        e_error_final = error_metrics.e_error_final.to_dict()
        g_error_final = error_metrics.g_error_final.to_dict()
        components = error_metrics.qpu.components

        return MeasurementFlipErrorRateTable.from_error_rates(
            {
                component: FlipParams(
                    e=e_error[component],
                    g=g_error[component],
                    e_final=e_error_final.get(component, e_error[component]),
                    g_final=g_error_final.get(component, g_error[component]),
                )
                for component in components
            }
        )
