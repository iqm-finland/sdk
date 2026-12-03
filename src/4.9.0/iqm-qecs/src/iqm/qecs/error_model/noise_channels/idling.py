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

"""Idle T1/T2 relaxation noise channel."""

from typing import Self

from pydantic import Field

from iqm.qecs.error_model.noise_channel import ActionRule, GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_rates import ErrorRateTable, IdlingErrorRateTable, IdlingParams
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics, GateCalibrationDataModel


class IdlingNoiseChannel(NoiseChannel[IdlingErrorRateTable]):
    """Idle T1/T2 relaxation noise, applied after every idle period."""

    name: str = "idling"
    """Identifier of the channel."""

    description: str = "Idle T1/T2 relaxation (PAULI_CHANNEL_1)."
    """Human-readable summary of the physical error this channel models."""

    arity: int = 1
    """Number of qubits the channel acts on."""

    action_rule: ActionRule = Field(
        default_factory=lambda: ActionRule(Placement.AFTER, GateType.IDLE, "PAULI_CHANNEL_1")
    )
    """Emits ``PAULI_CHANNEL_1`` after every idle period."""

    rate_table: IdlingErrorRateTable = Field(default_factory=IdlingErrorRateTable)
    """Per-component coherence times the Pauli rates are derived from."""

    @classmethod
    def from_error_metrics(
        cls: type[Self],
        error_metrics: ErrorMetrics,
        name: str = "idling",
        gate_filter: frozenset[str] | None = None,
    ) -> Self:
        """Build the channel from the coherence-time tables.

        Args:
            error_metrics: Error metrics of the QPU.
            name: Identifier of the channel. Naming it at construction is what lets one set of error metrics
                build several idling channels, one per gate category.
            gate_filter: Gate names whose qubits count as idling for this channel. ``None``, the
                default of :class:`~iqm.qecs.error_model.noise_channel.ActionRule`, takes every
                idle qubit regardless of what ran that tick.

        Returns:
            A channel covering the components of ``t1_time`` that have a relaxation time, defaulting a
            missing ``t2_time`` to ``2 * t1`` and a missing ``t2_echo_time`` to ``t2``, and carrying every
            ``*_duration`` table as channel timing.

        """
        return cls(
            name=name,
            rate_table=cls.get_rate_table(error_metrics=error_metrics),
            timing=cls.get_timing(error_metrics=error_metrics) or None,
            action_rule=ActionRule(
                Placement.AFTER,
                GateType.IDLE,
                "PAULI_CHANNEL_1",
                gate_filter=gate_filter,
            ),
        )

    @classmethod
    def get_rate_table(cls, error_metrics: ErrorMetrics) -> IdlingErrorRateTable:
        """Extract the channel's rate table from the coherence-time metrics.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            The error rate table for an idling noise channel.

        """
        t2_time = error_metrics.t2_time.to_dict()
        t2_echo_time = error_metrics.t2_echo_time.to_dict()

        return IdlingErrorRateTable.from_error_rates(
            {
                component: IdlingParams(
                    t1=t1,
                    t2=(t2 := t2_time.get(component, 2 * t1)),
                    t2_echo=t2_echo_time.get(component, t2),
                )
                for component, t1 in error_metrics.t1_time.to_dict().items()
            }
        )

    @classmethod
    def get_timing(cls, error_metrics: ErrorMetrics) -> dict[str, dict[tuple[int, ...], float]]:
        """Extract the timing information from the error metrics.

        Args:
            error_metrics: Error metrics of the QPU.

        Returns:
            The per-component timing metrics. Components without a measured duration (``None``), e.g. couplers
            that have no move gate, are left out.

        """
        durations: dict[str, dict[tuple[int, ...], float]] = {
            name: {ErrorRateTable._locus_key(locus): duration for locus, duration in metric.to_dict().items()}
            for name in GateCalibrationDataModel.metric_names()
            if name.endswith("_duration")
            for metric in [getattr(error_metrics, name)]
        }

        return {name: measured for name, measured in durations.items() if measured}
