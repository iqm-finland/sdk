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

"""Noise channel definitions: which channel to inject, where, and for which gate type."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field

from iqm.qecs.error_model.noise_rates import ErrorRateTable

ErrorRateTableT = TypeVar("ErrorRateTableT", bound=ErrorRateTable)
"""Type of :class:`.ErrorRateTable` a :class:`NoiseChannel` stores its rates in."""


class Placement(StrEnum):
    """Where a channel's noise is placed relative to the gate."""

    BEFORE = "before"
    """Channel appended before the gate."""
    AFTER = "after"
    """Channel appended after the gate."""
    AT_GATE = "at_gate"
    """Noise carried as the gate's own argument (e.g. measurement assignment error)."""


class GateType(StrEnum):
    """Category of noiseless operation a channel reacts to."""

    SINGLE_QUBIT = "single_qubit"
    """Any gate in `iqm.qecs.compiler.constants.STIM_SINGLE_QUBIT_GATES`."""
    TWO_QUBIT = "two_qubit"
    """Any gate in `iqm.qecs.compiler.constants.STIM_TWO_QUBIT_GATES`."""
    MEASUREMENT = "measurement"
    """Any measurement instruction."""
    RESET = "reset"
    """Any reset instruction."""
    IDLE = "idle"
    """Any idling time. Calculated per TICK for every qubit."""
    START = "start"
    """The start of the circuit, once for every qubit, before its first instruction, whatever the placement."""


@dataclass
class ActionRule:
    """Describes where a noise channel injects noise and which Stim channel it emits."""

    placement: Placement
    """Where the noise is placed relative to the gate."""

    target_gate_type: GateType
    """Category of noiseless operation this rule reacts to."""

    channel: str = ""
    """Stim channel name to emit. Empty for :attr:`Placement.AT_GATE`, where the noise is
    carried as the gate's own argument rather than as a separate channel."""

    gate_filter: frozenset[str] | None = None
    """Restrict the rule to these gate names. ``None`` applies it to every gate of
    :attr:`target_gate_type`."""

    def __repr__(self) -> str:
        """Compact one-line summary: target, placement, channel and any gate filter."""
        parts = [
            f"target={self.target_gate_type}",
            f"placement={self.placement}",
            *([f"channel={self.channel}"] if self.channel else []),
            *([f"gate_filter={{{', '.join(sorted(self.gate_filter))}}}"] if self.gate_filter else []),
        ]
        return f"ActionRule({', '.join(parts)})"


class NoiseChannel(BaseModel, Generic[ErrorRateTableT]):
    """One self-contained noise source, parameterized by the kind of rate table it carries."""

    name: str
    """Identifier of the channel, used when merging and reporting channels."""

    description: str
    """Human-readable summary of the physical error this channel models."""

    arity: int
    """Number of qubits the channel acts on."""

    action_rule: ActionRule
    """Where the noise is injected and which Stim channel is emitted."""

    enabled: bool = True
    """Whether the channel is applied. Disabled channels are kept but inject no noise."""

    scale: float = 1.0
    """Multiplier applied to each rate after it is resolved from :attr:`rate_table`; the table itself is unscaled."""

    timing: dict[str, dict[tuple[int, ...], float]] | None = None
    """Per-gate durations used by duration-dependent channels, keyed by duration metric name
    (e.g. ``"prx_duration"``) and qubit tuple. ``None`` for channels whose rates do not depend on timing."""

    rate_table: Annotated[ErrorRateTableT, Field(default_factory=ErrorRateTable)]
    """Error rates carried by this channel."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def __add__(self, other: NoiseChannel[ErrorRateTableT]) -> NoiseChannel[ErrorRateTableT]:
        """Merge two channels with the *same* action rule, summing rates component-wise.

        The result is a plain :class:`NoiseChannel` (not a subclass) that keeps ``enabled`` and ``scale``
        of ``self`` and ignores those of ``other``.
        """
        if not isinstance(other, NoiseChannel):
            return NotImplemented
        if self.action_rule != other.action_rule:
            raise ValueError(f"Cannot add {type(self).__name__} instances with different action rules.")
        if self.arity != other.arity:
            raise ValueError(
                f"Cannot add {type(self).__name__} instances with different arity: {self.arity} vs {other.arity}."
            )
        return NoiseChannel(
            name=f"{self.name} + {other.name}" if self.name != other.name else self.name,
            description=(
                f"{self.description} + {other.description}"
                if self.description != other.description
                else self.description
            ),
            arity=self.arity,
            action_rule=self.action_rule,
            rate_table=self.rate_table + other.rate_table,
            enabled=self.enabled,
            scale=self.scale,
            timing=self.timing or other.timing,
        )
