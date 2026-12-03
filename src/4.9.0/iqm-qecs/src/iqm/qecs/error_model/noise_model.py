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

"""Channel-based noise model for adding calibrated noise to Stim circuits."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
import copy
from dataclasses import dataclass
import logging
from typing import Any, Self

import numpy as np
import stim

from iqm.pulse.gates.u import CLIFFORDS_TO_EULER_DECOMPOSITION
from iqm.qecs.compiler.constants import (
    STIM_ANNOTATION_SET,
    STIM_MEASUREMENT_INSTRUCTIONS,
    STIM_RESET_INSTRUCTIONS,
    STIM_SINGLE_QUBIT_GATE_SET,
    STIM_TWO_QUBIT_GATE_SET,
)
from iqm.qecs.error_model.data import CRYSTAL54_ERROR_METRICS
from iqm.qecs.error_model.mechanisms.channel_scale import DISPLAY_NAMES, ChannelScaleMechanism
from iqm.qecs.error_model.mechanisms.idling_rate import IdlingRate, IdlingRateMechanism, is_coherence_channel
from iqm.qecs.error_model.mechanisms.mechanism import Mechanism
from iqm.qecs.error_model.noise_channel import GateType, NoiseChannel, Placement
from iqm.qecs.error_model.noise_channels import (
    IdlingNoiseChannel,
    QNDBitflipNoiseChannel,
    ReadoutFlipNoiseChannel,
    SQBDepolarizeNoiseChannel,
    TQBDepolarizeNoiseChannel,
)
from iqm.qecs.error_model.noise_rates import ComponentRate, MomentSignature, OpContext
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.qpu import CircuitLayout, FullQPU

logger = logging.getLogger(__name__)

IDLE_MARKER_GATE = "I"
"""Stim gate name standing for an idling qubit; a qubit with no gate in a tick is treated as this."""

IDLING_CHANNEL_TARGET_GROUPS: dict[str, frozenset[str]] = {
    "idling_no_gate": frozenset({IDLE_MARKER_GATE}),
    "sqb_idling": frozenset({"H", "X", "Y", "Z"}),
    "tqb_idling": frozenset({"CZ"}),
}
"""The idling channels :meth:`NoiseModel.with_default_noise_channels` builds, one per gate category.

Each name maps to the gates whose qubits that channel charges idling to, splitting the idle time a
single channel would otherwise report in one number: the qubits that ran nothing, those that ran a
single-qubit gate, and those that ran a two-qubit one. Taking a category away gives its share of the
logical error rate, so an :class:`~iqm.qecs.simulations.error_budget.ErrorBudget` attributes idling
to the operation it accumulated under rather than to idling as a whole.

The categories name the gates a transpiled memory circuit runs rather than every gate Stim defines,
so they partition that circuit's idling noise exactly.
"""


def _flush_noise_lines(buffer: list[tuple[str, Any, Any, str]], stim_circuit_lines: list[str]) -> None:
    """Format buffered noise tuples as stim text lines and append to *stim_circuit_lines*.

    Each line is tagged with the originating channel's name (stim's
    ``NAME[tag](...)`` syntax) so every injected noise line is traceable back to
    the channel that produced it. Clears *buffer*.
    """
    for name, targets, arg, tag in buffer:
        t_str = " ".join(str(t) for t in targets) if isinstance(targets, Iterable) else str(targets)
        a_str = ", ".join(str(a) for a in arg) if isinstance(arg, Iterable) else str(arg)
        stim_circuit_lines.append(f"{name}[{tag}]({a_str}) {t_str}")
    buffer.clear()


def _splice_before_lines(
    before_buffer: list[tuple[str, Any, Any, str]], stim_circuit_lines: list[str], moment_start: int
) -> None:
    """Splice ``BEFORE``-placement noise to the start of the current moment.

    The noise lands just after any leading annotations (e.g. ``QUBIT_COORDS``)
    so it sits ahead of the moment's gates but does not jump in front of
    coordinate declarations. Clears *before_buffer*.
    """
    if not before_buffer:
        return
    insert_at = moment_start
    while (
        insert_at < len(stim_circuit_lines)
        and stim_circuit_lines[insert_at].split("(")[0].split()[0] in STIM_ANNOTATION_SET
    ):
        insert_at += 1
    before_lines: list[str] = []
    _flush_noise_lines(before_buffer, before_lines)
    stim_circuit_lines[insert_at:insert_at] = before_lines


@dataclass(frozen=True)
class _ActiveChannels:
    """Enabled, non-zero-scale channels grouped once for a single ``add_noise`` pass."""

    by_gate: dict[GateType, list[NoiseChannel]]
    """Active channels keyed by the gate type they react to (every gate type present)."""
    needs_context: bool
    """Whether any enabled channel consults the moment for ``ContextOverride`` matches."""
    idle_needs_gate_tracking: bool
    """Whether any active idling channel has a ``gate_filter``."""

    @classmethod
    def build(cls: type[Self], channels: Sequence[NoiseChannel]) -> Self:
        """Group *channels*, dropping disabled or zero-scale sources. O(len(channels))."""
        by_gate: dict[GateType, list[NoiseChannel]] = {gate_type: [] for gate_type in GateType}
        for channel in channels:
            if channel.enabled and channel.scale != 0.0:
                by_gate[channel.action_rule.target_gate_type].append(channel)
        return cls(
            by_gate=by_gate,
            needs_context=any(channel.rate_table.has_contexts for channel in channels if channel.enabled),
            idle_needs_gate_tracking=any(m.action_rule.gate_filter for m in by_gate[GateType.IDLE]),
        )


class NoiseModel:
    """Holds a list of :class:`NoiseChannel` objects and injects them into circuits.

    Args:
        channels: Noise channels to inject. The sequence is copied into a new list, but the
            channel objects themselves are shared with the caller.
        use_dd_pulse: Whether idling noise uses the dynamical-decoupling (T2-echo)
            relaxation time instead of the bare T2.
        label: Human-readable name for this model. The factory methods set a descriptive
            one; assign to :attr:`label` to name a model you built or modified yourself.

    """

    DEFAULT_LABEL = "noise model"
    """:attr:`label` given to a model that was not named by its caller or by a factory method."""

    def __init__(
        self,
        channels: Sequence[NoiseChannel],
        use_dd_pulse: bool = False,
        label: str = DEFAULT_LABEL,
    ) -> None:
        self._channels: list[NoiseChannel] = list(channels)
        # TODO Channels with the same action rule are not merged.
        self._use_dd_pulse = use_dd_pulse
        self.label = label

    @classmethod
    def with_default_noise_channels(
        cls,
        error_metrics: ErrorMetrics,
        use_dd_pulse: bool = False,
        label: str = DEFAULT_LABEL,
    ) -> NoiseModel:
        """Create a noise model carrying the default noise channels.

        By default the model adds:

        - ``sqb_depolarize``, depolarizing noise after every single-qubit gate
        - ``tqb_depolarize``, depolarizing noise after every CZ and CX gate
        - ``readout_flip``, the assignment error carried on every measurement
        - ``readout_qnd``, the state flip a measurement leaves behind
        - one idling channel per gate type, so that idle time is reported separately for
          qubits that ran nothing, a single-qubit gate, or a two-qubit gate

        Args:
            error_metrics: Error metrics of the QPU the channels are built from.
            use_dd_pulse: Whether idling noise uses the dynamical-decoupling (T2-echo)
                relaxation time instead of the bare T2.
            label: Human-readable name for this model.

        Returns:
            A :class:`NoiseModel` holding the full default channel set.

        """
        return cls(
            [
                SQBDepolarizeNoiseChannel.from_error_metrics(error_metrics=error_metrics),
                TQBDepolarizeNoiseChannel.from_error_metrics(error_metrics=error_metrics),
                ReadoutFlipNoiseChannel.from_error_metrics(error_metrics=error_metrics),
                QNDBitflipNoiseChannel.from_error_metrics(error_metrics=error_metrics),
                *[
                    IdlingNoiseChannel.from_error_metrics(
                        error_metrics=error_metrics,
                        name=name,
                        gate_filter=gate_filter,
                    )
                    for name, gate_filter in IDLING_CHANNEL_TARGET_GROUPS.items()
                ],
            ],
            use_dd_pulse=use_dd_pulse,
            label=label,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        layout: CircuitLayout,
        chip_topology: Any,
        use_dd_pulse: bool = False,
    ) -> NoiseModel:
        """Build the default noise channel set from an EXA settings tree.

        Args:
            settings: EXA settings tree carrying the characterization observations.
            layout: Circuit layout in terms of qubit index.
            chip_topology: Chip topology used to resolve component metrics.
            use_dd_pulse: Whether to use dynamical decoupling for idling noise.

        Returns:
            A :class:`NoiseModel` built from the calibration derived from *settings*.

        """
        return cls.with_default_noise_channels(
            error_metrics=ErrorMetrics.from_settings(settings=settings, layout=layout, chip_topology=chip_topology),
            use_dd_pulse=use_dd_pulse,
        )

    @classmethod
    def from_error_metrics(
        cls,
        error_metrics: ErrorMetrics,
        use_dd_pulse: bool = False,
        label: str = "device_model",
    ) -> NoiseModel:
        """Build the default noise channel set from error metrics.

        Args:
            error_metrics: Error metrics of the QPU.
            use_dd_pulse: Whether to use dynamical decoupling for idling noise.
            label: Human-readable name for the returned model.

        Returns:
            A :class:`NoiseModel` holding the default channel set built from *error_metrics*.

        """
        return cls.with_default_noise_channels(error_metrics=error_metrics, use_dd_pulse=use_dd_pulse, label=label)

    @classmethod
    def from_mock(cls, layout: CircuitLayout, use_dd_pulse: bool = False) -> NoiseModel:
        """Build the default noise channel set from mock error metrics.

        Args:
            layout: Circuit layout in terms of qubit index.
            use_dd_pulse: Whether to use dynamical decoupling for idling noise.

        Returns:
            A :class:`NoiseModel` built from mock calibration for *layout*, labeled ``"mock"``.

        """
        return cls.with_default_noise_channels(
            error_metrics=ErrorMetrics.from_mock(layout_qpu=FullQPU.from_layout(layout)),
            use_dd_pulse=use_dd_pulse,
            label="mock",
        )

    @classmethod
    def from_example_error_metrics(cls, use_dd_pulse: bool = False) -> NoiseModel:
        """Build the default noise channel set from the packaged example error metrics.

        The metrics were exported from a real station, so the channels only carry rates for the
        components of that device. See :data:`~iqm.qecs.error_model.data.CRYSTAL54_ERROR_METRICS`
        for more documentation.

        Args:
            use_dd_pulse: Whether to use dynamical decoupling for idling noise.

        Returns:
            A :class:`NoiseModel` built from the example error metrics, labeled
            ``"example error metrics"``.

        """
        logger.info("Building a noise model from the packaged example error metrics.")

        return cls.with_default_noise_channels(
            error_metrics=CRYSTAL54_ERROR_METRICS,
            use_dd_pulse=use_dd_pulse,
            label="example error metrics",
        )

    @classmethod
    def uniform(cls, p: float, layout: CircuitLayout, use_dd_pulse: bool = False) -> NoiseModel:
        """Build a uniform depolarizing model using the same error rate ``p`` everywhere.

        Every single-qubit, two-qubit and measurement source uses ``p`` over the default noise channel set. The
        idling channels add no noise, since :meth:`.ErrorMetrics.uniform` carries no coherence times.

        Args:
            p: The uniform error rate applied to every component.
            layout: Circuit layout in terms of qubit index.
            use_dd_pulse: Whether to use dynamical decoupling for idling noise.

        Returns:
            A :class:`NoiseModel` with the default noise channel set over uniform per-component tables,
            labeled ``"uniform <p>"`` e.g. ``"uniform 3.16e-04"``.

        """
        return cls.with_default_noise_channels(
            error_metrics=ErrorMetrics.uniform(
                probability=p,
                layout_qpu=FullQPU.from_layout(layout),
            ),
            use_dd_pulse=use_dd_pulse,
            label=f"uniform {p:.2e}",
        )

    @property
    def channels(self) -> list[NoiseChannel]:
        """The model's noise channels, in insertion order.

        This is the model's own list, not a copy, but :meth:`remove_noise_channel` replaces it,
        so a reference taken before a removal goes stale.
        """
        return self._channels

    @property
    def use_dd_pulse(self) -> bool:
        """Whether idling noise uses the T2-echo relaxation time instead of the bare T2."""
        return self._use_dd_pulse

    @property
    def mechanisms(self) -> tuple[Mechanism, ...]:
        """The mechanisms this model carries: the two coherence rates, then one per other channel.

        Derived from the channels, so a new one gets a mechanism with nothing here edited. The
        coherence channels are gathered into two rather than one each by :func:`is_coherence_channel`.
        """
        coherence: tuple[Mechanism, ...] = (
            IdlingRateMechanism(name="p_1", display="relaxation", rate=IdlingRate.RELAXATION),
            IdlingRateMechanism(name="p_phi", display="dephasing", rate=IdlingRate.DEPHASING),
        )
        scales = tuple(
            ChannelScaleMechanism(name=channel.name, display=DISPLAY_NAMES.get(channel.name, channel.name))
            for channel in self._channels
            if channel.enabled and not is_coherence_channel(channel)
        )
        return (*coherence, *scales)

    def _one_noise_channel(self, channel_name: str) -> NoiseChannel:
        """Return the channel named *channel_name*, or raise :class:`KeyError` if absent.

        The per-name methods below go through this so a wrong name is reported with the name in
        the message, rather than as an ``IndexError`` from indexing an empty list.
        """
        channels = self.get_noise_channels(channel_name)
        if not channels:
            raise KeyError(channel_name)
        return channels[0]

    def get_noise_channels(self, channel_name: str) -> list[NoiseChannel]:
        """Return every channel named *channel_name*, in insertion order; empty when none is.

        Several channels can share a name while differing in placement or gate filter, so this
        returns all of them rather than a single match, as
        :meth:`get_noise_channels_by_gate_type` does for a gate type.

        Args:
            channel_name: Name of the channels to return.

        """
        return [channel for channel in self._channels if channel.name == channel_name]

    def get_noise_channels_by_gate_type(self, gate_type: GateType) -> list[NoiseChannel]:
        """Return every channel targeting *gate_type*, in insertion order; empty when none does.

        Several channels can share a gate type while differing in placement or gate filter,
        so this returns all of them rather than a single match.

        Args:
            gate_type: Target gate type of the channels to return.

        """
        return [channel for channel in self._channels if channel.action_rule.target_gate_type is gate_type]

    def add_noise_channel(self, channel: NoiseChannel) -> None:
        """Add a channel to the model.

        If a channel with the *same action rule* already exists, the two are
        merged. Non-additive rates (e.g. idling, derived from T1/T2 and not summable)
        cannot be merged: the existing channel is replaced by the new one and a
        warning is logged.

        Args:
            channel: Channel to add or merge.

        """
        for index, existing in enumerate(self._channels):
            if existing.action_rule == channel.action_rule:
                if not existing.rate_table.additive:
                    logger.warning(
                        "Replacing non-additive channel %r with %r (%s rates cannot be merged).",
                        existing.name,
                        channel.name,
                        type(existing.rate_table).__name__,
                    )
                    self._channels[index] = channel
                else:
                    self._channels[index] = existing + channel
                return
        self._channels.append(channel)

    def remove_noise_channel(self, channel_name: str) -> None:
        """Drop every channel named *channel_name*; a no-op when none matches."""
        self._channels = [channel for channel in self._channels if channel.name != channel_name]

    def enable_noise_channel(self, channel_name: str) -> None:
        """Re-enable a channel so it injects noise again."""
        self._one_noise_channel(channel_name).enabled = True

    def disable_noise_channel(self, channel_name: str) -> None:
        """Keep a channel in the model but stop it injecting noise."""
        self._one_noise_channel(channel_name).enabled = False

    def scale_noise_channel(self, channel_name: str, scale: float) -> None:
        """Multiply a channel's resolved rates by *scale*; ``0.0`` silences it like disabling."""
        self._one_noise_channel(channel_name).scale = scale

    def get_noise_rate(self, channel_name: str, component: tuple[int, ...]) -> float | tuple[float, ...]:
        """Return the raw stored rate of *component* for *channel_name* (no resolve-time scaling or context)."""
        return self._one_noise_channel(channel_name).rate_table.entries[tuple(component)].value

    def set_noise_rate(self, channel_name: str, component: tuple[int, ...], value: float | tuple[float, ...]) -> None:
        """Set the raw stored rate of *component* for *channel_name*, validated as at construction."""
        self._one_noise_channel(channel_name).rate_table.set_rate(tuple(component), value)

    def copy(self) -> NoiseModel:
        """Return a deep copy, so its channels and rate tables can be tuned independently."""
        return copy.deepcopy(self)

    def add_noise(
        self,
        circuit: stim.Circuit,
        layout: CircuitLayout,
        tick_durations: list[float] | None = None,
    ) -> stim.Circuit:
        """Add noise to a noiseless Stim circuit. It first strips any existing noise from the circuit."""
        # Layout maps stim indices to qubit names, the first element being stim index zero.
        active = _ActiveChannels.build(self._channels)
        if tick_durations is None:
            tick_durations = self._compute_tick_durations(circuit, layout)
        stim_circuit_lines: list[str] = []
        all_qubits = set(range(circuit.num_qubits))
        self._process_block(
            circuit.without_noise(), stim_circuit_lines, tick_durations, layout, all_qubits, set(), active
        )
        self._emit_start_noise(all_qubits, stim_circuit_lines, layout, active)
        return stim.Circuit("\n".join(stim_circuit_lines))

    def _emit_start_noise(
        self,
        qubits: set[int],
        stim_circuit_lines: list[str],
        layout: CircuitLayout,
        active: _ActiveChannels,
    ) -> None:
        """Emit the :attr:`GateType.START` channels once on every qubit after the leading coordinate annotations."""
        buffer: list[tuple[str, Any, Any, str]] = []
        ctx = OpContext(None, layout, 0.0, None, self._use_dd_pulse)
        for channel in active.by_gate[GateType.START]:
            for qubit in sorted(qubits):
                rate = channel.rate_table.resolve(layout.locus(qubit), ctx)
                if rate is not None and (rate := rate.scale_rate(channel.scale)).is_nonzero():
                    buffer.append((channel.action_rule.channel, qubit, rate.value, channel.name))
        _splice_before_lines(buffer, stim_circuit_lines, 0)

    def _process_block(
        self,
        circuit: stim.Circuit,
        stim_circuit_lines: list[str],
        tick_durations: list[float],
        layout: CircuitLayout,
        all_qubits: set[int],
        measured: set[int],
        active: _ActiveChannels,
    ) -> None:
        """Walk *circuit* instruction-by-instruction, emitting gate + noise lines.

        A *block* is one instruction sequence processed as a unit: either the whole
        circuit or the body of a ``REPEAT``, whose body is handled by a recursive call
        so its noise is written once inside ``REPEAT { ... }`` instead of being unrolled
        per repetition. A block owns its own slice of *tick_durations* and starts with
        empty measured-qubit and per-tick gate tracking, since a repeated body cannot
        inherit state from the iteration before it.
        """
        tick_index = 0
        buffer: list[tuple[str, Any, Any, str]] = []
        before_buffer: list[tuple[str, Any, Any, str]] = []
        moment_start = len(stim_circuit_lines)
        # Instructions since the last TICK, i.e. operations that execute at the same time;
        # only buffered when a channel needs the moment as context.
        moment: list[stim.CircuitInstruction] | None = [] if active.needs_context else None
        # Qubits touched by each gate name since the last TICK; only tracked when an
        # idling channel filters idle qubits by the gates that ran on them.
        tick_active: dict[str, set[int]] = {}

        for inst in circuit:
            if isinstance(inst, stim.CircuitRepeatBlock):
                if moment is not None:
                    self._process_moment(moment, stim_circuit_lines, buffer, before_buffer, layout, measured, active)
                    moment = []
                _flush_noise_lines(buffer, stim_circuit_lines)
                _splice_before_lines(before_buffer, stim_circuit_lines, moment_start)

                body = inst.body_copy()
                body_tick_count = sum(
                    1 for i in body.flattened() if isinstance(i, stim.CircuitInstruction) and i.name == "TICK"
                )
                body_durations = tick_durations[tick_index : tick_index + body_tick_count]
                body_lines: list[str] = []
                self._process_block(body, body_lines, body_durations, layout, all_qubits, set(), active)
                stim_circuit_lines.append(f"REPEAT {inst.repeat_count} {{")
                stim_circuit_lines.extend(body_lines)
                stim_circuit_lines.append("}")
                tick_index += body_tick_count * inst.repeat_count
                measured.clear()
                tick_active.clear()
                moment_start = len(stim_circuit_lines)
                continue

            if inst.name == "TICK":
                if moment is not None:
                    self._process_moment(moment, stim_circuit_lines, buffer, before_buffer, layout, measured, active)
                    moment = []
                if tick_index < len(tick_durations):
                    duration = tick_durations[tick_index]
                    if duration > 0:
                        self._collect_idling(all_qubits - measured, duration, layout, buffer, active, tick_active)
                    tick_index += 1
                _flush_noise_lines(buffer, stim_circuit_lines)
                _splice_before_lines(before_buffer, stim_circuit_lines, moment_start)
                measured.clear()
                tick_active.clear()
                stim_circuit_lines.append("TICK")
                moment_start = len(stim_circuit_lines)
                continue

            if active.idle_needs_gate_tracking:
                self._track_active(inst, tick_active)
            if moment is not None:
                moment.append(inst)
            else:
                self._emit(inst, stim_circuit_lines, buffer, before_buffer, layout, None, measured, active)

        if moment is not None:
            self._process_moment(moment, stim_circuit_lines, buffer, before_buffer, layout, measured, active)
        _splice_before_lines(before_buffer, stim_circuit_lines, moment_start)

    def _process_moment(
        self,
        moment: list[stim.CircuitInstruction],
        stim_circuit_lines: list[str],
        buffer: list[tuple[str, Any, Any, str]],
        before_buffer: list[tuple[str, Any, Any, str]],
        layout: CircuitLayout,
        measured: set[int],
        active: _ActiveChannels,
    ) -> None:
        """Emit one moment (instructions between two TICKs, executing at the same time) with its context."""
        if not moment:
            return
        signature = self._moment_signature(moment)
        for inst in moment:
            self._emit(inst, stim_circuit_lines, buffer, before_buffer, layout, signature, measured, active)

    @staticmethod
    def _moment_signature(moment: list[stim.CircuitInstruction]) -> MomentSignature:
        """Build the :data:`MomentSignature` describing what runs in one moment."""
        signature: set[tuple[str, frozenset[int]]] = set()
        for inst in moment:
            name = inst.name
            if name in STIM_TWO_QUBIT_GATE_SET:
                for group in inst.target_groups():
                    signature.add((name, frozenset(t.qubit_value for t in group)))
            elif name in STIM_SINGLE_QUBIT_GATE_SET | STIM_MEASUREMENT_INSTRUCTIONS | STIM_RESET_INSTRUCTIONS:
                for target in inst.targets_copy():
                    if target.qubit_value is not None:
                        signature.add((name, frozenset((target.qubit_value,))))
        return frozenset(signature)

    @staticmethod
    def _track_active(inst: stim.CircuitInstruction, tick_active: dict[str, set[int]]) -> None:
        """Record the qubits *inst* acts on, under its gate name in *tick_active*.

        Only single-/two-qubit gates and resets are tracked; measurement qubits are
        handled separately via the ``measured`` set. Used to let idling channels skip
        qubits that ran a gate outside their ``gate_filter`` this tick.
        """
        name = inst.name
        if name in STIM_TWO_QUBIT_GATE_SET:
            for group in inst.target_groups():
                tick_active.setdefault(name, set()).update(t.qubit_value for t in group)
        elif name in STIM_SINGLE_QUBIT_GATE_SET or name in STIM_RESET_INSTRUCTIONS:
            for target in inst.targets_copy():
                if target.qubit_value is not None:
                    tick_active.setdefault(name, set()).add(target.qubit_value)

    def _emit(
        self,
        inst: stim.CircuitInstruction,
        stim_circuit_lines: list[str],
        buffer: list[tuple[str, Any, Any, str]],
        before_buffer: list[tuple[str, Any, Any, str]],
        layout: CircuitLayout,
        signature: MomentSignature | None,
        measured: set[int],
        active: _ActiveChannels,
    ) -> None:
        """Emit one instruction plus its noise contributions."""
        name = inst.name

        if name in STIM_MEASUREMENT_INSTRUCTIONS:
            self._emit_measurement(inst, stim_circuit_lines, buffer, before_buffer, layout, signature, measured, active)
            return

        stim_circuit_lines.append(str(inst))

        if name in STIM_TWO_QUBIT_GATE_SET:
            channels = active.by_gate[GateType.TWO_QUBIT]
        elif name in STIM_SINGLE_QUBIT_GATE_SET:
            channels = active.by_gate[GateType.SINGLE_QUBIT]
        elif name in STIM_RESET_INSTRUCTIONS:
            channels = active.by_gate[GateType.RESET]
        else:
            return

        theta_multiplier: float | None = None
        if name in STIM_SINGLE_QUBIT_GATE_SET:
            decomposition = CLIFFORDS_TO_EULER_DECOMPOSITION.get(name.lower())
            theta_multiplier = decomposition[0] / np.pi if decomposition else None
        ctx = OpContext(inst, layout, 0.0, signature, self._use_dd_pulse, theta_multiplier)
        for channel in channels:
            gate_filter = channel.action_rule.gate_filter
            if gate_filter and name not in gate_filter:
                continue
            target = before_buffer if channel.action_rule.placement is Placement.BEFORE else buffer
            self._collect_gate_noise(channel, inst, target, layout, ctx)

    def _collect_gate_noise(
        self,
        channel: NoiseChannel,
        inst: stim.CircuitInstruction,
        buffer: list[tuple[str, Any, Any, str]],
        layout: CircuitLayout,
        ctx: OpContext,
    ) -> None:
        """Resolve per-target noise rates and append them to *buffer*."""
        table = channel.rate_table
        stim_channel = channel.action_rule.channel

        if channel.arity == 2:
            for group in inst.target_groups():
                first, second = group[0].qubit_value, group[1].qubit_value
                component = layout.locus(first, second)
                rate = table.resolve(component, ctx)
                if rate is None:
                    continue
                rate = rate.scale_rate(channel.scale)
                if rate.is_nonzero():
                    buffer.append((stim_channel, [first, second], rate.value, channel.name))
        else:
            for target in inst.targets_copy():
                value = target.qubit_value
                if value is None:
                    continue
                rate = table.resolve(layout.locus(value), ctx)
                if rate is None:
                    continue
                rate = rate.scale_rate(channel.scale)
                if rate.is_nonzero():
                    buffer.append((stim_channel, value, rate.value, channel.name))

    @staticmethod
    def _append_meas_noise(
        channels: list[NoiseChannel],
        name: str,
        value: int,
        component: tuple[int, ...],
        ctx: OpContext,
        buffer: list[tuple[str, Any, Any, str]],
    ) -> None:
        """Append resolved, scaled noise for *value* from measurement *channels* to *buffer*."""
        for channel in channels:
            gate_filter = channel.action_rule.gate_filter
            if gate_filter and name not in gate_filter:
                continue
            resolved = channel.rate_table.resolve(component, ctx)
            if resolved is None:
                continue
            resolved = resolved.scale_rate(channel.scale)
            if resolved.is_nonzero():
                buffer.append((channel.action_rule.channel, value, resolved.value, channel.name))

    def _emit_measurement(
        self,
        inst: stim.CircuitInstruction,
        stim_circuit_lines: list[str],
        buffer: list[tuple[str, Any, Any, str]],
        before_buffer: list[tuple[str, Any, Any, str]],
        layout: CircuitLayout,
        signature: MomentSignature | None,
        measured: set[int],
        active: _ActiveChannels,
    ) -> None:
        """Format measurement instructions with flip rates as strings."""
        name = inst.name
        measurement_channels = active.by_gate[GateType.MEASUREMENT]
        meas_before = [m for m in measurement_channels if m.action_rule.placement is Placement.BEFORE]
        flip_channels = [m for m in measurement_channels if m.action_rule.placement is Placement.AT_GATE]
        meas_after = [m for m in measurement_channels if m.action_rule.placement is Placement.AFTER]
        ctx = OpContext(inst, layout, 0.0, signature, self._use_dd_pulse)
        base_tag = inst.tag

        for target in inst.targets_copy():
            value = target.qubit_value
            if value is None:
                continue
            component = layout.locus(value)

            self._append_meas_noise(meas_before, name, value, component, ctx, before_buffer)

            flip: ComponentRate | None = None
            flip_sources: list[str] = []
            for channel in flip_channels:
                gate_filter = channel.action_rule.gate_filter
                if gate_filter and name not in gate_filter:
                    continue
                resolved = channel.rate_table.resolve(component, ctx)
                if resolved is None:
                    continue
                scaled = resolved.scale_rate(channel.scale)
                flip = scaled if flip is None else flip.sum_rates(scaled)
                flip_sources.append(channel.name)

            tag = ",".join(part for part in (base_tag, *flip_sources) if part)
            tag_str = f"[{tag}]" if tag else ""
            arg_str = f"({flip.value})" if flip is not None else ""
            stim_circuit_lines.append(f"{name}{tag_str}{arg_str} {value}")

            self._append_meas_noise(meas_after, name, value, component, ctx, buffer)
            measured.add(value)

    def _collect_idling(
        self,
        qubits: set[int],
        duration: float,
        layout: CircuitLayout,
        buffer: list[tuple[str, Any, Any, str]],
        active: _ActiveChannels,
        tick_active: dict[str, set[int]],
    ) -> None:
        """Collect idle T1/T2 noise for the idle qubits in the tick.

        *qubits* is the tick's non-measured qubit set. With no ``gate_filter`` every
        qubit in *qubits* idles. With a ``gate_filter`` only qubits that ran a gate
        named in the filter idle; a qubit with no gate this tick counts as an implicit
        identity (``IDLE_MARKER_GATE``), so it idles only when that name is in the filter.
        """
        ctx = OpContext(None, layout, duration, None, self._use_dd_pulse)
        for channel in active.by_gate[GateType.IDLE]:
            table = channel.rate_table
            stim_channel = channel.action_rule.channel
            gate_filter = channel.action_rule.gate_filter
            if gate_filter:
                included: set[int] = set()
                gated: set[int] = set()
                for name, active_qubits in tick_active.items():
                    gated |= active_qubits
                    if name in gate_filter:
                        included |= active_qubits
                if IDLE_MARKER_GATE in gate_filter:
                    # Qubits with no gate this tick are implicit identities.
                    included |= qubits - gated
                channel_qubits = qubits & included
            else:
                channel_qubits = qubits
            for qubit in sorted(channel_qubits):
                rate = table.resolve(layout.locus(qubit), ctx)
                if rate is None:
                    continue
                rate = rate.scale_rate(channel.scale)
                if rate.is_nonzero():
                    buffer.append((stim_channel, qubit, rate.value, channel.name))

    def _compute_tick_durations(self, circuit: stim.Circuit, layout: CircuitLayout) -> list[float]:
        """Derive each tick's duration from the idling channel's timing table.

        A tick lasts as long as its slowest instruction, which is what idle qubits
        in that tick relax for.
        """
        # Several idling channels may coexist; the first one's timing table sets the durations.
        idling = next(iter(self.get_noise_channels_by_gate_type(GateType.IDLE)), None)
        timing = idling.timing if idling is not None and idling.timing else {}
        durations: list[float] = []
        current_max = 0.0
        for inst in circuit.flattened():
            # TODO Handle the repeat block directly.
            if inst.name == "TICK":
                durations.append(current_max)
                current_max = 0.0
                continue
            if inst.name in STIM_ANNOTATION_SET or inst.name in STIM_RESET_INSTRUCTIONS:
                # TODO Reset duration is ignored.
                continue
            current_max = max(current_max, self._instruction_duration(inst, layout, timing))
        return durations

    @staticmethod
    def _instruction_duration(
        inst: stim.CircuitInstruction,
        layout: CircuitLayout,
        timing: Mapping[str, Mapping[tuple[int, ...], float]],
    ) -> float:
        """Look up *inst*'s longest per-component duration in *timing*, or 0.0 when uncalibrated."""
        name = inst.name
        if name in STIM_TWO_QUBIT_GATE_SET:
            max_dur = 0.0
            duration_metric = "cz_duration" if name in ("CZ", "CX") else f"{name}_duration"
            for group in inst.target_groups():
                component = layout.locus(group[0].qubit_value, group[1].qubit_value)
                max_dur = max(max_dur, timing.get(duration_metric, {}).get(component, 0.0))
            return max_dur
        if name in STIM_SINGLE_QUBIT_GATE_SET:
            max_dur = 0.0
            for target in inst.targets_copy():
                max_dur = max(max_dur, timing.get("prx_duration", {}).get(layout.locus(target.qubit_value), 0.0))
            return max_dur
        if name in STIM_MEASUREMENT_INSTRUCTIONS:
            max_dur = 0.0
            for target in inst.targets_copy():
                max_dur = max(max_dur, timing.get("measure_duration", {}).get(layout.locus(target.qubit_value), 0.0))
            return max_dur
        return 0.0

    def __repr__(self) -> str:
        """List each channel's name and action rule, one per line, tagged with :attr:`label`."""
        name = f"{type(self).__name__}[{self.label}]"
        if not self._channels:
            return f"{name}()"
        entries = "".join(f"\n  {channel.name}: {channel.action_rule!r}," for channel in self._channels)
        return f"{name}({entries}\n)"


def resolve_noise_model(
    error_metrics: ErrorMetrics | None,
    noise_model: NoiseModel | None,
    build: Callable[[ErrorMetrics], NoiseModel],
) -> NoiseModel:
    """Return a noise model from exactly one of its two sources.

    Args:
        error_metrics: Error metrics to build the noise model from, with ``build``.
        noise_model: Noise model to use as is.
        build: Builds the noise model from ``error_metrics``.

    Returns:
        ``noise_model`` if given, otherwise ``build(error_metrics)``.

    Raises:
        ValueError: If both or neither of ``error_metrics`` and ``noise_model`` are given.

    """
    if error_metrics is not None and noise_model is not None:
        raise ValueError(
            "Pass either error_metrics or noise_model, not both: the noise model would be built from the "
            "error metrics, so the two could disagree."
        )
    if noise_model is not None:
        return noise_model
    if error_metrics is None:
        raise ValueError("Pass error_metrics or noise_model to define the noise of the circuit.")
    return build(error_metrics)
