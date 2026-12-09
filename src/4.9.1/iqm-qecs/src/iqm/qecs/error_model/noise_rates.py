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

"""Component-keyed error-rate tables and the per-operation context they resolve against."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import logging
from typing import ClassVar, NamedTuple, Self, TypeVar, cast

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
import stim

from iqm.qecs.compiler.constants import STIM_TWO_QUBIT_GATE_SET
from iqm.qecs.error_model.physics import get_idling_error
from iqm.qecs.qpu import CircuitLayout, Component

logger = logging.getLogger(__name__)

MomentSignature = frozenset[tuple[str, frozenset[int]]]
"""``(gate_name, qubit_group)`` pairs describing every gate present in one circuit moment."""


@dataclass(slots=True)
class OpContext:
    """Lightweight, per-operation context handed to :meth:`ErrorRateTable.resolve`.

    Only ``theta_multiplier`` has a default; every other field must be given. Fields are
    plain attributes, so reading or reassigning one (``ctx.theta_multiplier = 0.2``) works
    directly; use :func:`dataclasses.replace` to derive a modified copy without mutating.
    """

    instruction: stim.CircuitInstruction | None
    """The instruction being resolved, or ``None`` when resolving outside a gate."""
    layout: CircuitLayout
    """Physical qubits addressed by this operation."""
    duration: float
    """Operation duration (s), consumed by duration-dependent rates such as idling."""
    moment_signature: MomentSignature | None
    """Gates present in the same moment, matched against context overrides."""
    use_dd_pulse: bool
    """Whether dynamical-decoupling pulses are active for this operation."""
    theta_multiplier: float | None = None
    """Angle multiplier (theta / pi) applied by angle-scaled rate tables."""


class ContextOverride:
    r"""A context-dependent rate override.

    The *context* is one or more Stim gates, in the syntax a circuit uses: a gate name
    followed by its qubit indices, one gate per line. Every gate it names must run in the
    same moment as the operation being resolved for the override to apply.

    .. code-block:: python

        # The CZ on physical qubits (3, 4) picks up a higher rate whenever a CZ
        # on circuit qubits 2 and 3 runs in the same moment.
        ErrorRateTable.from_error_rates(
            {(3, 4): ComponentRate(0.01, contexts=[ContextOverride("CZ 2 3", 0.05)])}
        )

        # Several gates in one context: all of them must be present.
        ContextOverride("CZ 2 3 4 8\nH 5 6 7", 0.07)

    Only gate names and qubits are compared. A two-qubit gate's qubits match as an unordered
    pair (``CZ 2 3`` also matches ``CZ 3 2``), a line with several targets (``"H 0 1"``) is
    split per qubit -- or per pair for two-qubit gates -- and each part must be present.
    Gates in the moment that the context does not name are ignored.

    Qubit indices here are *circuit* qubit indices, as written in the Stim circuit, unlike
    the component keys of the owning :class:`ErrorRateTable`, which are physical qubits.

    Args:
        context: Stim-syntax gate lines that must all be present in the moment for this
            override to apply.
        error_rate: Rate replacing the component's stored value when the context matches.

    """

    def __init__(self, context: str, error_rate: float | tuple[float, ...]) -> None:
        self.context = context
        self.error_rate = error_rate
        self._keys: MomentSignature | None = None
        # TODO Warn if the gates in the context are not parallel, as the context is then not well-formed.

    def _parsed_keys(self) -> MomentSignature:
        """Parse ``self.context`` into ``(gate, qubits)`` keys once and cache the result."""
        if self._keys is None:
            keys: set[tuple[str, frozenset[int]]] = set()
            for line in self.context.splitlines():
                parts = line.split()
                if not parts:
                    continue
                name, qubits = parts[0], [int(x) for x in parts[1:]]
                if name in STIM_TWO_QUBIT_GATE_SET:
                    for i in range(0, len(qubits) - 1, 2):
                        keys.add((name, frozenset(qubits[i : i + 2])))
                else:
                    for qubit in qubits:
                        keys.add((name, frozenset((qubit,))))
            self._keys = frozenset(keys)
        return self._keys

    def matches(self, moment_signature: MomentSignature) -> bool:
        """Return whether every gate of this context is present in the given moment."""
        return self._parsed_keys() <= moment_signature


@dataclass
class ComponentRate:
    """A per-component datum plus optional context overrides."""

    value: float | tuple[float, ...]
    """The contextless datum for this component."""
    contexts: list[ContextOverride] = field(default_factory=list)
    """Context-dependent overrides, checked before ``value``."""

    def scale_rate(self, scale: float) -> ComponentRate:
        """Return a copy with the rate multiplied by ``scale``, elementwise for tuple rates."""
        if scale == 1.0:
            return self
        value = self.value
        scaled = tuple(r * scale for r in value) if isinstance(value, (tuple, list)) else value * scale
        return ComponentRate(scaled, self.contexts)

    def is_nonzero(self) -> bool:
        """Return whether the rate has any nonzero component."""
        value = self.value
        if isinstance(value, (tuple, list)):
            return any(r != 0 for r in value)
        return value != 0

    def sum_rates(self, other: ComponentRate) -> ComponentRate:
        """Add another entry's rate to this one, elementwise for tuples; contexts are concatenated."""
        a, b = self.value, other.value
        if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
            value: float | tuple[float, ...] = tuple(x + y for x, y in zip(a, b, strict=True))  # type: ignore[arg-type]
        else:
            value = a + b
        return ComponentRate(value, [*self.contexts, *other.contexts])


class IdlingParams(NamedTuple):
    """Named relaxation times for an idling component (input to :class:`IdlingErrorRateTable`)."""

    t1: float
    """T1 relaxation time."""
    t2: float
    """T2 dephasing time."""
    t2_echo: float
    """T2-echo time, used in place of ``t2`` when dynamical decoupling is on."""


class FlipParams(NamedTuple):
    """Named assignment-flip rates for a measurement (input to :class:`MeasurementFlipErrorRateTable`)."""

    e: float
    """Excited-state assignment-error probability."""
    g: float
    """Ground-state assignment-error probability."""
    e_final: float
    """Excited-state error used when the measurement is tagged ``"final"``."""
    g_final: float
    """Ground-state error used when the measurement is tagged ``"final"``."""


# A dict value may be a bare rate/parameter, or a ComponentRate when contexts are needed.
RateSpec = ComponentRate | float | tuple[float, ...]

RateKey = TypeVar("RateKey", bound=Component | tuple[Component | int, ...] | tuple[int, ...])
"""Key of a rate passed to :meth:`ErrorRateTable.from_error_rates`, a TypeVar since mapping keys are invariant."""


class ErrorRateTable(BaseModel):
    """A qubit/component-keyed table of noise rates."""

    entries: dict[tuple[int, ...], ComponentRate] = Field(default_factory=dict)
    """ComponentRate instances keyed by their corresponding component in tuple format."""
    additive: ClassVar[bool] = True
    """Whether two tables of this type can be merged by summing (see :meth:`__add__`)."""
    _has_contexts: bool | None = PrivateAttr(default=None)
    """Cached answer of :attr:`has_contexts`, computed on first access."""
    _warned: set[tuple[int, ...]] = PrivateAttr(default_factory=set)
    """Components already warned about by :meth:`_validated`, so each is reported once."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @classmethod
    def from_error_rates(cls, rates: Mapping[RateKey, RateSpec] | None = None) -> Self:
        """Load the error rate table from its error rates data coming from calibration data.

        Args:
            rates: Per-component stored values, keyed by the physical indices of the component, or by the
                components themselves (a single one, or a tuple), each a bare rate or a :class:`ComponentRate`
                when context overrides are needed. Values are validated through
                :meth:`_coerce_value`, so subclasses see them in their own normalized form.

        Returns:
            The error rate table.

        """
        return cls(
            entries={
                cls._locus_key(component): (
                    ComponentRate(
                        cls._coerce_value(value.value),
                        [ContextOverride(c.context, cls._coerce_value(c.error_rate)) for c in value.contexts],
                    )
                    if isinstance(value, ComponentRate)
                    else ComponentRate(cls._coerce_value(value))
                )
                for component, value in (rates if rates is not None else {}).items()
            }
        )

    @staticmethod
    def _locus_key(locus: Component | tuple[Component | int, ...]) -> tuple[int, ...]:
        """Convert a component, or a tuple of components, into the tuple of physical indices entries are keyed by."""
        components = locus if isinstance(locus, tuple) else (locus,)

        return tuple(c if isinstance(c, int) else c.physical_index for c in components)

    @property
    def has_contexts(self) -> bool:
        """Whether any component of this table carries context overrides."""
        if self._has_contexts is None:
            self._has_contexts = any(entry.contexts for entry in self.entries.values())

        return self._has_contexts

    @property
    def warned(self) -> set[tuple[int, ...]]:
        """Components for which an out-of-range rate has already been reported."""
        return self._warned

    @classmethod
    def _coerce_value(cls, value: float | tuple[float, ...]) -> float | tuple[float, ...]:
        """Validate/normalize a stored component value at construction (base: identity)."""
        return value

    def components(self) -> Iterable[tuple[int, ...]]:
        """Return the components this table covers."""
        return self.entries.keys()

    def set_rate(self, component: tuple[int, ...], value: float | tuple[float, ...]) -> None:
        """Replace the stored value of *component*, coercion included.

        Args:
            component: A component this table already covers.
            value: Its new stored value, in the shape :meth:`_coerce_value` accepts.

        Raises:
            KeyError: If the table has no entry for *component*.

        """
        self.entries[component].value = self._coerce_value(value)

    def resolve(self, component: tuple[int, ...], ctx: OpContext) -> ComponentRate | None:
        """Return the resolved rate for ``component`` as a :class:`ComponentRate`, honoring context overrides."""
        entry = self.entries.get(component)
        if entry is None:
            return None
        value = entry.value
        if entry.contexts and ctx.moment_signature is not None:
            for runtime_context in entry.contexts:
                if runtime_context.matches(ctx.moment_signature):
                    # A context override is a context-specific replacement for the stored value.
                    value = runtime_context.error_rate
                    break
        computed = self._validated(self._compute(value, ctx), component)
        return None if computed is None else ComponentRate(computed)

    def _validated(
        self, rate: float | tuple[float, ...] | None, component: tuple[int, ...]
    ) -> float | tuple[float, ...] | None:
        """Drop (warning once per component) a computed rate that is not a valid probability."""
        if rate is None:
            return None
        values = rate if isinstance(rate, (tuple, list)) else (rate,)
        if all(0 <= v <= 1 for v in values):
            return rate
        if component not in self.warned:
            logger.warning(
                "%s produced out-of-range probability %r for component %s; skipping it.",
                type(self).__name__,
                rate,
                component,
            )
            self.warned.add(component)
        return None

    def _compute(self, value: float | tuple[float, ...], ctx: OpContext) -> float | tuple[float, ...] | None:
        """Turn a component's stored value into the emitted rate (static: identity)."""
        return value

    def _add_values(self, a: ComponentRate, b: ComponentRate) -> ComponentRate:
        """Combine two entries when merging tables (default: sum rates, concatenating contexts)."""
        return a.sum_rates(b)

    def __add__(self, other: ErrorRateTable) -> Self:
        """Merge two tables of the same type: union of components, summing shared ones."""
        if not isinstance(other, ErrorRateTable):
            return NotImplemented
        if type(self) is not type(other):
            raise ValueError(f"Cannot add {type(self).__name__} to {type(other).__name__}.")

        cls = type(self)
        if not self.additive:
            raise TypeError(f"{cls.__name__} is not additive (its rates do not sum).")
        merged: dict[tuple[int, ...], ComponentRate] = {
            component: ComponentRate(entry.value, list(entry.contexts)) for component, entry in self.entries.items()
        }
        for component, entry in other.entries.items():
            existing = merged.get(component)
            if existing is None:
                merged[component] = ComponentRate(entry.value, list(entry.contexts))
            else:
                merged[component] = self._add_values(existing, entry)
        return cls(entries=merged)


class ThetaScaledErrorRateTable(ErrorRateTable):
    """Single-qubit depolarizing rate scaled by the gate rotation angle (theta/pi)."""

    def _compute(self, value: float | tuple[float, ...], ctx: OpContext) -> float | None:
        """Scale the stored rate by the rotation angle; None when the angle is unknown or zero."""
        multiplier = ctx.theta_multiplier
        if multiplier is None or multiplier == 0:
            return None
        return multiplier * value  # type: ignore[operator]


class IdlingErrorRateTable(ErrorRateTable):
    """Idle ``PAULI_CHANNEL_1`` rate computed from a ``(t1, t2, t2_echo)`` value and the tick duration."""

    additive: ClassVar[bool] = False

    @classmethod
    def _coerce_value(cls, value: float | tuple[float, ...]) -> IdlingParams:
        """Validate/normalize the stored value into named :class:`IdlingParams`."""
        if isinstance(value, IdlingParams):
            params = value
        elif not isinstance(value, (tuple, list)) or len(value) != 3:
            raise TypeError(f"{cls.__name__} expects a (t1, t2, t2_echo) triple, got {value!r}.")
        else:
            params = IdlingParams(*value)
        if not (params.t1 > 0 and params.t2 > 0 and params.t2_echo > 0):
            logger.warning(
                "%s got non-positive relaxation times %r; idling noise will be skipped for this component.",
                cls.__name__,
                params,
            )
        return params

    def _compute(self, value: float | tuple[float, ...], ctx: OpContext) -> tuple[float, float, float] | None:
        """Turn relaxation times and the tick duration into Pauli probabilities; None if uncalibrated."""
        params = cast(IdlingParams, value)
        t2 = params.t2_echo if ctx.use_dd_pulse else params.t2
        if not (params.t1 > 0 and t2 > 0):
            return None
        return get_idling_error(ctx.duration, params.t1, t2)


class MeasurementFlipErrorRateTable(ErrorRateTable):
    """Measurement assignment-flip probability ``(e + g) / 2`` from an ``(e, g, e_final, g_final)`` value.

    When the measurement instruction is tagged ``"final"`` the ``*_final`` rates are used.
    """

    @classmethod
    def _coerce_value(cls, value: float | tuple[float, ...]) -> FlipParams:
        """Validate/normalize the stored value into named :class:`FlipParams`."""
        if isinstance(value, FlipParams):
            params = value
        elif not isinstance(value, (tuple, list)) or len(value) != 4:
            raise TypeError(f"{cls.__name__} expects an (e, g, e_final, g_final) quadruple, got {value!r}.")
        else:
            params = FlipParams(*value)
        if not all(0 <= p <= 1 for p in params):
            logger.warning(
                "%s got out-of-range assignment probabilities %r; flip noise will be skipped for this component.",
                cls.__name__,
                params,
            )
        return params

    def _compute(self, value: float | tuple[float, ...], ctx: OpContext) -> float | None:
        """Average the e/g assignment errors, preferring the ``*_final`` pair for final measurements."""
        params = cast(FlipParams, value)
        if ctx.instruction is not None and ctx.instruction.tag == "final":
            e, g = params.e_final, params.g_final
        else:
            e, g = params.e, params.g
        if not (0 <= e <= 1 and 0 <= g <= 1):
            return None  # resolve() returns None -> flip skipped
        return (e + g) / 2
