# Copyright 2024 IQM Quantum Computers Oyj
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

"""Implementing abstract quantum operations as instruction schedules.

.. note::

   Note the conceptual difference between :class:`quantum operations <.QuantumOp>` (ops) and
   :class:`instruction schedules <.Schedule>`. Ops represent abstract, ideal computational
   operations, whereas instruction schedules represent concrete control signal sequences for the
   quantum computer. One can (approximately) implement an op using a number of different
   instruction schedules.
"""

from __future__ import annotations

__all__ = [
    "CompositeCache",
    "CompositeGate",
    "CustomIQWaveforms",
    "GateImplementation",
    "NestedParams",
    "OCalibrationData",
    "OICalibrationData",
    "OILCalibrationData",
    "OpCalibrationDataTree",
    "SinglePulseGate",
    "get_waveform_parameters",
    "init_subclass_composite",
]

import abc
from collections.abc import Callable, Iterable
import dataclasses
import re
from typing import TYPE_CHECKING, Any, TypeAlias, final, get_type_hints
from uuid import uuid4

import numpy as np

from exa.common.data import Parameter, Setting, SettingNode
from exa.common.errors import ValidationError
from exa.common.qcm_data.chip_topology import _key_numeric  # conv: public-api
from iqm.pulse.base_utils import map_waveform_param_types
from iqm.pulse.locus_mappings import Locus, LocusMapping, StationProperties, no_routing_loci, one_qubit
from iqm.pulse.timebox import TimeBox

from .playlist import IQPulse, Schedule

if TYPE_CHECKING:  # pragma: no cover
    from iqm.models.playlist.waveforms import Waveform

    from iqm.pulse.builder import ScheduleBuilder
    from iqm.pulse.quantum_ops import QuantumOp

    from .playlist import ChannelProperties


OILCalibrationData: TypeAlias = dict[str, Any]
"""Calibration data for a particular implementation of a particular quantum operation at a particular locus."""

OICalibrationData: TypeAlias = dict[Locus, OILCalibrationData]
"""For a particular implementation of a particular quantum operation, maps operation loci to their calibration data."""

OCalibrationData: TypeAlias = dict[str, OICalibrationData]
"""For a particular quantum operation, maps implementation names to their calibration data."""

OpCalibrationDataTree: TypeAlias = dict[str, OCalibrationData]
"""Maps :class:`quantum operation <.QuantumOp>` names to their calibration data."""

NestedParams: TypeAlias = dict[str, Parameter | Setting | dict]
"""Nested dict defining the parameters required by GateImplementation classes."""
# TODO replace Parameter with a custom class, eliminating a part of the exa-common dependency


class GateImplementation(abc.ABC):  # noqa: B024
    """ABC for implementing quantum gates and other quantum operations using instruction schedules.

    Every implementation of every operation type can have its own GateImplementation subclass.
    Each GateImplementation instance represents a particular locus for that implementation, and encapsulates
    the calibration data it requires.

    All GateImplementation subclasses :meth:`__init__` must have exactly the below arguments in order to be
    usable via :meth:`.ScheduleBuilder.get_implementation`.

    GateImplementation also has the :meth:`__call__` method, which takes the operation parameters
    (e.g. rotation angles) as input, and builds, caches and then returns a :class:`.TimeBox` instance which
    implements an instance of the operation at that locus. :meth:`__call__` normally should not be
    reimplemented by the subclasses, instead they should define :meth:`_call` which contains the actual
    implementation without the caching logic.

    Even though it is possible, GateImplementations *should not* use other gates to implement themselves,
    unless they are subclasses of :class:`CompositeGate`. This is to encapsulate the calibration data better,
    and avoid unpredictable dependencies between gates.

    Args:
        parent: Quantum operation this instance implements.
        name: Name of the implementation provided by this instance.
        locus: Locus the operation acts on.
        calibration_data: (Raw) calibration data for the (operation, implementation, locus) represented
            by this instance.
        builder: Schedule builder instance that can be used to access system properties (and in the
            case of :class:`CompositeGate`, other gates).

    """

    symmetric: bool = False
    """True iff the implementation is symmetric in its locus components, meaning a permuted :attr:`locus`
    produces the same Schedule/TimeBox.
    Only meaningful if ``self.parent.arity != 1``, and the locus components are of the same type."""

    parameters: NestedParams = {}
    """Required calibration data, may be nested."""

    _routed_parameters: NestedParams = {}
    """Required calibration data whose values depend on the routing locus used (if any), may be nested."""
    # TODO: consider generalising the "routing" and CompositeGate recursive calibration concepts into a single feature
    # that serves both use cases. The current implementations are a bit ad-hoc and not very general.

    _needs_recalibration: bool = True
    """Iff False the implementation has ``parameters`` but they are normally fixed, chosen manually,
    and do not need to be (re)calibrated.

    Used by the calset creation logic.
    """
    # TODO decide where this information belongs. Maybe each one of ``GateImplementation.parameters``
    # should have a flag to denote whether it needs actual recalibration?

    locus_mapping_function: Callable[[StationProperties], LocusMapping] = one_qubit
    """Locus mapping function :meth:`get_locus_mapping` uses.

    For convenience the default is "all one-qubit loci".
    """
    routing_locus_function: Callable[[Locus, StationProperties], set[Locus]] = no_routing_loci
    """If the gate implementation is such that its locus does not fully define the affected components
    (example: measuring a non-probeable component by moving its state to a probeable qubit), this function
    returns the set of possible routing components for a given locus. The default is a function representing no
    routing, i.e. applicable to gate implementations that do not perform any routing.

    .. note::
       Gate implementations that do require routing should always declare the used routing locus in their calibration
       with the name `"routing_locus"` (type: str, with multi-component loci separated by `"__"`).
    """

    def __init__(
        self, parent: QuantumOp, name: str, locus: Locus, calibration_data: OILCalibrationData, builder: ScheduleBuilder
    ) -> None:
        self.parent = parent
        self.name = name
        self.locus = locus
        self.calibration_data = calibration_data
        self.builder = builder
        self.id = str(uuid4())
        """Unique str identifier, needed for certain caching properties."""
        self.sub_implementations: dict[str, GateImplementation] = {}
        """Single-component sub-implementations for factorizable gates with len(locus) > 1, otherwise empty.
        At least one of self.sub_implementations and self.calibration_data is always empty."""
        self._timebox_cache: dict[tuple[Any, ...], TimeBox | list[TimeBox]] = {}
        """Cache for :meth:`__call__` results."""
        if self.routing_locus_function.__name__ != no_routing_loci.__name__ and "routing_locus" not in self.parameters:
            raise ValidationError(
                f"GateImplementation {self.qualified_name} has routing loci but no `routing_locus` in its "
                f"calibration_data."
            )

    @property
    def qualified_name(self) -> str:
        """Qualified name of the implementation."""
        return f"{self.parent.name}.{self.name}"

    @classmethod
    def needs_calibration(cls) -> bool:
        """True iff the implementation class needs calibration parameter data.

        Does not include the calibration data of :class:`CompositeGate` member gates.

        Returns:
            True iff :attr:`OpCalibrationDataTree` must contain a node ``f"{self.parent.name}.{self.name}.{self.locus}``
            for the calibration data this instance needs.

        """
        # TODO should be called has_parameters, since it may be that the parameter values are
        # somewhat arbitrary and do not need actual calibration. Cf. ``GateImplementation._needs_recalibration``.
        return bool(cls.parameters)

    @classmethod
    def optional_calibration_keys(cls) -> tuple[str, ...]:
        """Optional calibration data keys for this class, in addition to the required items in :attr:`parameters`.

        These keys are not required to be present in :attr:`OILCalibrationData` when validating it.
        E.g. custom calibration keys for :class:`CompositeGate` member gates.

        Returns:
            Optional top-level calibration data keys.

        """
        return ()

    @final
    @classmethod
    def may_have_calibration(cls) -> bool:
        """True iff the implementation may have calibration data.

        Returns:
            True iff :attr:`OpCalibrationDataTree` may contain a node ``"{self.parent.name}.{self.name}.{self.locus}``
            for the calibration data of this instance.

        """
        return cls.needs_calibration() or bool(cls.optional_calibration_keys())

    def __call__(self, *args, **kwargs) -> TimeBox | list[TimeBox]:
        """TimeBox that implements a quantum operation.

        Implements TimeBox caching based on ``args`` and ``kwargs``. This method can be overridden if there's a need for
        different kind of caching (e.g. non-hashable args/kwargs) and/or specific additional logic.

        Returns:
            A TimeBox implementing the quantum operation represented by this instance,
            at the locus represented by this instance, with the given operation parameters.
            Alternatively, a list of TimeBoxes, in which case the exact relative timing
            of the TimeBoxes is not relevant for the implementation.

        """
        default_cache_key = tuple(args) + tuple(kwargs.items())
        try:
            hash(default_cache_key)
            key_is_hashable = True
        except TypeError:
            key_is_hashable = False
        if key_is_hashable and default_cache_key in self._timebox_cache:
            return self._timebox_cache[default_cache_key]
        timebox = self._call(*args, **kwargs)
        if key_is_hashable:
            self._timebox_cache[default_cache_key] = timebox
        return timebox

    def _call(self, *args, **kwargs) -> TimeBox | list[TimeBox]:
        """The GateImplementation-specific logic for implementing a quantum operation.

        Inheriting classes may override this method if the default :meth:`__call__` caching (based on the args & kwargs
        in the signature) is sufficient. Any additional caching may also be implemented inside this function if needed.
        """
        raise NotImplementedError

    @final
    @classmethod
    def construct_aggregator(
        cls,
        parent: QuantumOp,
        name: str,
        locus: Locus,
        builder: ScheduleBuilder,
        sub_implementations: dict[str, GateImplementation],
    ) -> GateImplementation:
        """Construct an aggregator implementation for a factorizable operation.

        Instead of calibration data this method is given ``sub_implementations``, which contains single-qubit
        implementations for all the components in ``locus``.
        """
        impl = cls(
            parent=parent,
            name=name,
            locus=locus,
            calibration_data={},
            builder=builder,
        )
        impl.sub_implementations = sub_implementations
        return impl

    @final
    def to_timebox(self, schedule: Schedule) -> TimeBox:
        """Wraps the given instruction schedule into an atomic/resolved timebox."""
        return TimeBox.atomic(
            schedule,
            locus_components=self.locus,
            label=f"{self.__class__.__name__} on {self.locus}",
        )

    def duration_in_seconds(self) -> float:
        """Duration of the Schedule of the gate implementation (in seconds).

        Can be left unimplemented if the duration e.g. depends on the gate arguments.
        Subclasses can reimplement this method in case it makes sense in their context.
        """
        raise NotImplementedError

    @final
    @classmethod
    def convert_calibration_data(
        cls,
        calibration_data: OILCalibrationData,
        params: NestedParams,
        channel_props: ChannelProperties,
        *,
        duration: float | None = None,
        _top_level: bool = True,
    ) -> OILCalibrationData:
        """Convert time- and frequency-like items in the calibration data to fractions of the time duration of the gate.

        This is a convenience method for converting calibration data items involving time
        durations measured in seconds and frequencies measured in Hz into fractions of the duration
        of the gate, e.g. to be used to parameterize :class:`.Waveform` classes.

        * Values of items that are not measured in seconds or Hz are returned as is.
        * Items named ``duration`` get special treatment for convenience.
          They are not included in the converted data.
          If the ``duration`` parameter is None, there must be a ``"duration"`` item at the top level in
          ``calibration_data`` whose value will be used instead.
        * The ``duration`` parameter is converted to channel samples and included in the converted
          data under the top-level key ``"n_samples"``.

        Args:
            calibration_data: (subset of) calibration data for the gate/implementation/locus
            params: (subset of) ``cls.parameters`` specifying the ``calibration_data`` items
                to convert and return
            channel_props: used to convert ``"duration"`` from seconds into channel samples
            duration: Time duration of the gate, in seconds. If None, ``calibration_data`` must have
                an item named ``"duration"``, measured in seconds, which will be used instead.

        Returns:
            converted ``calibration_data`` items

        """

        def convert(unit: str, value: Any, dur: float) -> Any:
            """Convert time-like values to units of ``duration`` and frequency-like values to units of its inverse."""
            if value is None:
                return None
            if unit not in {"s", "Hz"}:
                return value
            if unit == "s":

                def conversion(val: Any) -> Any:
                    return val / dur if dur > 0 else 0.0

            elif unit == "Hz":

                def conversion(val: Any) -> Any:
                    return val * dur

            if isinstance(value, Iterable):
                converted = list(map(conversion, value))
                return np.array(converted) if isinstance(value, np.ndarray) else converted
            return conversion(value)

        # if not given, duration can be found in the outermost dict.
        # NOTE: duration might not be needed for all implementations (e.g. sampled waveforms)
        if duration is None and "duration" in calibration_data:
            duration = calibration_data["duration"]
            if duration is None:
                raise ValueError(f"Duration for {cls.__name__} has not been set.")

        # n_samples will only be included on the top level if at all
        converted = (
            {"n_samples": channel_props.duration_to_int_samples(duration) if duration > 0 else 0}
            if _top_level and duration is not None
            else {}
        )

        for p_name, p in params.items():
            if p_name in calibration_data and p_name != "duration":
                # duration is not included in the converted data
                data = calibration_data[p_name]
                if isinstance(p, Setting | Parameter):
                    value = convert(p.unit, data, duration) if duration is not None else data
                else:
                    # recursion for nested parameter dicts
                    value = cls.convert_calibration_data(data, p, channel_props, duration=duration, _top_level=False)
                converted[p_name] = value

        return converted

    @classmethod
    def build_setting_node(
        cls,
        locus: Locus,
        station_properties: StationProperties,
        path: Iterable[str] = (),
        *,
        use_defaults: bool = True,
    ) -> SettingNode:
        """Build the gate calibration settings tree node.

        By default, uses :meth:`get_parameters` to build the node, but can be overridden by subclasses if needed
        (e.g. if the node structure needs to be aware of the ``station_properties``).

        Args:
            locus: Locus component names to replace the wildcard character ``"*"`` in the calibration
                parameter names. One ``Setting`` will be generated for each component name in ``locus``.
                If there are no wildcard characters in ``cls.parameters``, this argument has no effect.
            station_properties: The station properties. By default, not used, but subclasses may override this method
                in order to implement topology or control channel specific node structures.
            path: parts of the dotted name for the root node, if any.
            use_defaults: Iff True, return default values for calibration data items that have one.

        Returns:
            EXA setting node describing the required calibration data for each locus.

        """
        base_node = _build_gate_setting_node(locus, cls.parameters, path, use_defaults=use_defaults)
        if cls._routed_parameters:
            routing_loci = sorted(
                cls.routing_locus_function(locus, station_properties),
                key=lambda locus: tuple(map(_key_numeric, locus)),
            )
            for routing_locus in routing_loci:
                rlocus_str = "__".join(routing_locus)
                base_node.subtrees[rlocus_str] = _build_gate_setting_node(
                    routing_locus,
                    cls._routed_parameters,
                    tuple(path) + (rlocus_str,),
                    use_defaults=use_defaults,
                )
        return base_node

    @final
    @classmethod
    def get_locus_mapping(cls, station: StationProperties) -> LocusMapping:
        """Get the locus mapping for this GateImplementation.

        The locus mapping defines all the possible loci where this GateImplementation can be applied.
        It takes into account the symmetry of the gate and the implementation, and should not
        include unnecessary duplicate nodes for symmetric implementations, only the one sorted in the
        canonical (numerical) order.

        For arity-0 gates the locus mapping should only have single-component loci.

        Args:
            station: Static properties of the station for which to create the locus mapping.

        Returns:
            Mapping from the possible loci for this GateImplementation to the QPU components used
                by the implementation on that locus.

        """
        return cls.locus_mapping_function(station)


class CustomIQWaveforms(GateImplementation):
    """Base class for GateImplementations using custom waveform definition with IQPulses.

    The class contains logic for automatic gate calibration parameters handling for such gates (see the class
    attributes for more info). With given :class:`.Waveform` waveform definitions ``Something`` and ``SomethingElse``,
    an inheriting class may define the waveforms for the I and Q channels like this:
    ``class MyGate(CustomIQWaveforms, i_wave=Something, q_wave=SomethingElse)``.
    """

    wave_i: type[Waveform]
    """Waveform for the I channel."""
    wave_q: type[Waveform]
    """Waveform for the Q channel."""
    dependent_waves: bool
    """If set ``True``, the Q channel waveform is considered to depend on the I channel's waveform
    so that they share the waveform parameters, (e.g. a DRAG PRX implementation). If not provided,
    will be initialised as ``True``."""
    root_parameters: dict[str, Parameter | Setting] = {}
    """Parameters independent of the of Waveforms. Inheriting classes may override this to include parameters common
    to all such implementations."""
    excluded_parameters: list[str] = []
    """Parameters names to be excluded from ``self.parameters``. Inheriting classes may override this if certain
    parameters are not wanted in that class (also parameters defined by the waveforms can be excluded)."""

    def __init__(
        self, parent: QuantumOp, name: str, locus: Locus, calibration_data: OILCalibrationData, builder: ScheduleBuilder
    ) -> None:
        super().__init__(parent, name, locus, calibration_data, builder)
        # TODO why does not this check happen in __init_subclass__?
        if getattr(self, "wave_i", None) is None or getattr(self, "wave_q", None) is None:
            raise ValueError(
                "You must provide valid Waveforms for both of the arguments `wave_i` and `wave_q` when inheriting"
                "from CustomIQWaveforms."
            )

    def __init_subclass__(
        cls,
        /,
        wave_i: type[Waveform] | None = None,
        wave_q: type[Waveform] | None = None,
        dependent_waves: bool | None = None,
    ) -> None:
        """Store the Waveform types used by this subclass, and their parameters.

        NOTE: if ``MyGate`` is a subclass of ``CustomIQWaveforms``, with some defined i and q waves, further
        inheriting from it like this ``MySubSubClass(MyGate, wave_i=Something, wave_q=SomethingElse)``
        changes the waves accordingly. If you do not provide any subclass arguments: ``class MySubSubClass(MyGate)``,
        the waves defined in ``MyGate`` and ``MyGate.dependent_waveforms`` will be retained. You must provide both waves
        at the same time if you want to change just one of them. Similarly, you can change the value of
        ``dependent_waveforms`` like this: ``class MySubSubClass(MyGate, dependent_waveforms=False)``.

        Args:
            wave_i: waveform for the I channel.
            wave_q: waveform for the Q channel.
            dependent_waves: if set ``True``, the Q channel waveform is considered to depend on the I channel's
                waveform such that they share the waveform parameters. If not provided, will be initialised as ``True``.

        """
        # fix __init_subclass__ behaviour for further inheritance from a subclass of CustomIQWaveforms
        # we can skip this function if the class attributes are already stored in the parent class
        # and the subsubclass definition does not change these
        # see more info in: https://stackoverflow.com/questions/55183288/inheriting-init-subclass-parameters
        # the unintuitive default ``None`` values and handling of these values is for overcoming this issue
        # so that the method itself behaves as expected in successive subclassing
        if (
            wave_i is None
            and wave_q is None
            and dependent_waves is None
            and hasattr(cls, "wave_i")
            and hasattr(cls, "wave_q")
        ):
            return
        if wave_i is not None or wave_q is not None:
            cls.wave_i = wave_i  # type: ignore[assignment]
            cls.wave_q = wave_q  # type: ignore[assignment]
        if not hasattr(cls, "dependent_waveforms") or dependent_waves is not None:
            # True by default but we don't want to change it in subsubclasses unless explicitly given
            cls.dependent_waves = True if dependent_waves is None else dependent_waves
        if getattr(cls, "wave_i", None) and getattr(cls, "wave_q", None):
            root_parameters = {k: v for k, v in cls.root_parameters.items() if k not in cls.excluded_parameters}
            parameters_i = {
                k: v
                for k, v in get_waveform_parameters(
                    cls.wave_i, label_prefix="I wave " if not cls.dependent_waves else ""
                ).items()
                if k not in cls.excluded_parameters
            }
            if cls.dependent_waves:
                cls.parameters = root_parameters | parameters_i  # type: ignore[assignment]
            else:
                parameters_q = {
                    k: v
                    for k, v in get_waveform_parameters(cls.wave_q, "Q wave ").items()
                    if k not in cls.excluded_parameters
                }
                cls.parameters = root_parameters | {"i": parameters_i, "q": parameters_q}
        # allow Mixins of CustomIQWaveforms and CompositeGate
        if issubclass(cls, CompositeGate):
            init_subclass_composite(cls)


def get_waveform_parameters(wave: type[Waveform], label_prefix: str = "") -> dict[str, Setting | Parameter]:
    """Parameters that are required to initialize the given Waveform class.

    ``n_samples`` is handled separately since it is determined by the :class:`.Instruction` duration
    and channel sample rate, and thus is shared by all the waveforms of the Instruction.

    Args:
        wave: waveform class
        label_prefix: optional prefix for the parameter labels for providing additional information

    Returns:
        parameters of ``wave``, in the format expected by :attr:`GateImplementation.parameters`. Waveform parameters
        that have a defined default will be returned as ``Setting`` objects and those that do not have default
        as ``Parameter`` objects.

    """
    # This could also be a Waveform classmethod, but it's better if we keep the waveform module
    # lean and simple without any exa-common dependencies.
    nta = wave.non_timelike_attributes()
    parameters: dict[str, Setting | Parameter] = {}
    for field in dataclasses.fields(wave):
        if field.name != "n_samples":
            resolved_types = get_type_hints(wave)
            data_type, collection_type = map_waveform_param_types(resolved_types[field.name])
            abbr_waveform_name = re.sub("[^A-Z]", "", wave.__name__).lower()
            waveform_name = wave.__name__ if len(abbr_waveform_name) < 2 else abbr_waveform_name
            label = label_prefix + f"{field.name} of {waveform_name}"
            param = Parameter(
                "",
                label=label,
                unit=nta.get(field.name, "s"),
                data_type=data_type,
                collection_type=collection_type,
            )
            if not isinstance(field.default, dataclasses._MISSING_TYPE):
                parameters[field.name] = Setting(param, field.default)
            elif not isinstance(field.default_factory, dataclasses._MISSING_TYPE):
                parameters[field.name] = Setting(param, field.default_factory())
            else:
                parameters[field.name] = param

    return parameters


class SinglePulseGate(GateImplementation):
    """Base class for GateImplementations that play a single pulse on a single channel.

    The pulse is created in :meth:`_get_pulse` and the channel is specified in :meth:`_get_pulse_channel`.
    The base class also implements a basic :meth:`_call` method that just inserts the specified pulse into the specified
    channel, and a method for computing the pulse's duration. All of these methods can be overridden in subclasses.
    """

    def __init__(
        self, parent: QuantumOp, name: str, locus: Locus, calibration_data: OILCalibrationData, builder: ScheduleBuilder
    ):
        super().__init__(parent, name, locus, calibration_data, builder)
        self.channel = self._get_pulse_channel()
        params = self.convert_calibration_data(calibration_data, self.parameters, builder.channels[self.channel])
        self.pulse = self._get_pulse(**params)

    def _call(self) -> TimeBox:
        return self.to_timebox(Schedule({self.channel: [self.pulse]}))

    def _get_pulse_channel(self) -> str:
        """Return the channel for the pulse.

        The default is the drive channel for a single qubit locus.
        """
        return self.builder.get_drive_channel(self.locus[0])

    @classmethod
    def _get_pulse(cls, **kwargs) -> IQPulse:
        """Return pulse based on the provided calibration data."""
        raise NotImplementedError

    def duration_in_seconds(self) -> float:
        if self.pulse.duration == 0:
            return 0.0
        return self.builder.channels[self.channel].duration_to_seconds(self.pulse.duration)


def init_subclass_composite(gate_class: type[CompositeGate]) -> None:  # noqa: D103
    if not gate_class.registered_gates:
        # this would be pointless
        raise ValueError(f"CompositeGate {gate_class.__name__} has no registered gates.")
    # TODO we should also check that customizable_gates may_have_calibration (otherwise it's pointless
    # to call them customizable), but we don't currently have access to their implementation classes here...
    if gate_class.customizable_gates is None:
        gate_class.customizable_gates = gate_class.registered_gates
    elif not set(gate_class.customizable_gates) <= set(gate_class.registered_gates):
        raise ValueError(
            f"CompositeGate {gate_class.__name__}: customizable_gates must be a subset of registered_gates."
        )


class CompositeGate(GateImplementation):
    """Base class for gate implementations that are defined in terms of other gate implementations.

    Composite gates can be implemented using other pre-existing gate implementations (called its
    *member gates*) by using :meth:`build` in the :meth:`_call` method. You *should not* call
    :meth:`ScheduleBuilder.get_implementation` directly in composite gate code.

    A CompositeGate subclass needs to declare what its member gates are, e.g. to be able to
    verify that they are calibrated, using the :attr:`registered_gates` class attribute.

    It is possibe to calibrate (some of) the member gates separately from the common calibration,
    by listing their names in :attr:`customizable_gates` class attribute.
    However, if no custom calibration data is provided, the composite gate will use
    the common calibration for the member operations.

    .. hint::

       Inheriting this class and defining ``registered_gates = ("prx", "cz")``, ``customizable_gates = ("prx",)``
       allows one to use ``prx`` and ``cz`` gates as member operations, and calibrate ``prx`` independently of
       the common calibration.

    .. note::

       :meth:`CompositeGate.needs_calibration` only tells whether the implementation class itself needs
       calibration data, not whether the member gates need some.

    """

    registered_gates: tuple[str, ...] = ()
    """Names of the member operations used by the composite gate.
    There must be corresponding keys in :attr:`builder.op_table`.
    """

    customizable_gates: tuple[str, ...] | None = None
    """These member operations can be calibrated separately from their common
    calibration by adding :attr:`OCalibrationData` nodes for them under the
    :attr:`OILCalibrationData` node of the composite gate.
    Must be a subset of :attr:`registered_gates`.
    By default all member operations are customizable.
    """

    default_implementations: dict[str, str] = {}
    """Mapping from member operation names to the designated default implementation of that
    operation. Filling this attribute allows one to define a different default implementation from
    the common default in :attr:`builder.op_table` to be used in the context of this composite
    gate. If a member operation is not found in this dict as a key, the CompositeGate will use the
    common default as its default implementation.
    """

    def __init_subclass__(cls):
        init_subclass_composite(cls)

    @classmethod
    def optional_calibration_keys(cls) -> tuple[str, ...]:
        # Custom calibration data for member gates is optional. Affects may_have_calibration.
        return cls.customizable_gates or ()

    def __init__(
        self,
        parent: QuantumOp,
        name: str,
        locus: Locus,
        calibration_data: OILCalibrationData,
        builder: ScheduleBuilder,
    ) -> None:
        # validate the registered gates
        for op_name in self.registered_gates:
            if (op := builder.op_table.get(op_name)) is None:
                raise ValueError(f"Unknown registered gate '{op_name}'.")
            if parent.factorizable and not (op.factorizable or op.arity == 1):
                raise ValueError(
                    f"'{parent.name}' is factorizable, but registered gate '{op_name}'"
                    " is neither factorizable nor arity-1."
                )

        super().__init__(parent, name, locus, calibration_data, builder)

    def __call__(self, *args, **kwargs):
        default_cache_key = tuple(args) + tuple(kwargs.items())
        try:
            hash(default_cache_key)
            key_is_hashable = True
        except TypeError:
            key_is_hashable = False
        if key_is_hashable and (box := self.builder.composite_cache.get(self, default_cache_key)):
            return box
        box = self._call(*args, **kwargs)
        if key_is_hashable:
            self.builder.composite_cache.set(self, default_cache_key, box)
        return box

    def build(
        self,
        op_name: str,
        locus: Locus,
        impl_name: str | None = None,
        *,
        strict_locus: bool = False,
        priority_calibration: OILCalibrationData | None = None,
    ) -> GateImplementation:
        """Construct an implementation for a member (registered) gate.

        A custom calibration for ``op_name`` will be sought in :attr:`calibration_data`.
        If any calibration parameters are found, they override the corresponding parameters
        in the common calibration data.

        Args:
            op_name: member operation name
            locus: locus the operation acts on
            impl_name: Implementation name. If not given, uses the default implementation defined in the class instance
                if any, and otherwise the common default in :attr:`builder.op_table`.
            strict_locus: iff False, for non-symmetric implementations of symmetric ops the locus order may
                be changed if no calibration data is available for the requested locus order
            priority_calibration: If given, overrides the custom calibration for the member gate. Deprecated,
                should not be used.

        Returns:
            Calibrated member gate implementation.

        """
        # FIXME remove priority_calibration, it's a HACK to make a single current use case work
        # (MOVE_NCZ_MOVE_Composite in exa-core).
        if op_name not in self.registered_gates:
            raise ValueError(f"'{op_name}' not found in registered_gates.")

        op = self.builder.op_table[op_name]

        # implementation to use: given or class default
        impl_name = impl_name or self.default_implementations.get(op_name)
        # or, finally, the global default
        if impl_name is None:
            impl_name = op.get_default_implementation_for_locus(locus)

        def get_custom_oi(cal_impl: GateImplementation) -> OICalibrationData:
            """Find custom calibration for a member op/implementation.

            Returns the custom calibration data node for the requested member op/implementation in
            the calibration data tree of the given implementation, or an empty dict if it does not exist.
            """
            return cal_impl.calibration_data.get(op_name, {}).get(impl_name, {})

        priority_calibration_factorizable: OICalibrationData = {}
        if priority_calibration is None:
            priority_calibration = {}
            # Find the custom cal data for the member op (if allowed and present).
            if op_name in (self.customizable_gates or ()):
                impl_class = self.builder.get_implementation_class(op_name, impl_name)
                if impl_class.may_have_calibration():
                    if self.sub_implementations:
                        # self is a len(locus) > 1 factorizable CompositeGate (e.g. reset).
                        # It has 1-qubit subimplementations that have their own cal data.
                        # It may only have factorizable or arity-1 member ops.
                        if op.factorizable:
                            # Combine the custom cal datas scattered in the sub_implementations.
                            # This back-and-forth conversion is a little silly though.
                            for c in locus:
                                priority_calibration_factorizable |= get_custom_oi(self.sub_implementations[c])
                        else:
                            # op must be arity-1
                            priority_calibration = get_custom_oi(self.sub_implementations[locus[0]]).get(locus, {})
                    else:
                        # self has normal cal data
                        oi = get_custom_oi(self)
                        if op.factorizable:
                            priority_calibration_factorizable = oi
                        else:
                            priority_calibration = oi.get(locus)

        return self.builder.get_implementation(
            op_name,
            locus,
            impl_name=impl_name,
            strict_locus=strict_locus,
            priority_calibration=priority_calibration,
            priority_calibration_factorizable=priority_calibration_factorizable,
        )


class CompositeCache:
    """Cache for CompositeGate TimeBoxes.

    Result from :meth:`.CompositeGate.__call__`` (or other methods returning a TimeBox) cannot be stored in the normal
    cache ``GateImplementation._timebox_cache`` as composites can include any gates in their calls, and we cannot trust
    that the cache is flushed correctly just based on if the composite itself has its own calibration data changed
    (we would have to flush also when any of the composite's members get new calibration, and this cannot consistently
    be deduced). For this reason, the CompositeCache is located in the ScheduleBuilder class, and will be flushed
    whenever *any* gate implementation gets new calibration data.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[Any, ...], TimeBox] = {}

    def set(
        self,
        gate_implementation: GateImplementation,
        cache_key: tuple[Any, ...],
        timebox: TimeBox,
        extra_id: str = "",
    ) -> None:
        """Store a TimeBox in the cache.

        Args:
            gate_implementation: gate implementation that created the TimeBox.
            cache_key: hashable key identifying the TimeBox (usually the :meth:`.CompositeGate.__call__` arguments cast
                into a tuple).
            timebox: TimeBox that will be added to the cache.
            extra_id: extra string id for further identifying the result if needed (for example if the TimeBox did not
                come from the call method, but some other method, this could be the method's name).

        """
        self._cache[(gate_implementation.id, gate_implementation.locus, extra_id, cache_key)] = timebox

    def get(
        self, gate_implementation: GateImplementation, cache_key: tuple[Any, ...], extra_id: str = ""
    ) -> TimeBox | None:
        """Get a TimeBox from the cache.

        Args:
            gate_implementation: gate implementation that created the TimeBox.
            cache_key: hashable key identifying the TimeBox (usually the :meth:`.CompositeGate.__call__` arguments cast
                into a tuple).
            extra_id: extra string id for further identifying the result (for example if the TimeBox did not come
                from the call method, but some other method, this could be the method's name).

        Returns:
            The cached TimeBox or None if not fund for this ``gate_implementation``, ``cache_key``, and ``extra_id``.

        """
        return self._cache.get((gate_implementation.id, gate_implementation.locus, extra_id, cache_key))

    def flush(self) -> None:
        """Flush the CompositeCache."""
        self._cache = {}


def _build_gate_setting_node(
    locus: Locus,
    dictionary: dict[str, Any],
    path: Iterable[str],
    use_defaults: bool = True,
) -> SettingNode:
    """Build gate calibration settings tree node from a dictionary of settings.

    Args:
        locus: Locus component names to replace the wildcard character ``"*"`` in the calibration
            parameter names. One ``Setting`` will be generated for each component name in ``locus``.
            If there are no wildcard characters in ``cls.parameters``, this argument has no effect.
        dictionary: Dictionary of calibration data items. The keys are the names of the calibration data items,
            and the values are either :class:`Parameter` or :class:`Setting` instances.
        path: parts of the dotted name for the root node, if any.
        use_defaults: Iff True, return default values for calibration data items that have one.

    Returns:
        SettingNode containing the calibration data items.

    """
    node_name = ".".join(path)
    node = SettingNode(node_name, path=node_name)
    for key, value in dictionary.items():
        wildcard_keys = [key.replace("*", q) for q in locus] if "*" in key else [key]

        for wkey in wildcard_keys:
            new_path = (*tuple(path), wkey)
            if isinstance(value, dict):
                node.subtrees[wkey] = _build_gate_setting_node(locus, value, new_path, use_defaults=use_defaults)
            elif isinstance(value, Parameter):
                name = ".".join(new_path)
                node.settings[wkey] = Setting(value.model_copy(update={"name": name}), value=None, path=name)
            elif isinstance(value, Setting):
                name = ".".join(new_path)
                node.settings[wkey] = Setting(
                    value.parameter.model_copy(update={"name": name}),
                    value=value.value if use_defaults else None,
                    path=name,
                )
            else:
                raise TypeError(f"{wkey}: value {value} is neither a Parameter, Setting nor a dict.")
    return node
