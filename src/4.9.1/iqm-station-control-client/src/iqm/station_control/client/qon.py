# Copyright 2025 IQM Quantum Computers Oyj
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

"""Qualified observation name parsing and creation."""

from __future__ import annotations

from collections.abc import Iterable
from enum import StrEnum
import logging
from typing import Annotated, Any, Final, TypeAlias

from pydantic import Field
from pydantic.dataclasses import dataclass

from exa.common.errors.iqm_error import ConflictError, NotFoundError, UnknownObservationError, ValidationError
from iqm.station_control.interface.models import ObservationBase

logger = logging.getLogger(__name__)


_FIELD_SEPARATOR: Final[str] = "."
"""Separates fields/settings tree path elements in an Observation dut_field."""

_SUFFIX_SEPARATOR: Final[str] = ":"
"""Separates suffixes in an Observation dut_field."""

LOCUS_SEPARATOR: Final[str] = "__"
"""Separates QPU components in a locus string."""

_PATTERN: Final[str] = r"^[A-Za-z0-9_]+$"
"""Regex that most observation name parts must follow."""

_QPU_COMPONENT_PATTERN: Final[str] = r"^[A-Za-z_][A-Za-z0-9_-]*$"
"""Regex that QPU component names must follow."""

Locus: TypeAlias = tuple[str, ...]
"""Sequence of QPU component physical names a quantum operation acts on. The order may matter."""

Suffixes: TypeAlias = dict[str, str]
"""Suffixes in a dut_field, split into key/value pairs."""


def locus_to_locus_str(locus: Iterable[str]) -> str:
    """Convert a locus into a locus string."""
    return LOCUS_SEPARATOR.join(locus)


def locus_str_to_locus(locus_str: str) -> Locus:
    """Convert a locus string into a locus."""
    return tuple(locus_str.split(LOCUS_SEPARATOR))


class Domain(StrEnum):
    """Known observation domains/categories."""

    CONTROLLER_SETTING = "controllers"
    """Settings for the control instruments. Calibration data."""
    GATE_PARAMETER = "gates"
    """Parameters for quantum operations. Calibration data."""
    CHARACTERIZATION = "characterization"
    """Characterization data for the QPU."""
    METRIC = "metrics"
    """Quality metrics for quantum operations."""
    GATE_DEFINITION = "gate_definitions"
    """Definitions of the quantum operations."""


def _parse_suffixes(suffixes: Iterable[str]) -> Suffixes:
    """Parse the given suffixes and return them in a sorted dictionary."""
    suffix_dict = {}
    for suffix in suffixes:
        if "=" not in suffix:
            raise ValidationError(f"Invalid suffix: {suffix}")
        key, value = suffix.split("=")
        suffix_dict[key] = value
    # We're sorting the suffixes to ensure that the suffixes are always in the same order
    # (they are supposed to be in lexical order according to the key)
    return dict(sorted(suffix_dict.items()))


def _encode_suffixes(suffixes: Suffixes) -> str:
    """Render the given suffixes into a dut_field substring."""
    return "".join(f"{_SUFFIX_SEPARATOR}{k}={v}" for k, v in sorted(suffixes.items()))


@dataclass(frozen=True, config={"extra": "forbid"})  # do not allow unknown keyword args
class QON:
    """ABC for qualified observation names.

    Used for representing, creating and parsing observation names that conform to the current convention.
    When the convention changes, the first thing you should do is to update the classes
    in this module.

    .. note::

       This class provides a somewhat reliable way to encode more than one data item in
       :attr:`ObservationBase.dut_field`, aka "observation name". Eventually a more viable
       solution could be to give each of these items their own fields in the observation structure.

    """

    @property
    def domain(self) -> Domain:
        """Type/purpose of the observation."""
        raise NotImplementedError

    def __str__(self) -> str:
        """String representation of the qualified observation name."""
        raise NotImplementedError

    @classmethod
    def from_str(cls, name: str) -> QON:
        """Parse an observation name into a QON object.

        Args:
            name: Observation name (aka dut_field) to parse.

        Returns:
            Corresponding qualified observation name object.

        Raises:
            ValidationError: Failed to parse ``name`` because it was syntactically incorrect.
            UnknownObservationError: Failed to parse ``name`` because it contains unknown elements.

        """
        parts = name.split(_FIELD_SEPARATOR, maxsplit=2)
        if len(parts) < 3:
            raise ValidationError("Unparseable observation name.")

        # check the category/domain of the observation
        match parts[0]:
            case Domain.METRIC:
                return QONMetric._parse(parts[1], parts[2])
            case Domain.CHARACTERIZATION if parts[1] == "model":
                return QONCharacterization._parse(parts[2])
            case Domain.CHARACTERIZATION if parts[1] == "gate_properties":
                return QONGateCharacterization._parse(parts[2])
            case Domain.CHARACTERIZATION if parts[1] == "other":
                return QONOther._parse(parts[2])  # user-defined namespace
            case Domain.CONTROLLER_SETTING:
                return QONControllerSetting._parse(parts[1], parts[2])
            case Domain.GATE_PARAMETER:
                return QONGateParam._parse(parts[1], parts[2])
            case Domain.GATE_DEFINITION:
                return QONGateDefinition._parse(parts[1], parts[2])

        raise UnknownObservationError("Unknown observation domain.")


@dataclass(frozen=True)
class QONOther(QON):
    """QON representing arbitrary user-defined observations.

    Has the form ``characterization.other.*``.
    """

    rest: str
    """User-defined observation name part, can contain further dots."""

    @property
    def domain(self) -> Domain:
        return Domain.CHARACTERIZATION

    def __str__(self) -> str:
        return _FIELD_SEPARATOR.join([self.domain, "other", self.rest])

    @classmethod
    def _parse(cls, rest: str) -> QONOther:
        """Parse a user-defined observation name."""
        return cls(rest=rest)


@dataclass(frozen=True)
class QONGateDefinition(QON):
    """QON representing a part of a quantum operation definition.

    Quantum operation properties have the form ``gate_definitions.{gate}.*``.

    Implementation properties have the form ``gate_definitions.{gate}.{implementation}.*``.
    """

    gate: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate/quantum operation."""

    implementation: str | None
    """Name of the gate implementation, or None if not an implementation property."""

    quantity: str
    """Name of the quantity described by the observation."""

    @property
    def domain(self) -> Domain:
        return Domain.GATE_DEFINITION

    def __str__(self) -> str:
        if self.implementation is None:
            return _FIELD_SEPARATOR.join([self.domain, self.gate, self.quantity])
        return _FIELD_SEPARATOR.join([self.domain, self.gate, self.implementation, self.quantity])

    @classmethod
    def _parse(cls, gate: str, rest: str) -> QONGateDefinition:
        """Parse a gate definition observation name."""
        parts = rest.split(_FIELD_SEPARATOR, maxsplit=1)
        if len(parts) < 2:
            # gate property
            return cls(
                gate=gate,
                implementation=None,
                quantity=rest,
            )
        if len(parts) > 2:
            raise ValidationError("gate_definitions observation name has more than 3 parts")

        # implementation property
        return QONGateDefinition(
            gate=gate,
            implementation=parts[0],
            quantity=parts[1],
        )


@dataclass(frozen=True, kw_only=True)
class LocusQON(QON):
    """ABC for QONs associated with a locus."""

    locus_str: str
    """Sequence of names of QPU components to which the observation applies, encoded into a string."""

    @property
    def locus(self) -> Locus:
        """Locus of the observation."""
        return locus_str_to_locus(self.locus_str)


@dataclass(frozen=True)
class QONCharacterization(QON):
    """QON representing a QPU property.

    Has the form ``characterization.model.{component}.{property}``

    Can parse e.g.

    characterization.model.QB5.t2_time

        component: QB5
        quantity: t2_time

    characterization.model.QB1.init_error:herald=measure_fidelity.constant:measure=measure.constant

        component: QB1
        quantity: init_error
        suffixes: {"herald": "measure_fidelity.constant", "measure": "measure.constant"}
    """

    component: str
    """Names of QPU component(s) that the observation describes."""

    quantity: str
    """Name of the quantity described by the observation."""

    suffixes: Suffixes = Field(default_factory=dict)
    """Suffixes defining the quantity further (if any)."""

    @property
    def domain(self) -> Domain:
        return Domain.CHARACTERIZATION

    @property
    def suffix_str(self) -> str:
        """Return the all the suffixes encoded into a dut_field fragment."""
        return _encode_suffixes(self.suffixes)

    def __str__(self) -> str:
        name = _FIELD_SEPARATOR.join([self.domain, "model", self.component, self.quantity])
        return name + self.suffix_str

    @classmethod
    def _parse(cls, rest: str) -> QONCharacterization:
        """Parse a characterization observation name."""
        parts, suffixes = _split_obs_name(rest, maxsplit=1)
        if len(parts) < 2:
            raise ValidationError("characterization.model observation name has less than 4 parts")

        component, quantity = parts
        return cls(
            component=component,
            quantity=quantity,
            suffixes=suffixes,
        )


@dataclass(frozen=True)
class QONGateCharacterization(LocusQON):
    """QON representing an auxiliary gate property, used e.g. during calibration or preprocessing.

    Has the form ``characterization.gate_properties.{gate}.{implementation}.{locus_str}.{quantity}``.
    """

    gate: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate/quantum operation."""
    implementation: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate implementation."""
    quantity: str
    """Name of the property. May have further dotted structure."""

    @property
    def domain(self) -> Domain:
        return Domain.CHARACTERIZATION

    def __str__(self) -> str:
        return _FIELD_SEPARATOR.join(
            [self.domain, "gate_properties", self.gate, self.implementation, self.locus_str, self.quantity]
        )

    @classmethod
    def _parse(cls, rest: str) -> QONGateCharacterization:
        """Parse a gate characterization observation name."""
        parts = rest.split(_FIELD_SEPARATOR, maxsplit=3)
        if len(parts) < 4:
            raise ValidationError("characterization.gate_properties observation name has less than 6 parts")
        gate, implementation, locus_str, quantity = parts
        return cls(
            gate=gate,
            implementation=implementation,
            locus_str=locus_str,
            quantity=quantity,
        )


class QONMetricRegistry:
    """Registry for QONMetric subclasses, mapping method names to parser classes.

    Allows extensible registration of new metric parsing strategies for new methods.
    """

    _registry: dict[str, type[QONMetric]] = {}
    """Mapping from QONMetric method name to the subclass that handles it."""
    _inv_registry: dict[type[QONMetric], frozenset[str]] = {}
    """Mapping from QONMetric subclass to the methods it handles."""

    @classmethod
    def register(cls, method_names: Iterable[str]):
        """Decorator for registering a QONMetric subclass as the parser for one or more method names.

        Args:
            method_names: One or more method names to associate with the subclass.

        Returns:
            The decorator function.

        """

        def decorator(subclass: type[QONMetric]):  # noqa: ANN202
            for name in method_names:
                if (owner := cls._registry.get(name)) is not None:
                    raise ConflictError(f"Method {name} already registered to {owner.__name__}")
                cls._registry[name] = subclass
            cls._inv_registry[subclass] = frozenset(method_names)
            return subclass

        return decorator

    @classmethod
    def get_parser(cls, method_name: str) -> type[QONMetric]:
        """Retrieve the parser class for a given method name.

        Args:
            method_name: The method name to look up.

        Returns:
            The QONMetric subclass registered for the method.

        Raises:
            UnknownObservationError: ``method_name`` is not registered.

        """
        try:
            return cls._registry[method_name]
        except KeyError:
            raise UnknownObservationError("Unknown quality metric.")

    @classmethod
    def registered_methods(cls) -> list[str]:
        """Get a list of all registered method names.

        Returns:
            List of registered method names.

        """
        return list(cls._registry.keys())


@dataclass(frozen=True, kw_only=True)
class QONMetric(LocusQON):
    """Base class for QON representing a gate or system quality metric.

    Subclasses implement parsing and string representation for specific methods.
    """

    method: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the method by which the metric was measured."""
    metric: Annotated[str, Field(pattern=r"^[A-Za-z_0-9][A-Za-z0-9_]*$")]
    """Measured metric."""
    suffixes: Suffixes = Field(default_factory=dict)
    """Suffixes defining the metric further (if any)."""

    def __post_init__(self):
        if self.method not in QONMetricRegistry._inv_registry[self.__class__]:
            raise UnknownObservationError(
                f"{self.__class__.__name__} is not registered to handle the method {self.method}"
            )

    @property
    def domain(self) -> Domain:
        """Return the QON domain for metrics."""
        return Domain.METRIC

    @property
    def suffix_str(self) -> str:
        """Return the all the suffixes encoded into a dut_field fragment."""
        return _encode_suffixes(self.suffixes)

    @classmethod
    def _parse(cls, method: str, method_specific_part: str) -> QONMetric:
        """Parse a metric observation name using the appropriate registered subclass.

        Args:
            method: The method name.
            method_specific_part: The method-specific part of the metric observation name.

        Returns:
            Parsed metric name.

        Raises:
            UnknownObservationError: ``method`` is not registered.

        """
        parser_cls = QONMetricRegistry.get_parser(method)
        return parser_cls._parse(method, method_specific_part)


@QONMetricRegistry.register(
    [
        "rb",
        "irb",
        "ssro",
        "restless_ssro",
        "rrc",
        "qndness",
        "msmt_qndness",
        "npopex_echo",
        "npopex_long",
        "coherence_cz",
        "ncz_swap",
        "entanglement_coherence",
        "conditional_reset",
        "lru_benchmark",
    ]
)
@dataclass(frozen=True, kw_only=True)
class QONGateMetric(QONMetric):
    """QON representing a gate quality metric.

    Has the form ``metrics.{method}.{method_specific_part}``.

    Can parse/represent e.g. the following metrics:

    ``metrics.ssro.measure.constant.QB1.fidelity:par=d1:aaa=bbb``

    ::
        method: ssro
        gate: measure
        implementation: constant
        locus_str: QB1
        metric: fidelity
        suffixes: {"aaa": "bbb", "par": "d1"}

    ``metrics.ssro.measure.constant.QB1.fidelity``

        method: ssro
        gate: measure
        implementation: constant
        locus_str: QB1
        metric: fidelity
        suffixes: {}

    ``metrics.rb.prx.drag_crf.QB4.fidelity:par=d2``

        method: rb
        gate: prx
        implementation: drag_crf
        locus_str: QB4
        metric: fidelity
        suffixes: {"par": "d2"}

    ``metrics.irb.circuit.random_circuit.QB4.fidelity:par=d2``

        method: irb
        gate: circuit
        implementation: random_circuit
        locus_str: QB4
        metric: fidelity
        suffixes: {"par": "d2"}

    """

    gate: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate/quantum operation."""
    implementation: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate implementation."""

    def __str__(self) -> str:
        parts = [self.domain, self.method, self.gate, self.implementation, self.locus_str, self.metric]
        name = _FIELD_SEPARATOR.join(parts)
        return name + self.suffix_str

    @classmethod
    def _parse(cls, method: str, method_specific_part: str) -> QONGateMetric:
        """Parse a metric observation name that includes a gate and an implementation.

        Args:
            method: The method name.
            method_specific_part: The method-specific part of the metric observation name.

        Returns:
            Parsed metric name.

        Raises:
            ValidationError: Observation name is malformed.

        """
        parts, suffixes = _split_obs_name(method_specific_part, maxsplit=3)
        if len(parts) < 4:
            raise ValidationError(f"{method} gate quality metric name has less than 6 parts")
        gate, implementation, locus_str, metric = parts
        return cls(
            method=method,
            gate=gate,
            implementation=implementation,
            locus_str=locus_str,
            metric=metric,
            suffixes=suffixes,
        )


@QONMetricRegistry.register(
    [
        "ghz_state",
        "coherence_gef",
        "relaxation_ef",
        "simultaneous_coherence_gef",
        "surface_code_memory",
        "t1_coupled",
    ]
)
@dataclass(frozen=True, kw_only=True)
class QONSystemMetric(QONMetric):
    """QON representing a system quality metric.

    Has the form ``metrics.{method}.{locus_str}.{metric}``.

    Can parse/represent e.g. the following metrics:

    ``metrics.ghz_state.QB1__QB2.coherence_lower_bound``

        method: ghz_state
        locus_str: QB1__QB2
        metric: coherence_lower_bound

    ``metrics.surface_code_memory.QB3__QB4__QB9.logical_error_rate:d=3:n=20:state=0``

        method: surface_code_memory
        locus_str: QB3__QB4__QB9
        metric: logical_error_rate
        suffixes: {"d": "3", "n": "20", "state": "0"}

    Subclasses implement parsing and string representation for specific methods.
    """

    def __str__(self) -> str:
        parts = [self.domain, self.method, self.locus_str, self.metric]
        name = _FIELD_SEPARATOR.join(parts)
        return name + self.suffix_str

    @classmethod
    def _parse(cls, method: str, method_specific_part: str) -> QONSystemMetric:
        """Parse a metric observation name without a gate or an implementation.

        Args:
            method: The method name.
            method_specific_part: The method-specific part of the metric observation name.

        Returns:
            Parsed metric name.

        Raises:
            ValueError: Observation name is malformed.

        """
        parts, suffixes = _split_obs_name(method_specific_part, maxsplit=1)
        if len(parts) < 2:
            raise ValidationError(f"{method} system quality metric name has less than 4 parts")
        locus_str, metric = parts
        return cls(
            method=method,
            locus_str=locus_str,
            metric=metric,
            suffixes=suffixes,
        )


@dataclass(frozen=True)
class QONControllerSetting(QON):
    """QON representing a controller setting observation.

    Has the form ``controllers.{component}.{controller_path}.{setting}``.
    """

    component: Annotated[str, Field(pattern=_QPU_COMPONENT_PATTERN)]
    """Name of QPU component that the controller controls."""

    controller_path: tuple[str, ...]
    """Names of the controllers and subcontrollers.

    NOTE: The first controller path element is not the same as in Station Control, where it
    includes :attr:`component`.
    """

    setting: str
    """Name of the controller setting."""

    @property
    def domain(self) -> Domain:
        return Domain.CONTROLLER_SETTING

    def __str__(self) -> str:
        return _FIELD_SEPARATOR.join([self.domain, self.component, *self.controller_path, self.setting])

    @classmethod
    def _parse(cls, component: str, rest: str) -> QONControllerSetting:
        """Parse a controller setting observation name."""
        parts = rest.split(_FIELD_SEPARATOR, maxsplit=5)  # a finite number of splits should be enough
        return cls(
            component=component,
            controller_path=tuple(parts[:-1]),
            setting=parts[-1],
        )


@dataclass(frozen=True)
class QONGateParam(LocusQON):
    """QON representing a gate parameter observation.

    Has the form ``gates.{gate}.{implementation}.{locus_str}.{parameter}``.
    """

    gate: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate/quantum operation."""
    implementation: Annotated[str, Field(pattern=_PATTERN)]
    """Name of the gate implementation."""
    parameter: str
    """Name of the gate parameter. May have further dotted structure."""

    @property
    def domain(self) -> Domain:
        return Domain.GATE_PARAMETER

    def __str__(self) -> str:
        return _FIELD_SEPARATOR.join([self.domain, self.gate, self.implementation, self.locus_str, self.parameter])

    @classmethod
    def _parse(cls, gate: str, rest: str) -> QONGateParam:
        """Parse a gate parameter observation name."""
        parts = rest.split(_FIELD_SEPARATOR, maxsplit=2)
        if len(parts) < 3:
            raise ValidationError("Gate parameter observation name has less than 5 parts")
        implementation, locus_str, param = parts
        return cls(
            gate=gate,
            implementation=implementation,
            locus_str=locus_str,
            parameter=param,
        )


def _split_obs_name(obs_name: str, *, maxsplit: int = -1) -> tuple[list[str], Suffixes]:
    """Split the given observation name into path elements and suffixes."""
    # some observation names may have suffixes, split them off
    fragments = obs_name.split(_SUFFIX_SEPARATOR)
    suffixes = _parse_suffixes(fragments[1:])

    # split the path elements
    path = fragments[0].split(_FIELD_SEPARATOR, maxsplit=maxsplit)
    return path, suffixes


def _convert_to_float(value: Any) -> float:
    """Attempt to convert the given value to float.

    Raises:
        ValidationError: Conversion not possible.

    """
    try:
        return float(value)  # type: ignore[arg-type]
    except (ValueError, TypeError) as e:
        raise ValidationError(f"Cannot convert value to float: {type(value)}") from e


class ObservationFinder(dict):
    """Query structure for a set of observations.

    This class enables reasonably efficient filtering of an observation set based on the observation
    name elements (e.g. find all T1 times / parameters of a particular gate/impl/locus etc. in the set).

    The class has utility methods for querying specific types observations. The idea is to keep
    all the logic related to the structure of the observation names encapsulated in this class/module.

    .. note::

       Some utility methods like :meth:`get_gate_fidelity` have a fairly vague definition. For example, this
       particular method returns a generically relevant fidelity metric for each gate/implementation, with
       no particular promises about how it was exactly measured, and the returned metric may change to a different
       fidelity metric at any time if the quality metric set contents change. Hence these methods should only
       be used in cases where no specific, rigorously defined metric is needed.

    Currently implemented using a nested dictionary that follows the dotted structure of the observation names.
    The nested dictionary is not ideal for all searches/filterings, but it's just an implementation detail that
    can be improved later on without affecting the public API of this class.

    .. warning::

       This class is an experimental interface to the quality metrics and calibration data.
       The API may change considerably in the next versions *with no backwards compatibility*.

    Args:
        observations: Observations to include in the query structure.
        skip_unparseable: If True, ignore any observation whose name cannot be parsed, otherwise
            raise an exception.

    """

    def __init__(self, observations: Iterable[ObservationBase], skip_unparseable: bool = False):
        def parse_observation_into_dict(name: str, dictionary: dict[str, Any]) -> tuple[dict[str, Any], str, Suffixes]:
            """Help insert the given observation name, split into path elements, into a nested dictionary.

            The returned values allow the caller to insert whatever they want under the last path element
            of ``name`` in the nested dict.

            Args:
                name: Observation name (aka dut_field) to be split into path elements.
                dictionary: Nested dictionary in which the path elements of ``name`` are inserted.

            Returns:
                * The sub-dict corresponding to the second-last path element of ``name``.
                * Last path element of ``name``.
                * Suffixes in ``name``.

            Raises:
                ValidationError: Failed to parse ``name`` because it was syntactically incorrect.
                UnknownObservationError: Failed to parse ``name`` because it contains unknown elements.

            """
            path, suffixes = _split_obs_name(name)
            # check the category/domain of the observation
            match path[0]:
                case Domain.METRIC:
                    if len(path) < 4:
                        raise ValidationError("Quality metric observation name has less than 4 parts.")
                case Domain.CHARACTERIZATION:
                    if len(path) < 4:
                        raise ValidationError("Characterization observation name has less than 4 parts.")
                case Domain.CONTROLLER_SETTING:
                    if len(path) < 3:
                        raise ValidationError("Controller setting observation name has less than 3 parts.")
                case Domain.GATE_PARAMETER:
                    if len(path) < 5:
                        raise ValidationError("Gate parameter observation name has less than 5 parts.")
                case Domain.GATE_DEFINITION:
                    if len(path) < 3:
                        raise ValidationError("Gate definition observation name has less than 3 parts.")
                case _:
                    raise UnknownObservationError("Unknown observation domain.")
            for path_element in path[:-1]:
                dictionary = dictionary.setdefault(path_element, {})
            return dictionary, path[-1], suffixes

        for obs in observations:
            try:
                leaf_node, last_element, suffixes = parse_observation_into_dict(obs.dut_field, self)
                # NOTE to handle suffixes, we for now concatenate them with the last path element
                metric_key = last_element + _encode_suffixes(suffixes)
                if (existing_obs := leaf_node.get(metric_key)) is not None:
                    logger.warning(
                        "Repeated observations: using %s, ignoring %s",
                        existing_obs.dut_field,
                        obs.dut_field,
                    )
                else:
                    leaf_node[metric_key] = obs
            except (ValidationError, UnknownObservationError) as err:
                message = f"{obs.dut_field}: {err}"
                if skip_unparseable:
                    logger.warning(message)
                else:
                    raise err.__class__(message)

    def _build_dict(self, pre_path: Iterable[str], keys: Iterable[str], post_path: Iterable[str]) -> dict[str, float]:
        """Get the same property for multiple path elements, if it exists.

        Follows ``pre_path`` to a base node, then for every item in ``keys`` follows ``[key] + post_path``
        and gets the corresponding value.

        Args:
            pre_path: Initial path in the tree to the base node.
            keys: Path elements under the base node to retrieve.
            post_path: Final path to follow for each of ``keys``.

        Returns:
            Mapping from ``keys`` to the corresponding values. If a key is missing or
            ``[key] + post_path`` could not be followed, that particular key does not appear in the mapping.

        Raises:
            NotFoundError: Could not follow ``pre_path``.

        """
        base_node: dict[str, Any] = self
        for step in pre_path:
            next_node = base_node.get(step)
            if not next_node or not isinstance(next_node, dict):
                raise NotFoundError(f"pre_path step {step} could not be found")
            base_node = next_node

        result = {}
        for key in keys:
            node: dict[str, Any] | ObservationBase | None = base_node.get(key)
            if node:
                for step in post_path:
                    if isinstance(node, ObservationBase):
                        break  # skip this key
                    if isinstance(node, dict):
                        node = node.get(step)
                        if not node:
                            break  # skip this key
                    else:
                        break  # skip this key
                else:
                    if isinstance(node, ObservationBase):
                        try:
                            result[key] = _convert_to_float(node.value)
                        except (ValueError, TypeError):
                            pass  # skip this key if conversion fails
        return result

    def _follow_path(self, path: Iterable[str]) -> dict[str, Any] | ObservationBase:
        """Follow ``path``, return the final node/value."""
        node: dict[str, Any] | ObservationBase = self
        for step in path:
            if isinstance(node, ObservationBase):
                raise NotFoundError(f"path step '{step}' could not be found")
            next_node = node.get(step)
            if next_node is None:
                raise NotFoundError(f"path step '{step}' could not be found")
            node = next_node
        return node

    def _get_path_value(self, path: Iterable[str]) -> float:
        """Follow ``path``, return the final value."""
        node = self._follow_path(path)
        if not isinstance(node, ObservationBase):
            raise ValidationError(f"path {path} does not end in an observation")
        return _convert_to_float(node.value)

    def _get_path_node(self, path: Iterable[str]) -> dict[str, Any]:
        """Follow ``path``, return the final node."""
        node = self._follow_path(path)
        if isinstance(node, ObservationBase):
            raise ValidationError(f"path {path} does not end in a node")
        return node

    def get_coherence_times(self, components: Iterable[str]) -> tuple[dict[str, float], dict[str, float]]:
        """T1 and T2 coherence times for the given QPU components.

        If not found, the component will not appear in the corresponding dict.
        """
        try:
            t1 = self._build_dict(["characterization", "model"], components, ["t1_time"])
            t2 = self._build_dict(["characterization", "model"], components, ["t2_time"])
        except NotFoundError as exc:
            logger.warning("Missing characterization.model data: %s", exc)
            return {}, {}

        return t1, t2

    def get_gate_duration(self, gate_name: str, impl_name: str, locus: Locus) -> float | None:
        """Duration for the given gate/implementation/locus (in s), or None if not found."""
        locus_str = locus_to_locus_str(locus)
        try:
            return self._get_path_value(["gates", gate_name, impl_name, locus_str, "duration"])
        except NotFoundError:
            logger.warning("Missing duration for %s.%s.%s", gate_name, impl_name, locus_str)
            return None

    @staticmethod
    def _find_first_in_node(node: dict[str, ObservationBase], quantity: str, required_suffix: str = "") -> float | None:
        """Return the value of ``quantity`` with ``required_suffix`` in leaf ``node``, or None if not present."""
        for name, obs in node.items():
            parts, _ = _split_obs_name(name, maxsplit=0)
            if parts[0] == quantity and required_suffix in name:
                return _convert_to_float(obs.value)
        return None

    def get_gate_fidelity(self, gate_name: str, impl_name: str, locus: Locus) -> float | None:
        """Fidelity of the given gate/implementation/locus, or None if not found.

        .. note::

           This method makes no specific promises about the metrics returned, other than that they
           describe the fidelity of the requested gate/implementation/locus, and thus can be interpreted as
           ``fidelity = 1 - error``.
           The returned metric may change to a different fidelity metric at any time if the quality metric
           set contents change.

        Returns:
            Most relevant metric for representing the fidelity of ``gate_name``. For measurements
            this is the assignment fidelity, for unitary gates the RB or IRB fidelity.  None if it is not
            available.

        """
        locus_str = locus_to_locus_str(locus)

        def get_metric(method: str, quantity: str, required_suffix: str) -> float | None:
            """Try to find the requested metric."""
            try:
                node = self._get_path_node(["metrics", method, gate_name, impl_name, locus_str])
            except NotFoundError:
                suffix_msg = f" (with suffix {required_suffix})" if required_suffix else ""
                logger.warning(
                    "Missing metric '%s'%s for %s.%s.%s", quantity, suffix_msg, gate_name, impl_name, locus_str
                )
                return None

            # return the first metric with the correct name and suffix
            return self._find_first_in_node(node, quantity, required_suffix)

        # NOTE the metrics we return here are current standard quality metrics (as shown in
        # IQM Server dashboard) for each gate.
        match gate_name:
            case "measure" | "measure_fidelity":
                error = get_metric("ssro", "assignment_error", ":herald=")  # any herald op will do
                if error is None:
                    # backwards compatibility
                    return get_metric("ssro", "fidelity", "")
                return 1 - error
            case "prx":
                return get_metric("rb", "fidelity", ":par=d2")
            case _:
                # irb is the default method for gate fidelity
                return get_metric("irb", "fidelity", ":par=d2")

    def get_measure_errors(self, gate_name: str, impl_name: str, locus: Locus) -> tuple[float, float] | None:
        """Measurement errors of the given gate/implementation/locus, or None if not found."""
        locus_str = locus_to_locus_str(locus)
        try:
            node = self._get_path_node(["metrics", "ssro", gate_name, impl_name, locus_str])
            error_0_to_1 = self._find_first_in_node(node, "error_0_to_1", "")
            error_1_to_0 = self._find_first_in_node(node, "error_1_to_0", "")
            if error_0_to_1 is None or error_1_to_0 is None:
                raise NotFoundError("")
        except NotFoundError:
            logger.warning("Missing errors for %s.%s.%s.", gate_name, impl_name, locus_str)
            return None

        return _convert_to_float(error_0_to_1), _convert_to_float(error_1_to_0)

    def get_measure_repeatability(self, gate_name: str, impl_name: str, locus: Locus) -> float | None:
        """Repeatability of the measurement and given implementation/locus, or None if not found."""
        locus_str = locus_to_locus_str(locus)
        try:
            return self._get_path_value(["metrics", "qndness", gate_name, impl_name, locus_str, "repeatability"])
        except NotFoundError:
            logger.warning("Missing repeatability for %s.%s.%s.", gate_name, impl_name, locus_str)
            return None

    def get_qubit_frequency(self, qubit: str) -> float | None:
        """Qubit drive frequency, or None if not found."""
        try:
            return self._get_path_value(["controllers", qubit, "drive", "frequency"])
        except NotFoundError:
            logger.warning(f"Missing drive frequency for {qubit}.")
            return None
