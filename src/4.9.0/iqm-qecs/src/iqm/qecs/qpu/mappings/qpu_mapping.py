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

"""Base class defining key-value mappings where keys relate to QPU components and values are arbitrary but typed."""

from abc import abstractmethod
from collections.abc import Iterator, Mapping, MutableMapping
from functools import cache
from typing import Any, Self, TypeAlias, TypeVar, get_args

import pandas as pd
from pydantic import Field, RootModel, TypeAdapter, ValidationError

from iqm.qecs.qpu.base import QPU
from iqm.qecs.qpu.components import Component

QPUMappingKey: TypeAlias = Component | str | int | tuple[Component | str | int, ...]
"""A serialized QPU mapping key in any accepted format."""

Key = TypeVar("Key", bound=QPUMappingKey)
"""The type of a key that a subclass fixes, bound so that the lookups below may widen to a raw key."""

Value = TypeVar("Value")
"""The type of a value that a parametrization fixes."""


class _QpuMapping(RootModel[dict[Key, Value | None]], MutableMapping[Key, Value | None]):
    """Key-value pair data structure whose keys are fixed at instantiation, each holding a value of
    the type a subclass fixes, or ``None`` if the value is omitted.
    """

    root: dict[Key, Value | None] = Field(default_factory=dict)
    """The value held for each key, or ``None`` if omitted."""

    __hash__ = None  # type: ignore[assignment]
    """Unhashable, as every mutable mapping is."""

    @staticmethod
    @abstractmethod
    def _qpu_keys(qpu: QPU) -> tuple[Any, ...]:
        """Return every key of the QPU of the kind this subclass is keyed by, in QPU order."""

    def _fill(self, qpu: QPU) -> None:
        """Give every key of the QPU a value. For omitted key-value pairs, set the value to  ``None``."""
        # Written through root and not __setitem__ because the latter refuses the very keys being added here.
        self.root = {key: self.root.get(key) for key in self._qpu_keys(qpu)}

    @classmethod
    @cache
    def _key_adapter(cls) -> TypeAdapter[Any]:
        """Return the validator for the key type this class fixes."""
        return TypeAdapter(get_args(cls.model_fields["root"].annotation)[0])

    @classmethod
    @cache
    def _value_adapter(cls) -> TypeAdapter[Any]:
        """Return the validator for the value type this class fixes."""
        return TypeAdapter(get_args(cls.model_fields["root"].annotation)[1])

    @classmethod
    def _key_of(cls, key: QPUMappingKey) -> Any:
        """Return a raw key converted to the key type, raising :class:`KeyError` if it is not one."""
        try:
            return cls._key_adapter().validate_python(key)
        except ValidationError as error:
            raise KeyError(str(error)) from error

    @classmethod
    def _serialize_key(cls, key: Key) -> str:
        """Serialize a key in the form a calibration source writes, naming the locus it was measured on."""
        return str(cls._key_adapter().dump_python(key))

    def __getitem__(self, key: QPUMappingKey) -> Value | None:
        """Return the value stored in the mapping by its (serialized) key."""
        return self.root[self._key_of(key)]

    def get(self, key: QPUMappingKey, default: Value | None = None) -> Value | None:  # type: ignore[override]
        """Return the value of a key, or *default* if that value is omitted (``None``).

        Omitted values are stored as ``None`` on :attr:`root`, so unlike :meth:`dict.get`, the fallback applies to
        them instead of to a missing key. An invalid key raises :class:`KeyError`, as in :meth:`__getitem__`.
        """
        value = self[key]
        return value if value is not None else default

    def __setitem__(self, key: QPUMappingKey, value: Value | None) -> None:
        """Set the value of a (serialized) key in the mapping."""
        validated_key = self._key_of(key)
        if validated_key not in self.root:
            raise KeyError(f"QPU has no key {validated_key!r}. Value cannot be added.")

        self.root[validated_key] = self._value_adapter().validate_python(value)

    def __delitem__(self, key: QPUMappingKey) -> None:
        """Clear the value of a key rather than removing it, since the set of keys is fixed."""
        self.root[self._key_of(key)] = None

    def clear(self) -> None:
        """Empty every value held, keeping every key."""
        # Overrides the MutableMapping implementation, which pops until empty and so never terminates against a
        # __delitem__ that keeps the key.
        self.root = dict.fromkeys(self.root)

    def fill_with_default(self, default: Value) -> Self:
        """Copy the mapping, replacing every omitted value (``None``) by a default.

        Args:
            default: The value standing in for every key whose value is omitted (``None``).

        Returns:
            A new mapping of the same type holding the same keys, in which no value is omitted. The mapping itself
            is not modified.

        """
        return self.__class__({key: value if value is not None else default for key, value in self.root.items()})

    def to_dict(self, default: Value | None = None) -> dict[Key, Value]:
        """Copy the mapping into a plain dictionary, filling the omitted values with default if provided.
        If the default is ``None``, omitted values do not give rise to key-value pairs in the returned dict.
        To get the dict with omitted key-value pairs set as ``None``, just use ``dict(mapping)``.

        Args:
            default: The value standing in for every key whose value is omitted (``None``).
                Defaults to ``None`` if omitted.

        Returns:
            A new dictionary holding every key whose value is present, plus every key whose value is omitted
            mapped to ``default`` unless ``default`` is ``None``.

        """
        mapping = self.fill_with_default(default) if default is not None else self
        return {key: value for key, value in mapping.root.items() if value is not None}

    def to_series(self, name: str | None = None) -> pd.Series:
        """Copy the mapping into a pandas series with one entry per key, in key order.

        Args:
            name: The name of the series, which becomes the column name when series are joined into a dataframe.

        Returns:
            A series indexed by the serialized key (``"QB4"`` for a component, ``"QB4-QB10"`` for a pair of
            components). Omitted values (``None``) show as missing.

        """
        index = pd.Index([self._serialize_key(key) for key in self.root], name="key", dtype=object)
        return pd.Series(list(self.root.values()), index=index, name=name)

    def __repr__(self) -> str:
        """Return the representation of the mapping as a pandas series."""
        return repr(self.to_series())

    def _repr_html_(self) -> str:
        """Return the mapping as the HTML table of a one-column dataframe, which notebooks show in place of
        ``__repr__``.
        """
        return self.to_series("value").to_frame()._repr_html_()  # type: ignore[operator]  # noqa: SLF001

    def __iter__(self) -> Iterator[Key]:  # type: ignore[override]
        """Iterate over the keys in insertion order."""
        return iter(self.root)

    def __len__(self) -> int:
        """Return how many keys are present on the mapping."""
        return len(self.root)

    def __eq__(self, other: object) -> bool:
        """Compare against any mapping by key-value pairs, which allows comparison against a plain dict."""
        if self is other:
            return True
        if isinstance(other, _QpuMapping):
            return self.root == other.root
        if isinstance(other, Mapping):
            return self.root == dict(other)

        return False
