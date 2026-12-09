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

"""The shape every component of a QPU shares: a name prefix followed by a positive index."""

from abc import ABC, abstractmethod
import re
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_serializer, model_validator


class _ComponentBase(BaseModel, ABC):
    """A component named by a prefix and a positive component index, as in ``QB7`` or ``COMPR3``.
    Subclasses provide the prefix and are used to define annotations.
    """

    model_config = ConfigDict(frozen=True)

    _prefix: ClassVar[str]
    """The prefix used as part of the name pattern for the component."""

    name: str
    """Name of the component: the prefix of its type followed by a positive integer."""

    @field_validator("name")
    @classmethod
    def _validate_name(cls: type[Self], name: str) -> str:
        """Reject a name no positive component index could be read from.

        Args:
            name: Name of the component.

        Returns:
            That name, unchanged.

        Raises:
            ValueError: The name is not :attr:`_prefix` followed by a positive integer.

        """
        match = re.fullmatch(rf"{cls._prefix}(?P<component_index>\d+)", name)
        if match is None or int(match["component_index"]) < 1:
            raise ValueError(
                f"Invalid {cls.__name__.lower()} name: {name!r}. "
                f"Expects the pattern '{cls._prefix}X' where X is a positive integer."
            )

        return name

    @model_validator(mode="before")
    @classmethod
    def _deserialize(cls: type[Self], data: Any) -> Any:
        """Read the component given either as itself, its name (e.g. ``"QB7"``) or its physical index (e.g. ``6``).

        Args:
            data: What the component was given as.

        Returns:
            The fields that name or index denotes, or *data* untouched when it is neither.

        """
        if isinstance(data, str):
            return {"name": data}
        if isinstance(data, int):
            return {"name": f"{cls._prefix}{cls._component_index_of(data)}"}

        return data

    @model_serializer
    def _serialize(self) -> str:
        """Dump the component as its name."""
        return self.name

    @classmethod
    def from_physical_index(cls: type[Self], physical_index: int) -> Self:
        """Build a component from its physical index.

        Args:
            physical_index: Physical index of the component.

        Returns:
            That component.

        Raises:
            ValidationError: No component of this kind carries that index.

        """
        return cls.model_validate(physical_index)

    @classmethod
    def _sort_by_physical_index(cls: type[Self], components: tuple[Self, ...]) -> tuple[Self, ...]:
        """Sort components by their physical index, e.g. ``("COMPR2", "COMPR1", "QB1", "QB2")``

        Args:
            components: The components of a QPU, in any order.

        Returns:
            The sorted components.

        """
        return tuple(sorted(components, key=lambda component: component.physical_index))

    @property
    def component_index(self) -> int:
        """One-based index of the component (e.g. ``QB7`` has component index 7)."""
        return int(self.name.removeprefix(self._prefix))

    @property
    @abstractmethod
    def physical_index(self) -> int:
        """Logic determining the physical index of each component. Depends on the component type."""

    @staticmethod
    @abstractmethod
    def _component_index_of(physical_index: int) -> int:
        """Retrieves the component index of a component from its physical index. Depends on the component type."""
