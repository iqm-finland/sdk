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

"""The tunable couplers joining the components of a QPU, which are the edges of its connectivity graph."""

from collections.abc import Mapping
from typing import Annotated, Any, Self, TypeAlias, cast

from pydantic import AfterValidator, BaseModel, ConfigDict, model_serializer, model_validator

from iqm.qecs.qpu.components.component import Component


def _sort_components_by_physical_index(components: tuple[Component, Component]) -> tuple[Component, Component]:
    """Order the two components a coupler joins, as in ``COMPR1``, ``QB1``, ``QB2``.

    Args:
        components: The two components the coupler connects, in any order.

    Returns:
        Those two components, ordered by physical index.

    """
    return cast(
        tuple[Component, Component],
        tuple(sorted(components, key=lambda component: component.physical_index)),
    )


ComponentPair: TypeAlias = Annotated[tuple[Component, Component], AfterValidator(_sort_components_by_physical_index)]
"""The two components a coupler joins, sorted by physical index, so either order names one pair."""


class Coupler(BaseModel):
    """A tunable coupler, which is one edge of a QPU connectivity graph."""

    model_config = ConfigDict(frozen=True)

    components: ComponentPair
    """The two components the coupler connects, ordered by physical index."""

    @model_validator(mode="before")
    @classmethod
    def _deserialize(cls: type[Self], data: Any) -> Any:
        """Read the coupler given as the pair of components it joins, such as ``("QB1", "COMPR1")``.

        Args:
            data: What the coupler was given as.

        Returns:
            The fields that pair denotes, or *data* untouched when it is a coupler or a mapping.

        """
        if isinstance(data, (Coupler, Mapping)):
            return data

        return {"components": data}

    @model_serializer
    def _serialize(self) -> tuple[str, str]:
        """Dump the coupler as the names of the two components it joins, which :meth:`_deserialize` reads back."""
        first, second = self.components
        return first.name, second.name

    @classmethod
    def _sort_by_physical_index(cls: type[Self], couplers: tuple[Self, ...]) -> tuple[Self, ...]:
        """Order couplers by the physical indices of the components they join, as in ``COMPR1-QB1``, ``QB1-QB2``.

        Args:
            couplers: The couplers of a QPU, in any order.

        Returns:
            Those couplers, ordered by the physical indices of their two components.

        """
        return tuple(
            sorted(
                couplers,
                key=lambda coupler: tuple(component.physical_index for component in coupler.components),
            )
        )

    @property
    def name(self) -> str:
        """Name of the coupler, after the two components it joins, as in ``QB1-QB2``."""
        return "-".join(component.name for component in self.components)


CouplerCollection: TypeAlias = Annotated[tuple[Coupler, ...], AfterValidator(Coupler._sort_by_physical_index)]
"""The couplers a QPU carries, read from the pairs of components they join, sorted by physical index."""
