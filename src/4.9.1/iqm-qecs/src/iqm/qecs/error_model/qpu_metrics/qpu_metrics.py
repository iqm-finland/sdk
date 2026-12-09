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

"""Base class for a collection of metrics of a station hosting a QPU. The QPU can be a real backend or an IQM fake
backend.
"""

from collections.abc import Generator, Mapping
import json
from typing import Any, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator

from iqm.qecs.qpu import QPU, Component
from iqm.qecs.qpu.mappings import ComponentPairMapping, QPUMappingKey


class QPUMetrics(BaseModel):
    """Maps each metric a subclass declares to its values, keyed by the locus corresponding to that metric."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    qpu: QPU
    """The QPU defining the keys on which the metric mappings are indexed."""

    @model_validator(mode="before")
    @classmethod
    def _default_unmeasured_metrics(cls, data: Any) -> Any:
        """Drop a metric explicitly given ``None`` to let the pydantic field's default factory fill it instead.

        Args:
            data: The raw input being validated.

        Returns:
            The same input, with any metric mapped to ``None`` removed.

        """
        if isinstance(data, Mapping):
            # "key not in cls.metric_names()" both keeps the "qpu" key
            # *and* keeps other invalid keys for pydantic to raise errors later
            return {key: value for key, value in data.items() if value is not None or key not in cls.metric_names()}

        return data

    @model_validator(mode="after")
    def _validate_qpu_mapping_keys(self) -> Self:
        """Reject key-value pairs on mappings where the key is not one the QPU offers that metric.

        Returns:
            The same class instance, unchanged but validated.

        Raises:
            ValueError: A metric on a mapping has a key-value pair whose key does not belong to the QPU.

        """
        qpu_keys = {metric: set(mapping._qpu_keys(self.qpu)) for metric, mapping in self}
        invalid_data = {
            metric: unknown_loci
            for metric, mapping in self
            if (unknown_loci := sorted(mapping._serialize_key(key) for key in mapping if key not in qpu_keys[metric]))
        }
        if invalid_data:
            raise ValueError(f"Values taken on loci that don't exist on the QPU: {invalid_data}.")

        return self

    @model_validator(mode="after")
    def _fill_unmeasured_keys(self) -> Self:
        """Set every missing QPU mapping key's value to ``None`` so that every mapping has all its valid keys.

        Returns:
            The same class instance with missing keys of QPU mappings now set by taking the ``None`` value.

        """
        for _, mapping in self:
            mapping._fill(self.qpu)

        return self

    def __iter__(self) -> Generator[tuple[str, Any], None, None]:
        """Iterate over the metrics as ``(name, mapping)`` pairs, including the unmeasured keys.

        Returns:
            A generator yielding those ``(name, mapping)`` pairs.

        """
        # Through metric_names, so the one field that is no metric is named in one place only.
        for name in self.metric_names():
            yield name, getattr(self, name)

    def to_dataframe(self) -> pd.DataFrame:
        """Copy the metrics into a pandas dataframe with one row per key and one column per metric.

        Returns:
            A dataframe whose rows are the serialized keys of the metrics (components such as ``"QB4"`` first, then
            pairs of components such as ``"QB4-QB10"``) and whose columns are the metrics, in declaration order. A
            metric is missing on the keys it is not defined for, or has no value for.

        """
        df_data = {name: mapping.to_series(name) for name, mapping in self}
        return pd.concat(df_data.values(), axis=1, sort=False)

    def __repr__(self) -> str:
        """Return the representation of the metrics as a pandas dataframe."""
        return repr(self.to_dataframe())

    def _repr_html_(self) -> str:
        """Return the metrics as HTML tables, which notebooks show in place of ``__repr__``.

        Metrics on components and metrics on pairs of components have different keys, so they are shown in separate
        tables, each with a heading, rather than in one table with mostly missing cells. A table is left out if
        no metric is defined on that kind of key.
        """
        # Each kind gets its own series, so the other kind's keys never appear as all-missing rows.
        sections = (
            (
                "Components",
                tuple(m.to_series(n) for n, m in self if not isinstance(m, ComponentPairMapping)),
            ),
            (
                "Component pairs",
                tuple(m.to_series(n) for n, m in self if isinstance(m, ComponentPairMapping)),
            ),
        )
        tables = tuple(
            "\n".join(
                (
                    f"<p><b>{title}</b></p>",
                    f"{pd.concat(series, axis=1, sort=False)._repr_html_()}",  # type: ignore[operator]  # noqa: SLF001
                )
            )
            for title, series in sections
            if series
        )

        return "\n".join(tables)

    @classmethod
    def metric_names(cls) -> tuple[str, ...]:
        """The names of the metrics available on the class.

        Returns:
            The metrics' names, in the order the fields are declared.

        """
        return tuple(name for name in cls.model_fields if name != "qpu")

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Build the metrics from a JSON object holding both the QPU and its metrics.

        Args:
            payload: A JSON object of ``"qpu"`` and ``"metrics"``, the former the QPU the values were
                taken from, the latter mapping each metric name to its values, keyed by component.

        Returns:
            The metrics object holding those values, every locus of the QPU present and the ones
            no value was given for left unmeasured.

        Raises:
            TypeError: The JSON does not hold an object.
            ValueError: The JSON object does not hold exactly ``"qpu"`` and ``"metrics"``.
            ValidationError: A value cannot be converted to its metric's type.
            ValidationError: A key names components its metric does not index.
            ValidationError: One of the metric names is not a metric of this model.

        """
        parsed = json.loads(payload)
        if not isinstance(parsed, dict):
            raise TypeError(f"{cls.__name__} expects a JSON object, got {parsed!r}.")
        if set(parsed) != {"qpu", "metrics"}:
            raise ValueError(f"{cls.__name__} reads a JSON object of 'qpu' and 'metrics', got {sorted(parsed)}.")

        return cls.model_validate({"qpu": parsed["qpu"], **parsed["metrics"]})

    @staticmethod
    def _keys(layout_qpu: QPU) -> tuple[list[Component], list[tuple[Component, Component]]]:
        """Every component of a QPU, and the pair of components joined by every coupler."""
        qubits: list[Component] = sorted(layout_qpu.components, key=lambda component: component.physical_index)
        pairs: list[tuple[Component, Component]] = [coupler.components for coupler in layout_qpu.couplers]

        return qubits, pairs

    @property
    def measured(self) -> dict[str, Mapping[QPUMappingKey, Any]]:
        """The metrics a source filled, each holding only the loci that were measured."""
        return {
            metric: measured
            for metric, mapping in self
            if (measured := {key: value for key, value in mapping.root.items() if value is not None})
        }
