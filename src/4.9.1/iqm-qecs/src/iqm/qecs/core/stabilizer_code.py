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

"""Base class for stabilizer codes."""

from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel
import stimflow
from stimflow import Patch, PauliMap, Tile


class StabilizerCode(stimflow.StabilizerCode):
    """A stabilizer code with an additional ``name`` attribute.

    Extends :class:`stimflow.StabilizerCode` by storing a human-readable name
    that identifies the code (e.g. ``"repetition_code"``, ``"surface_code"``).

    Subclasses may set ``flow_metadata_func`` to a callable that maps a flow to
    :class:`~iqm.qecs.core.FlowMetadata` which influences how detector
    coordinates are generated.

    Subclasses must assign ``self.options`` (a :class:`pydantic.BaseModel` instance)
    before calling ``super().__init__()``.
    """

    flow_metadata_func: Callable | None = None
    """Maps a flow to :class:`~iqm.qecs.core.FlowMetadata`, which influences how detector coordinates are
    generated. ``None`` falls back to the default coordinate generation."""

    options: BaseModel
    """The validated configuration this code instance was built from."""

    def __init__(
        self,
        stabilizers: Iterable[Tile | PauliMap] | Patch | None = None,
        *,
        logicals: Iterable[PauliMap | tuple[PauliMap, PauliMap]] = (),
        scattered_logicals: Iterable[PauliMap] = (),
        name: str = "",
    ):
        """Initializes a StabilizerCode with an optional name.

        Args:
            stabilizers: The stabilizers of the code, specified as a Patch.
            logicals: The logical qubits and/or observables of the code. Each entry should be
                either a pair of anti-commuting PauliMap (e.g. the X and Z observables of the
                logical qubit) or a single PauliMap (e.g. just the X observable).
            scattered_logicals: Logical operators with arbitrary commutation relationships to each
                other. Still expected to commute with the stabilizers.
            name: A human-readable name identifying the code.

        Returns: None.

        """
        if not isinstance(getattr(self, "options", None), BaseModel):
            raise TypeError(
                f"{type(self).__name__} must assign self.options (a pydantic BaseModel) "
                "before calling super().__init__()"
            )
        super().__init__(stabilizers=stabilizers, logicals=logicals, scattered_logicals=scattered_logicals)
        self.name = name

    @property
    def config(self) -> dict[str, Any]:
        """Return a serializable description of this code instance.

        Returns:
            Dictionary with ``"name"`` (the class name) and ``"args"``
            (the options as a plain dict), suitable for storage under
            :data:`~iqm.qecs.experiments.memory.memory_analyze.CODE_CONFIG_KEY`, read back by
            :func:`~iqm.qecs.experiments.memory.memory_analyze.get_code_instance_from_run_result`.

        """
        return {"name": type(self).__name__, "args": self.options.model_dump()}
