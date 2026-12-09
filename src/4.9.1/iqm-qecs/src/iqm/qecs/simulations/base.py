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

"""Abstract base class for stabilizer code simulations."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import datetime
import itertools
import json
import logging
from typing import Any

import numpy as np
import sinter

from exa.common.data import Sweep
from iqm.qecs.core import StabilizerCode
from iqm.qecs.decoders import Decoder, DecoderType, resolve_decoder

logger = logging.getLogger(__name__)


def _metadata_value(value: Any) -> Any:
    """Return a JSON-encodable ``json_metadata`` value for one sweep point.

    Sinter serializes ``json_metadata``, and :meth:`Simulation.analyze` sorts the values to
    reconstruct the sweep axes, so both must be plain JSON scalars. Numpy scalars are unwrapped;
    decoders are identified by their name, matching the ``decoder`` field of the task itself;
    values that cannot be encoded at all (a ``NoiseModel``, say) are identified by their ``label``
    attribute when they have one, and otherwise by their ``repr``.
    """
    if isinstance(value, (Decoder, DecoderType)):
        return resolve_decoder(value).name
    if isinstance(value, np.generic):
        value = value.item()
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        label = getattr(value, "label", None)
        return label if isinstance(label, str) else repr(value)
    return value


@dataclass
class Simulation(ABC):
    """Abstract base for sinter-based stabilizer code simulations.

    Subclasses must implement two methods:
    - :meth:`generate_task`: generate a single sinter task for a given code and parameter combination.
    - :meth:`analyze`: Takes run results and applies experiment specific post-processing.
    """

    code: StabilizerCode
    """Stabilizer code instance to simulate."""

    options: Any
    """Simulation configuration options."""

    run_stats: list[sinter.TaskStats] | None = None
    """Statistics of the most recent :meth:`run`, or ``None`` before the first one."""

    def build_code(self, code_kwargs: dict[str, Any]) -> StabilizerCode:
        """Build a new code instance of the same type using the given kwargs.

        Args:
            code_kwargs: Keyword arguments forwarded to the code constructor.

        Returns:
            A stabilizer code object.

        """
        options_type = type(self.code.options)
        return type(self.code)(**options_type(**code_kwargs).model_dump())

    @abstractmethod
    def generate_task(
        self,
        *,
        code: StabilizerCode,
        metadata: dict[str, Any] | None = None,
    ) -> sinter.Task:
        """Generate a single sinter task for the given code and parameters.

        Simulation-specific parameters are read from :attr:`options`.
        :meth:`get_all_sweep_tasks` temporarily overrides option fields
        for each sweep point before calling this method.

        Args:
            code: Stabilizer code instance to use for this task.
            metadata: Key-value pairs merged into the task's ``json_metadata``.

        Returns:
            A configured :class:`sinter.Task`.

        """

    @staticmethod
    def get_default_sweep() -> Sweep | None:
        """Return the default parameter sweep for a simulation.

        Subclasses may override this to provide a sweep used when the caller
        does not pass one to :meth:`get_all_sweep_tasks`.  The default
        implementation returns ``None``.

        Returns:
            A :class:`~exa.common.data.parameter.Sweep`, or ``None``.

        """
        return None

    def resolve_sweeps(
        self,
        default_sweep: Sweep | None = None,
        additional_sweep: Sweep | None = None,
    ) -> list[Sweep]:
        """Return the sweeps that will actually be applied, primary axis first.

        Falls back to :meth:`get_default_sweep` when no primary sweep is given.

        Args:
            default_sweep: Primary sweep. If ``None``, falls back to :meth:`get_default_sweep`.
            additional_sweep: Secondary sweep for 2-D parameter scans.

        Returns:
            The sweeps to apply, in axis order.

        """
        if default_sweep is None:
            default_sweep = self.get_default_sweep()
        return [sweep for sweep in (default_sweep, additional_sweep) if sweep is not None]

    def get_all_sweep_tasks(
        self,
        default_sweep: Sweep | None = None,
        additional_sweep: Sweep | None = None,
    ) -> list[sinter.Task]:
        """Build the full list of sinter tasks for all sweep combinations.

        Sweeps are partitioned into code-targeting (parameters accepted by the code
        constructor) and task-targeting (fields of :attr:`options`).
        Code-targeting sweeps are iterated in the outer loop so each code variant is
        built once. Task-targeting sweeps are iterated in the inner loop, temporarily
        overriding the corresponding :attr:`options` fields for each point.

        Args:
            default_sweep: Primary sweep. If ``None``, falls back to
                :meth:`get_default_sweep`.
            additional_sweep: Secondary sweep for 2-D parameter scans.

        Returns:
            List of sinter tasks covering all parameter combinations.

        Raises:
            ValueError: If a sweep parameter is accepted by neither :attr:`options` nor the code constructor.

        """
        task_params = set(type(self.options).model_fields)
        code_param_names = set(self.code.options.model_dump().keys())
        allowed_sweep_parameters = task_params.union(code_param_names)
        sweeps = self.resolve_sweeps(default_sweep, additional_sweep)
        for sweep in sweeps:
            if sweep.parameter.name not in allowed_sweep_parameters:
                raise ValueError(
                    f"Sweep parameter must be accepted by either the "
                    f"options or the code constructor. Got: {sweep.parameter.name}. "
                    f"Allowed parameters: {allowed_sweep_parameters}"
                )

        code_sweeps = [s for s in sweeps if s.parameter.name in code_param_names]
        task_sweeps = [s for s in sweeps if s.parameter.name in task_params]

        original_options = self.options
        tasks: list[sinter.Task] = []
        for code_values in itertools.product(*(s.data for s in code_sweeps)):
            code_kwargs: dict[str, Any] = self.code.options.model_dump()
            code_kwargs.update({s.parameter.name: v for s, v in zip(code_sweeps, code_values)})
            code = self.build_code(code_kwargs)
            for task_values in itertools.product(*(s.data for s in task_sweeps)):
                task_kwargs = {s.parameter.name: v for s, v in zip(task_sweeps, task_values)}
                metadata = {
                    s.parameter.name: _metadata_value(v)
                    for s, v in zip(code_sweeps + task_sweeps, code_values + task_values)
                }
                self.options = type(original_options).model_validate({**dict(original_options), **task_kwargs})
                tasks.append(self.generate_task(code=code, metadata=metadata))
        self.options = original_options
        return tasks

    @abstractmethod
    def analyze(self, stats: list[sinter.TaskStats], sweep_params: list[str]) -> Any:
        """Format raw sinter stats into simulation-specific results.

        Args:
            stats: Raw sinter task statistics from the collection run.
            sweep_params: Ordered swept parameter names (primary axis first, grouping second).

        Returns:
            Formatted simulation results.

        """

    def run(
        self,
        *,
        default_sweep: Sweep | None = None,
        additional_sweep: Sweep | None = None,
        num_workers: int = 4,
        max_shots: int = 100_000,
        max_errors: int = 1_000,
    ) -> Any:
        """Collect sinter statistics and return formatted results via :meth:`analyze`.

        Args:
            default_sweep: Primary sweep. If ``None``, falls back to
                :meth:`get_default_sweep`.  When that gives ``None`` too,
                ``additional_sweep`` is promoted to the primary sweep.
            additional_sweep: Secondary sweep for 2-D parameter scans.
            num_workers: Worker processes passed to :func:`sinter.collect`.
            max_shots: Maximum shots per task passed to :func:`sinter.collect`.
            max_errors: Maximum errors per task passed to :func:`sinter.collect`.

        Returns:
            Whatever :meth:`analyze` returns.

        """
        sweeps = self.resolve_sweeps(default_sweep, additional_sweep)

        task_list = self.get_all_sweep_tasks(
            default_sweep=default_sweep,
            additional_sweep=additional_sweep,
        )

        # Keyed by name, which is how the tasks refer to their decoder.
        resolved_decoders = [resolve_decoder(self.options.decoder)]
        for sweep in sweeps:
            if "decoder" in sweep.parameter.name:
                resolved_decoders = [resolve_decoder(decoder) for decoder in sweep.data]
        custom_decoders = {decoder.name: decoder for decoder in resolved_decoders}

        begin_timestamp = datetime.datetime.now()
        logger.info("Simulation started at %s", begin_timestamp)
        stats = sinter.collect(
            num_workers=num_workers,
            max_shots=max_shots,
            max_errors=max_errors,
            tasks=task_list,
            custom_decoders=custom_decoders,
        )
        end_timestamp = datetime.datetime.now()
        logger.info(
            "Simulation finished at %s, runtime: %ss", end_timestamp, (end_timestamp - begin_timestamp).total_seconds()
        )
        self.run_stats = stats

        return self.analyze(stats, [sweep.parameter.name for sweep in sweeps])
