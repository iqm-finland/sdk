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

"""Memory and stability experiment definitions for various QEC codes."""

from collections.abc import Callable, Sequence
import functools
import inspect
from typing import Any, ClassVar, Literal, TypeVar, cast

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field
import stim

from exa.common.data import Setting, SettingNode, Sweep
from exa.common.sweep import Sweeps
from exa.core.experiment_definitions import QPUType
from iqm.cpc.core.config import ComponentGrouping
from iqm.qecs.codes import (
    RepetitionCode,
    RepetitionCodeOptions,
    SurfaceCode,
    SurfaceCodeOptions,
)
from iqm.qecs.core import StabilizerCode
from iqm.qecs.experiments.analysis_helpers.exa_plots import _get_code_label, plot_code_on_qpu
from iqm.qecs.experiments.experiment import (
    StimQECExperiment,
    StimQECExperimentOptions,
)
from iqm.qecs.experiments.experiment_helpers.circuits import build_memory_circuit
from iqm.qecs.experiments.memory.memory_analyze import (
    CODE_CONFIG_KEY,
    analyze_memory_experiment,
    get_code_on_qpu_kwargs,
    get_cycle_graph,
)
from iqm.qecs.parameters import CYCLE_COUNT, INITIAL_STATE, CycleSweepOptions
from iqm.qecs.utils.layout import map_circuit_graph_to_chip_topology
from iqm.qecs.utils.visualize import plot_codes

_R = TypeVar("_R")


def _with_components(fn: Callable[..., _R]) -> Callable[..., _R]:
    """Wrap a circuit function to satisfy the EXA circuit-generation interface.

    The EXA framework requires circuit-generation functions to accept ``components``
    as their first argument. This wrapper prepends that parameter to *fn*'s
    signature (so framework introspection works correctly) while keeping the
    underlying function free of the EXA dependency.

    Args:
        fn: A circuit-generation function whose first parameter is NOT ``components``.

    Returns:
        A new callable with ``components`` prepended as the first parameter.

    """

    @functools.wraps(fn)
    def wrapper(components: Any, *args: Any, **kwargs: Any) -> _R:
        return fn(*args, **kwargs)

    orig_sig = inspect.signature(fn)
    components_param = inspect.Parameter("components", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    cast(Any, wrapper).__signature__ = orig_sig.replace(parameters=[components_param, *orig_sig.parameters.values()])
    return wrapper


class MemoryPointExperimentOptions(StimQECExperimentOptions):
    """Experiment options for memory point experiments."""

    cycle_count: int = 14
    """Number of QEC cycles to execute."""

    initial_state: Literal["0", "1", "+", "-", "+i", "-i"] = "0"
    """Initial state of the memory experiment."""

    code: BaseModel | None = None
    """Code options. Subclasses narrow this to the specific code options type."""


class MemoryPointExperiment(StimQECExperiment):
    """Base experiment for running a memory experiment at a single QEC cycle count.

    A single cycle count gives no exponential decay to fit, so the analysis derives the logical
    error rate per cycle from the closed-form single-point estimate instead
    (:func:`~iqm.qecs.experiments.analysis_helpers.fitting.point_logical_memory_estimate`). Any SPAM error is
    absorbed into that rate.

    Subclasses should set ``code_class`` and provide a custom ``Options`` class with a ``code`` field holding the
    code options; the circuit generation function is built from them.
    """

    name = "memory_point_experiment"
    code_class: ClassVar[type[StabilizerCode]] = StabilizerCode
    options: MemoryPointExperimentOptions
    default_options = MemoryPointExperimentOptions()
    default_analyze_function = staticmethod(analyze_memory_experiment)
    allowed_qpu_types = [QPUType.CRYSTAL]

    def get_code_config(self) -> dict[str, Any] | None:
        """Return a serializable description of the stabilizer code used by this experiment.

        Constructs the code from ``self.options.code`` and calls
        :attr:`~iqm.qecs.core.StabilizerCode.config`.

        Returns:
            Code configuration dictionary, or ``None`` if no ``code_class`` or ``options.code`` is set.

        """
        if self.code_class is None or self.options.code is None:
            return None
        return self.code_class(**self.options.code.model_dump()).config

    def get_default_circuit_generation_function(self) -> Callable[[Any], stim.Circuit]:  # type: ignore[override]
        """Return a circuit generation function closed over this experiment's code options.

        Returns:
            Circuit generation method which returns a stim.Circuit and accepts 'components' as additional parameter.

        """
        code_class = self.code_class
        code_options = self.options.code
        assert code_class is not None, f"{type(self).__name__} must set code_class"
        assert code_options is not None, f"{type(self).__name__} must set options.code"

        _code_class = code_class
        _code_options = code_options

        def _circuit(cycle_count: int, initial_state: str, **_: object) -> stim.Circuit:
            code = _code_class(**_code_options.model_dump())
            return build_memory_circuit(code, initial_state, cycle_count)

        return _with_components(_circuit)

    def get_default_circuit_settings(self) -> list[Setting]:
        """Return the default circuit settings common to all memory experiments.

        Returns:
            List of settings for circuit generation.

        """
        return [
            Setting(CYCLE_COUNT, self.options.cycle_count),
            Setting(INITIAL_STATE, self.options.initial_state),
        ]

    def plot_code(self) -> Figure:
        """Plot the code of this experiment in an abstract 2D coordinate system.

        Returns:
            Matplotlib figure.

        """
        code = self.code_class(**self.options.code.model_dump())  # type: ignore[union-attr]
        fig, _ = plot_codes([code], title=_get_code_label(code, self.options.initial_state))
        # Note: Call close to avoid rendering the figure twice.
        plt.close(fig)
        return fig

    def plot_code_on_qpu(self, group: Sequence[str] | None = None) -> Figure:
        """Plot the code on the connected station's QPU.

        Args:
            group: Physical qubits of one run group, ``group[i]`` taking stim qubit ``i``. If ``None``, the code is
                placed on the chip like a run without components places it by solving the subgraph isomorphism problem.

        Returns:
            Matplotlib figure.

        """
        code = self.code_class(**self.options.code.model_dump())  # type: ignore[union-attr]
        if group is None:
            group = map_circuit_graph_to_chip_topology(get_cycle_graph(code), self.chip_topology).component_names
        return plot_code_on_qpu(
            self.configuration.dut_label,
            **get_code_on_qpu_kwargs(code, group),
            label=_get_code_label(code, self.options.initial_state),
        )

    def make_final_mutations(self, run: Any) -> None:
        """Store the code configuration in the run definition.

        Saves the ``code_config`` dictionary into ``additional_run_properties``
        so that the analysis can reconstruct the stabilizer code.

        Args:
            run: The ``RunDefinition`` instance to mutate.

        """
        code_config = self.get_code_config()
        if code_config is not None:
            run.additional_run_properties[CODE_CONFIG_KEY] = code_config


class MemoryExperimentOptions(MemoryPointExperimentOptions, CycleSweepOptions):
    """Experiment options for memory experiments that sweep over cycle counts."""


class MemoryExperiment(MemoryPointExperiment):
    """Memory experiment that sweeps over cycle counts.

    The sweep goes from ``cycle_start`` to ``cycle_count`` inclusive with ``cycle_step`` increments.
    """

    name = "memory_experiment"
    options: MemoryExperimentOptions
    default_options = MemoryExperimentOptions()

    def get_default_sweeps(self, components: ComponentGrouping, settings: SettingNode) -> Sweeps:
        """Return a sweep over QEC cycle counts.

        Args:
            components: Component grouping of the experiment, unused.
            settings: Settings tree holding the ``cycle_count`` circuit-generation parameter.

        Returns:
            List containing a single sweep over cycle counts.

        """
        code_cycle_sweep = Sweep(
            parameter=settings.stages.circuit_generation.circuit.cycle_count.parameter,
            data=np.arange(self.options.cycle_start, self.options.cycle_count + 1, self.options.cycle_step),
        )

        return [code_cycle_sweep]


class RepetitionCodeMemoryPointExperimentOptions(MemoryPointExperimentOptions):
    """Experiment options for repetition code memory point experiments."""

    code: RepetitionCodeOptions = Field(default_factory=lambda: RepetitionCodeOptions())
    """Repetition code configuration."""


class RepetitionCodeMemoryPointExperiment(MemoryPointExperiment):
    """Experiment for repetition code memory experiment at a single cycle count."""

    name = "repetition_code_memory_point_experiment"
    code_class = RepetitionCode
    options: RepetitionCodeMemoryPointExperimentOptions
    default_options = RepetitionCodeMemoryPointExperimentOptions()


class RepetitionCodeMemoryExperimentOptions(RepetitionCodeMemoryPointExperimentOptions, MemoryExperimentOptions):
    """Experiment options for repetition code memory experiments with cycle sweep."""


class RepetitionCodeMemoryExperiment(MemoryExperiment, RepetitionCodeMemoryPointExperiment):
    """Experiment for repetition code memory experiment with sweep over cycle counts."""

    name = "repetition_code_memory_experiment"
    options: RepetitionCodeMemoryExperimentOptions
    default_options = RepetitionCodeMemoryExperimentOptions()


class SurfaceCodeMemoryPointExperimentOptions(MemoryPointExperimentOptions):
    """Experiment options for surface code memory point experiments."""

    code: SurfaceCodeOptions = Field(default_factory=lambda: SurfaceCodeOptions())
    """Surface code configuration."""


class SurfaceCodeMemoryPointExperiment(MemoryPointExperiment):
    """Experiment for surface code memory experiment at a single cycle count."""

    name = "surface_code_memory_point_experiment"
    code_class = SurfaceCode
    options: SurfaceCodeMemoryPointExperimentOptions
    default_options = SurfaceCodeMemoryPointExperimentOptions()


class SurfaceCodeMemoryExperimentOptions(SurfaceCodeMemoryPointExperimentOptions, MemoryExperimentOptions):
    """Experiment options for surface code memory experiments with cycle sweep."""


class SurfaceCodeMemoryExperiment(MemoryExperiment, SurfaceCodeMemoryPointExperiment):
    """Experiment for surface code memory experiment with sweep over cycle counts."""

    name = "surface_code_memory_experiment"
    options: SurfaceCodeMemoryExperimentOptions
    default_options = SurfaceCodeMemoryExperimentOptions()
