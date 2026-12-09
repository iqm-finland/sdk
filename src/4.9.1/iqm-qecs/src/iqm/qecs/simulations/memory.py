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

"""Logical memory simulation of stabilizer code."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
import warnings

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
import sinter
import xarray as xr

from exa.common.data import Sweep
from iqm.qecs.compiler.passes.stim_passes import transpile_stim_to_iqm
from iqm.qecs.core import StabilizerCode
from iqm.qecs.decoders import Decoder, DecoderType, resolve_decoder
from iqm.qecs.error_model import NoiseModel
from iqm.qecs.experiments.analysis_helpers.fitting import point_logical_memory_estimate
from iqm.qecs.experiments.experiment_helpers.circuits import build_memory_circuit
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.simulations.base import Simulation
from iqm.qecs.simulations.constants import (
    DEFAULT_ERROR_RATES,
    NOISE_MODEL,
    NOISE_MODEL_CONFLICTS,
    PHYSICAL_ERROR,
)


class MemorySimulationOptions(BaseModel):
    """Options for memory simulation.

    Validated on construction and on every sweep point, so each option keeps its declared type.
    Construction is keyword-only, and an unknown option name is rejected rather than ignored.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    cycle_count: int = Field(default=10, description="Number of QEC cycles to execute")
    """Number of QEC cycles to execute."""

    initial_state: str = Field(default="0", description="Initial state of the memory experiment")
    """Initial state of the memory experiment.

    Codes encoding several logical qubits take a product state with one entry per logical
    qubit, e.g. ``"00"``. The default init primitives need every logical qubit in the same state.
    """

    physical_error_rate: float = Field(default=1e-3, description="Error rate of the uniform noise model")
    """Error rate of the uniform noise model built when :attr:`noise_model` is ``None``."""

    decoder: str | Decoder | DecoderType = Field(
        default="pymatching", description="Decoder used to calculate the logical error rate"
    )
    """Decoder type to calculate the logical error rate."""

    noise_model: NoiseModel | None = Field(default=None, description="Noise model applied to the circuit")
    """Noise model to use. If ``None``, a uniform model at :attr:`physical_error_rate` is built."""

    layout: CircuitLayout | None = Field(default=None, description="Layout of the circuit on the components")
    """Layout mapping each stim qubit index to the physical component running it.

    Pass a :class:`~iqm.qecs.qpu.circuit_layout.CircuitLayout`; a plain list of component indices is
    rejected. If ``None``, the identity layout over the circuit's qubits is used.
    """


@dataclass
class MemorySimulationData:
    """Formatted results of a memory simulation."""

    sweeps: dict[str, np.ndarray]
    """Maps each swept parameter name to its sorted unique values (the reconstructed sweep axes)."""

    logical_error_probability: xr.DataArray
    """Logical error probability (``errors / shots``), with one named axis per swept parameter."""

    shots: xr.DataArray
    """Number of shots, with one named axis per swept parameter."""

    errors: xr.DataArray
    """Number of observed logical errors, with one named axis per swept parameter."""

    run_stats: list[sinter.TaskStats]
    """The raw sinter stats this data was built from."""

    distance: xr.DataArray
    """Distance of the code behind each point, on the same axes as the rates."""

    cycle_count: xr.DataArray
    """Number of QEC cycles behind each point, on the same axes as the rates."""

    def select(self, axis: str, value: Any) -> MemorySimulationData:
        """One slice of a multi-axis sweep, as data swept over the remaining axes alone.

        A run collected over several axes at once is still one result per axis combination, and a
        consumer that fits along a single axis needs its own slice rather than the whole block. This
        is what lets one ``sinter.collect`` serve several fits, instead of one collection each.

        The sinter stats travel with the slice, filtered to the tasks that produced it, so the
        slice can be plotted and summarized on its own.

        Args:
            axis: Name of the swept axis to fix, as it appears in :attr:`sweeps`.
            value: The value of that axis to keep. Models are identified by their label, which is
                what the tasks carry in their metadata.

        Returns:
            Data over the remaining axes, with *axis* dropped from every array and from
            :attr:`sweeps`.

        Raises:
            KeyError: If *axis* is not one of the swept axes.

        """
        if axis not in self.sweeps:
            raise KeyError(f"{axis!r} is not a swept axis; this data is swept over {sorted(self.sweeps)}.")

        def slice_of(array: xr.DataArray) -> xr.DataArray:
            # drop=True removes the now-scalar coordinate, so the result carries only the axes left.
            return array.sel({axis: value}, drop=True)

        return MemorySimulationData(
            sweeps={name: values for name, values in self.sweeps.items() if name != axis},
            logical_error_probability=slice_of(self.logical_error_probability),
            shots=slice_of(self.shots),
            errors=slice_of(self.errors),
            run_stats=[stat for stat in self.run_stats if stat.json_metadata.get(axis) == value],
            distance=slice_of(self.distance),
            cycle_count=slice_of(self.cycle_count),
        )

    @staticmethod
    def _per_cycle_rate(logical_error_probability: float, stderr: float, cycle_count: float) -> float:
        """Per-cycle logical error rate of a single point, through the shared closed form.

        Wraps :func:`~iqm.qecs.experiments.analysis_helpers.fitting.point_logical_memory_estimate`,
        which takes the one-point arrays this builds and returns a rate, its standard error, and an
        offset. Only the rate is kept here; :meth:`_per_cycle_sigma` keeps the standard error.
        """
        rate, _, _ = point_logical_memory_estimate(
            np.array([logical_error_probability]), np.array([stderr]), np.array([cycle_count])
        )
        return rate

    @staticmethod
    def _per_cycle_sigma(logical_error_probability: float, stderr: float, cycle_count: float) -> float:
        """Standard error of the per-cycle rate of a single point, through the same closed form."""
        _, sigma, _ = point_logical_memory_estimate(
            np.array([logical_error_probability]), np.array([stderr]), np.array([cycle_count])
        )
        return sigma

    @property
    def logical_error_probability_sigma(self) -> xr.DataArray:
        """Standard error of :attr:`logical_error_probability`."""
        probability = self.logical_error_probability
        # Taken as a power rather than through np.sqrt, which is typed as returning a bare ndarray.
        sigma = (probability * (1 - probability) / self.shots.where(self.shots > 0)) ** 0.5
        return sigma.rename("logical_error_probability_sigma")

    @property
    def logical_error_rate(self) -> xr.DataArray:
        """Logical error rate per QEC cycle, rather than per shot like :attr:`logical_error_probability`.

        ``0.5 * (1 - (1 - 2 * p_shot) ** (1 / t))`` for ``t`` :attr:`cycle_count`, taken per point
        by :func:`~iqm.qecs.experiments.analysis_helpers.fitting.point_logical_memory_estimate`. A
        point whose logical fidelity ``1 - 2 * p_shot`` is not positive has no such rate, and comes
        out ``nan``.
        """
        per_cycle = xr.apply_ufunc(
            self._per_cycle_rate,
            self.logical_error_probability,
            xr.zeros_like(self.logical_error_probability),
            self.cycle_count,
            vectorize=True,
            output_dtypes=[float],
        )
        return per_cycle.rename("logical_error_rate")

    @property
    def logical_error_rate_sigma(self) -> xr.DataArray:
        r"""Standard error of :attr:`logical_error_rate`.

        Found by propagating :attr:`logical_error_probability_sigma` through the per-cycle formula
        using its derivative, rather than assuming the rate and the probability share the same
        relative uncertainty. That shortcut would be wrong here: the per-cycle rate is a nonlinear
        function of the per-shot probability, so assuming equal relative errors can overstate the
        rate's uncertainty.

        A point whose rate is ``nan`` has a ``nan`` sigma too, so it is automatically excluded from
        any fit weighted by this.
        """
        per_cycle = xr.apply_ufunc(
            self._per_cycle_sigma,
            self.logical_error_probability,
            self.logical_error_probability_sigma,
            self.cycle_count,
            vectorize=True,
            output_dtypes=[float],
        )
        return per_cycle.rename("logical_error_rate_sigma")

    @property
    def normalized_logical_error_rate(self) -> xr.DataArray:
        """:attr:`logical_error_rate` normalized by code distance, ``p ** (2 / (distance + 1))``.

        Taken per point, so a code sweep normalizes each distance by its own exponent.
        """
        exponent = 2 / (self.distance + 1)
        return (self.logical_error_rate**exponent).rename("normalized_logical_error_rate")

    def plot(self, *, title: str = "Logical error probability") -> Figure:
        """Plot the logical error probability with ``sinter.plot_error_rate``.

        Uses the swept parameter names (the ordered :attr:`sweeps` keys) to build the x-axis and curve
        grouping from each task's ``json_metadata``.

        Args:
            title: Title of the figure.

        Returns:
            The figure.

        Raises:
            ValueError: If there is no sweep parameter to plot against.

        """
        param_names = list(self.sweeps)
        if not param_names:
            raise ValueError("No sweep parameter available to plot.")
        x_parameter = param_names[0]
        group_parameter = param_names[1] if len(param_names) > 1 else None

        fig, ax = plt.subplots()
        plot_kwargs: dict[str, Any] = {}
        if group_parameter is not None:
            plot_kwargs["group_func"] = lambda stat: f"{group_parameter} = {stat.json_metadata[group_parameter]}"
        sinter.plot_error_rate(
            ax=ax,
            stats=self.run_stats,
            x_func=lambda stat: stat.json_metadata[x_parameter],
            **plot_kwargs,
        )

        ax.set_xlabel(x_parameter)
        ax.set_ylabel("Logical error probability")
        ax.set_title(title)
        if group_parameter is not None:
            ax.legend(title=group_parameter)

        x_data = [stat.json_metadata[x_parameter] for stat in self.run_stats]
        y_data = [stat.errors / stat.shots if stat.shots else np.nan for stat in self.run_stats]
        if self._needs_log_scale(x_data):
            ax.set_xscale("log")
        y_data_for_scale = [v for v in y_data if v != 0]
        if self._needs_log_scale(y_data_for_scale):
            ax.set_yscale("log")

        ax.grid(True, which="both", linestyle=":", linewidth=0.5)
        plt.close(fig)
        return fig

    @staticmethod
    def _needs_log_scale(values: list[Any], min_decades: float = 1.0) -> bool:
        """Decide whether an axis should use a log scale.

        Returns ``True`` only when the (finite, strictly positive) values span at least ``min_decades``
        orders of magnitude. Log scale requires positive data, so any non-positive value disables it.
        """
        if any(not isinstance(value, (int, float)) for value in values):
            return False
        finite = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
        if finite.size < 2 or np.any(finite < 0):
            return False
        return bool(np.log10(finite.max() / finite.min()) >= min_decades)


@dataclass
class MemorySimulation(Simulation):
    """Sinter sweep for logical-memory threshold simulations."""

    options: MemorySimulationOptions = field(default_factory=MemorySimulationOptions)
    """Simulation options, defaulting to every :class:`MemorySimulationOptions` default."""

    def resolve_layout(self, num_qubits: int) -> CircuitLayout:
        """Return the layout a run will use: the configured one, or the identity over *num_qubits*.

        Public because a caller that builds its own noise models needs the same layout the run will
        use, and recomputing it elsewhere would let the two disagree.

        Args:
            num_qubits: Number of qubits the circuit uses.

        Returns:
            The configured layout, or the identity layout over *num_qubits*.

        Raises:
            ValueError: If the configured layout is smaller than the circuit.

        """
        layout = self.options.layout
        if layout is None:
            return CircuitLayout.from_qubit_count(num_qubits)
        if len(layout.qubit_map) < num_qubits:
            raise ValueError(f"layout has {len(layout.qubit_map)} entries but the circuit uses {num_qubits} qubits.")
        return layout

    def _resolve_noise_model(self, layout: CircuitLayout) -> NoiseModel:
        """Return the configured noise model, or a uniform one at the configured error rate.

        A configured model is returned as it is, with a warning if it does not cover every qubit
        of the circuit.
        """
        if self.options.noise_model is not None:
            self._warn_if_qubits_uncovered(noise_model=self.options.noise_model, layout=layout)
            return self.options.noise_model
        return NoiseModel.uniform(p=float(self.options.physical_error_rate), layout=layout)

    @staticmethod
    def _warn_if_qubits_uncovered(noise_model: NoiseModel, layout: CircuitLayout) -> None:
        """Warn about circuit qubits the model has no rates for, which ``add_noise`` would skip silently."""
        covered = {
            qubit
            for channel in noise_model.channels
            for component in channel.rate_table.components()
            for qubit in component
        }
        uncovered = sorted(set(layout.qubit_map) - covered)
        if uncovered:
            warnings.warn(
                f"Noise model {noise_model.label!r} has no rates for qubits {uncovered}, which stay "
                f"noiseless because ``add_noise`` skips the components a model does not cover. A swept "
                f"model covers one fixed set of qubits, so watch for this when pairing it with a code "
                f"sweep that changes the qubit count.",
                stacklevel=2,
            )

    def resolve_sweeps(
        self,
        default_sweep: Sweep | None = None,
        additional_sweep: Sweep | None = None,
    ) -> list[Sweep]:
        """Resolve the sweeps, letting a :attr:`noise_model` sweep override the rate sweep.

        The default sweep is over :attr:`physical_error_rate`, and each point builds a uniform model
        for the code it is simulating. A :attr:`noise_model` sweep supersedes it rather than pairing
        with it, leaving a single axis; a rate sweep the caller passed explicitly is dropped too, with
        a warning, since swept models ignore it. Otherwise a model sweep combines freely, a code sweep
        included. Only :data:`NOISE_MODEL_CONFLICTS` is rejected.

        Args:
            default_sweep: Primary sweep. If ``None``, falls back to :meth:`get_default_sweep`.
            additional_sweep: Secondary sweep for 2-D parameter scans.

        Returns:
            The sweeps to apply, in axis order.

        Raises:
            ValueError: If a :attr:`noise_model` sweep is paired with a sweep over one of
                :data:`NOISE_MODEL_CONFLICTS`.

        """
        sweeps = super().resolve_sweeps(default_sweep, additional_sweep)
        if not any(sweep.parameter.name == NOISE_MODEL.name for sweep in sweeps):
            return sweeps
        rate_sweeps = [sweep for sweep in sweeps if sweep.parameter.name == PHYSICAL_ERROR.name]
        # Silently when the rate sweep is just the default one, which is exactly what a model sweep is
        # meant to replace; audibly when the caller asked for it and would otherwise see it vanish.
        if rate_sweeps and default_sweep is not None:
            warnings.warn(
                f"Dropping the {PHYSICAL_ERROR.name!r} sweep: swept noise models carry their own "
                f"rates, so it would only repeat each curve.",
                stacklevel=2,
            )
        sweeps = [sweep for sweep in sweeps if sweep.parameter.name != PHYSICAL_ERROR.name]
        conflicts = sorted({sweep.parameter.name for sweep in sweeps} & NOISE_MODEL_CONFLICTS)
        if conflicts:
            raise ValueError(f"{NOISE_MODEL.name!r} cannot be swept together with {conflicts}.")
        return sweeps

    def generate_task(
        self,
        *,
        code: StabilizerCode,
        metadata: dict[str, Any] | None = None,
    ) -> sinter.Task:
        """Generate one memory-experiment sinter task.

        Args:
            code: Stabilizer code.
            metadata: Additional key-value pairs to include in the
                task's ``json_metadata`` for plotting and analysis.

        Returns:
            A sinter task for the memory experiment.

        """
        pre_compiled_circuit = build_memory_circuit(code, self.options.initial_state, self.options.cycle_count)
        circuit = transpile_stim_to_iqm(pre_compiled_circuit, context={}, remove_reset=True, keep_czswap=False)
        layout = self.resolve_layout(circuit.num_qubits)
        noise_model = self._resolve_noise_model(layout)
        noisy_circuit = noise_model.add_noise(circuit, layout)

        # Recorded per task, since a code sweep builds a different code for each point and
        # ``analyze`` only ever sees the base one. Every shipped code exposes the distance; one that
        # does not simply leaves the key out, and the normalization falls back to the identity.
        json_metadata: dict[str, Any] = {"cycle_count": int(self.options.cycle_count)}
        distance = getattr(code, "distance", None)
        if distance is not None:
            json_metadata["distance"] = int(distance)
        if metadata:
            json_metadata.update(metadata)
        json_metadata[NOISE_MODEL.name] = noise_model.label

        return sinter.Task(
            circuit=noisy_circuit,
            json_metadata=json_metadata,
            decoder=resolve_decoder(self.options.decoder).name,
        )

    @staticmethod
    def get_default_sweep() -> Sweep:
        """Return a sweep over the physical error rate.

        Each point builds a uniform model at that rate, so the sweep stays valid beside a
        code-targeting sweep. See :meth:`resolve_sweeps` for how a :attr:`noise_model` sweep
        overrides it.

        Returns:
            A sweep over :data:`DEFAULT_ERROR_RATES`.

        """
        return Sweep(parameter=PHYSICAL_ERROR, data=DEFAULT_ERROR_RATES)

    def analyze(self, stats: list[sinter.TaskStats], sweep_params: list[str]) -> MemorySimulationData:
        """Build a :class:`MemorySimulationData` from raw sinter statistics.

        Args:
            stats: Raw sinter task statistics from the collection run.
            sweep_params: Ordered swept parameter names (primary axis first, grouping second).

        Returns:
            Formatted memory simulation data with labeled xarray axes.

        """
        sweeps = {param: np.array(sorted({stat.json_metadata[param] for stat in stats})) for param in sweep_params}
        index_lookup = {param: {v: i for i, v in enumerate(values)} for param, values in sweeps.items()}

        shape = tuple(len(sweeps[param]) for param in sweep_params)
        logical_error_probability = np.full(shape, np.nan)
        shots = np.zeros(shape, dtype=int)
        errors = np.zeros(shape, dtype=int)
        # Prefilled with the base values.
        distance = np.full(shape, getattr(self.code, "distance", 1), dtype=int)
        cycle_count = np.full(shape, int(self.options.cycle_count), dtype=int)

        for stat in stats:
            index = tuple(index_lookup[param][stat.json_metadata[param]] for param in sweep_params)
            shots[index] = stat.shots
            errors[index] = stat.errors
            logical_error_probability[index] = stat.errors / stat.shots if stat.shots else np.nan
            distance[index] = stat.json_metadata.get("distance", distance[index])
            cycle_count[index] = stat.json_metadata.get("cycle_count", cycle_count[index])

        coords = {param: sweeps[param] for param in sweep_params}
        return MemorySimulationData(
            sweeps=sweeps,
            logical_error_probability=xr.DataArray(
                logical_error_probability, dims=sweep_params, coords=coords, name="logical_error_probability"
            ),
            shots=xr.DataArray(shots, dims=sweep_params, coords=coords, name="shots"),
            errors=xr.DataArray(errors, dims=sweep_params, coords=coords, name="errors"),
            run_stats=stats,
            distance=xr.DataArray(distance, dims=sweep_params, coords=coords, name="distance"),
            cycle_count=xr.DataArray(cycle_count, dims=sweep_params, coords=coords, name="cycle_count"),
        )
