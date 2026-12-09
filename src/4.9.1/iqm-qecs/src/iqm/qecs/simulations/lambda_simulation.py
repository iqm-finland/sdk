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

"""Error suppression factor built from one memory simulation per code distance."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import sinter

from iqm.qecs.core import StabilizerCode
from iqm.qecs.decoders import resolve_decoder
from iqm.qecs.error_model import NoiseModel
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.simulations.constants import DISTANCE
from iqm.qecs.simulations.memory import MemorySimulation, MemorySimulationData, MemorySimulationOptions


@dataclass
class LambdaSimulationData:
    r"""Result of a :class:`LambdaSimulation` run: the memory data, and the factor fitted to it.

    :math:`\log \varepsilon_d` is fitted against :math:`d` by a weighted straight line of slope
    :math:`m`, and :math:`\Lambda = e^{-2m}` because :math:`\Lambda` compares distances two apart.
    With exactly two distances two apart this is the ratio of their rates.
    """

    memory: MemorySimulationData
    """The underlying memory simulation, swept over ``distance`` alone."""

    def __post_init__(self) -> None:
        """Reject data swept over anything but distance, for which the factor is undefined.

        Raises:
            ValueError: If the data is not swept over distance alone.

        """
        if list(self.memory.sweeps) != [DISTANCE.name]:
            raise ValueError(
                f"A suppression factor is fitted against distance alone, but this data is swept "
                f"over {sorted(self.memory.sweeps) or 'nothing'}."
            )

    @property
    def distances(self) -> np.ndarray:
        """The distances swept, in increasing order."""
        return self.memory.sweeps[DISTANCE.name].astype(int)

    @property
    def epsilons(self) -> np.ndarray:
        """Per-cycle logical error rate at each distance."""
        return self.memory.logical_error_rate.values

    @property
    def epsilon_sigmas(self) -> np.ndarray:
        """Standard error of each rate."""
        return self.memory.logical_error_rate_sigma.values

    @property
    def used_distances(self) -> list[int]:
        """The distances the fit uses, which may be fewer than those swept.

        A distance that counted no errors, has no positive fidelity, or took no shots has no finite
        log rate and is left out.
        """
        return self.distances[self._usable].tolist()

    @property
    def suppression_factor(self) -> float:
        r""":math:`\Lambda = e^{-2m}` for the fitted slope, ``nan`` with fewer than two usable distances.

        Above 1, growing the code helps. Judge the margin against :attr:`suppression_factor_sigma`.
        """
        return float(np.exp(-2 * self._fit()[0]))

    @property
    def suppression_factor_sigma(self) -> float:
        r"""Standard error of :attr:`suppression_factor`, :math:`\sigma(\Lambda) = 2 \Lambda \, \sigma(m)`."""
        return 2 * self.suppression_factor * self._fit()[1]

    @property
    def below_threshold(self) -> bool:
        """Whether the whole one-sigma interval of :attr:`suppression_factor` lies above 1.

        An undefined factor compares false, so it is never reported as below threshold.
        """
        return self.suppression_factor - self.suppression_factor_sigma > 1.0

    def summary(self) -> str:
        """Render the result as text: one line per distance, then the factor and the verdict.

        Returns:
            The lines, newline separated, without a trailing newline.

        """
        lines = [
            f"d={distance}   eps = {epsilon:.3e} +/- {sigma:.1e}   ({errors:.0f} errors / {shots:.0f} shots)"
            for distance, epsilon, sigma, errors, shots in zip(
                self.distances,
                self.epsilons,
                self.epsilon_sigmas,
                self.memory.errors.values,
                self.memory.shots.values,
            )
        ]
        used = ", ".join(map(str, self.used_distances)) or "nothing"
        lines.append(
            f"Lambda = {self.suppression_factor:.4f} +/- {self.suppression_factor_sigma:.4f}   (fitted on d = {used})"
        )
        lines.append(f"below threshold: {'yes' if self.below_threshold else 'no'}")
        return "\n".join(lines)

    def plot(self, *, title: str = "Space error suppression factor") -> Figure:
        r"""Plot :math:`\log \varepsilon_d` against :math:`d`, with the weighted fit and break-even.

        Break-even (:math:`\Lambda = 1`) is the dashed horizontal line through the fit at the
        smallest used distance. Distances left out of the fit are named in the legend.

        Args:
            title: First title line. The fitted factor is appended below it.

        Returns:
            The figure, already closed so a notebook does not draw it twice.

        """
        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        x, y, sigma = self._fit_arrays()
        ax.errorbar(x, y, yerr=sigma, fmt="o", color="tab:blue", capsize=3, label="simulated")

        dropped = self.distances[~self._usable]
        if dropped.size:
            ax.plot([], [], " ", label=f"no usable rate at $d = {', '.join(map(str, dropped))}$")

        slope, _, intercept = self._fit()
        if not math.isnan(slope):
            ax.plot(x, slope * x + intercept, "-", color="tab:blue", label="weighted fit")
            ax.axhline(slope * x[0] + intercept, linestyle="--", color="0.5", label=r"break-even, $\Lambda = 1$")
            title += f"\n$\\Lambda = {self.suppression_factor:.3f} \\pm {self.suppression_factor_sigma:.3f}$"

        ax.set_xlabel("Code distance $d$")
        ax.set_ylabel(r"$\log \varepsilon_d$ per cycle")
        ax.set_title(title)
        ax.set_xticks(self.distances, [str(distance) for distance in self.distances])
        ax.legend(frameon=False)
        fig.tight_layout()
        plt.close(fig)
        return fig

    @property
    def _usable(self) -> np.ndarray:
        """Mask of the distances with a positive, finite rate and a finite uncertainty on it."""
        return (self.epsilons > 0) & np.isfinite(self.epsilons) & np.isfinite(self.epsilon_sigmas)

    def _fit_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Distance, log rate, and the log rate's standard deviation, at the usable distances."""
        usable = self._usable
        epsilons = self.epsilons[usable]
        return self.distances[usable].astype(float), np.log(epsilons), self.epsilon_sigmas[usable] / epsilons

    def _fit(self) -> tuple[float, float, float]:
        """Weighted straight-line fit of the log rate against distance.

        Returns:
            The slope, its standard error, and the intercept, all ``nan`` with fewer than two usable
            distances.

        """
        x, y, sigma = self._fit_arrays()
        if x.size < 2:
            return math.nan, math.nan, math.nan
        (slope, intercept), covariance = np.polyfit(x, y, 1, w=1 / sigma, cov="unscaled")
        return float(slope), float(np.sqrt(covariance[0, 0])), float(intercept)


@dataclass
class LambdaSimulation:
    """Memory simulation run at several code distances, reporting the error suppression factor.

    Each ``(code, layout)`` point becomes its own :class:`MemorySimulation`, sharing :attr:`options`
    except for the layout. There is no sweep to pass: the distances are the sweep.
    """

    points: Sequence[tuple[StabilizerCode, CircuitLayout | None]]
    """One ``(code, layout)`` pair per distance, sorted by distance on construction.

    A layout left as ``None`` defaults to the identity layout over the qubits that distance's
    circuit uses.
    """

    options: MemorySimulationOptions
    """Options shared by every distance. Their ``layout`` is ignored in favor of each point's own."""

    def __post_init__(self) -> None:
        """Sort the points by distance and check the comparison they describe is meaningful.

        Raises:
            ValueError: If fewer than two points are given, if two of them share a distance, or if
                :attr:`options` carries no noise model.

        """
        if len(self.points) < 2:
            raise ValueError(f"A suppression factor needs at least two distances, got {len(self.points)}.")

        distances = [_distance(code) for code, _ in self.points]
        if len(set(distances)) != len(distances):
            raise ValueError(f"Each distance may appear once, got {sorted(distances)}.")
        if self.options.noise_model is None:
            raise ValueError(
                "LambdaSimulation needs an explicit noise model: every distance has to see the "
                "same noise for the comparison to mean anything."
            )

        self.points = sorted(self.points, key=lambda point: _distance(point[0]))

    @classmethod
    def from_distance_range(
        cls,
        code_factory: Callable[[int], StabilizerCode],
        distance_start: int,
        distance_stop: int,
        options: MemorySimulationOptions,
        layouts: Mapping[int, CircuitLayout] | None = None,
    ) -> LambdaSimulation:
        """Build a sweep stepping by two from *distance_start* up to *distance_stop*.

        Args:
            code_factory: Builds the code of a given distance, e.g. ``lambda d: SurfaceCode(width=d)``.
            distance_start: First distance of the sweep, whose parity the whole sweep keeps.
            distance_stop: Last distance of the sweep, included when the step lands on it.
            options: Shared simulation options, as in :attr:`options`.
            layouts: Layout to use at each distance. A distance missing from it gets the identity
                layout over the qubits its circuit uses.

        Returns:
            The simulation over that range of distances.

        Raises:
            ValueError: If the range holds fewer than two distances.

        """
        distances = list(range(distance_start, distance_stop + 1, 2))
        if len(distances) < 2:
            raise ValueError(
                f"The range {distance_start} to {distance_stop} holds {len(distances)} distances "
                "stepping by two, and a suppression factor needs two."
            )
        resolved = layouts or {}
        return cls(points=[(code_factory(distance), resolved.get(distance)) for distance in distances], options=options)

    def with_noise_model(self, noise_model: NoiseModel) -> LambdaSimulation:
        """Return the same simulation set up to run against another noise model.

        Args:
            noise_model: The noise model to run against instead.

        Returns:
            A new simulation, leaving this one unchanged.

        """
        return LambdaSimulation(
            points=self.points, options=self.options.model_copy(update={"noise_model": noise_model})
        )

    @property
    def distances(self) -> list[int]:
        """The distances this simulation runs, in increasing order."""
        return [_distance(code) for code, _ in self.points]

    @property
    def memory_simulations(self) -> list[MemorySimulation]:
        """One memory simulation per point, in increasing order of distance."""
        return [
            MemorySimulation(code=code, options=self.options.model_copy(update={"layout": layout}))
            for code, layout in self.points
        ]

    def tasks(self) -> list[sinter.Task]:
        """Build one sinter task per point, labeled by its distance.

        Returns:
            The tasks, in increasing order of distance.

        """
        return [simulation.generate_task(code=simulation.code) for simulation in self.memory_simulations]

    def run(
        self,
        *,
        num_workers: int = 4,
        max_shots: int = 2_000_000,
        max_errors: int = 40_000,
    ) -> LambdaSimulationData:
        """Run every distance and fit the suppression factor onto the rates.

        Args:
            num_workers: Worker processes passed to :func:`sinter.collect`.
            max_shots: Maximum shots per distance.
            max_errors: Maximum logical errors per distance. The uncertainty falls as
                ``1 / sqrt(max_errors)``.

        Returns:
            The memory data over the distance sweep, and the factor it fits.

        """
        simulations = self.memory_simulations
        decoder = resolve_decoder(self.options.decoder)
        stats = sinter.collect(
            num_workers=num_workers,
            max_shots=max_shots,
            max_errors=max_errors,
            tasks=[simulation.generate_task(code=simulation.code) for simulation in simulations],
            custom_decoders={decoder.name: decoder},
        )
        # Any of them analyzes the same: the per-point distance comes from each task's metadata, and
        # only the fallback for a code without one differs.
        return LambdaSimulationData(memory=simulations[0].analyze(stats, [DISTANCE.name]))


def _distance(code: StabilizerCode) -> int:
    """Read a code's distance, which :class:`StabilizerCode` does not promise.

    Raises:
        ValueError: If the code carries no distance.

    """
    distance = getattr(code, "distance", None)
    if distance is None:
        raise ValueError(f"{type(code).__name__} exposes no distance, so Lambda cannot be defined for it.")
    return int(distance)
