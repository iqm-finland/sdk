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

"""Error budget of the logical error rate over the channels of a noise model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import xarray as xr

from exa.common.data import Sweep
from iqm.qecs.core import StabilizerCode
from iqm.qecs.error_model import NoiseModel
from iqm.qecs.experiments.experiment_helpers.circuits import build_memory_circuit
from iqm.qecs.simulations.constants import (
    BASELINE_MODEL_LABEL,
    BUDGET_EXTRA_HUES,
    BUDGET_STYLES,
    BUDGET_SUBTITLE,
    BUDGET_UNGROUPED_HUE,
    MINOR_CONTRIBUTION_FRACTION,
    MINOR_CONTRIBUTION_LABEL,
    NOISE_MODEL,
    NORMALIZED_RATE_AXIS_LABEL,
    WITHOUT_CHANNEL_LABEL,
)
from iqm.qecs.simulations.memory import MemorySimulation, MemorySimulationData, MemorySimulationOptions


@dataclass
class ErrorBudgetData(MemorySimulationData):
    """Result of an :class:`ErrorBudget` run: error rate per swept noise model, and the budget over them.

    Every rate is the distance-normalized one,
    :attr:`~iqm.qecs.simulations.memory.MemorySimulationData.normalized_logical_error_rate`, so a
    contribution is a share of the normalized logical error rate rather than of the raw
    :attr:`~iqm.qecs.simulations.memory.MemorySimulationData.logical_error_probability`.

    The budget reads the model axis alone, which is the single axis :meth:`ErrorBudget.run`
    sweeps; pairing it with a second sweep leaves the plot without a bar to draw.
    """

    def contributions(self) -> dict[str, float]:
        """Return the fraction of the baseline error rate each channel accounts for.

        Returns:
            Channel name mapped to ``(p_full - p_without) / p_full``, largest first.

        """
        rates = self._rates(self.normalized_logical_error_rate)
        baseline = rates[BASELINE_MODEL_LABEL]
        prefix = WITHOUT_CHANNEL_LABEL.format(channel="")
        fractions = {
            label.removeprefix(prefix): (baseline - rate) / baseline
            for label, rate in rates.items()
            if label.startswith(prefix)
        }
        return dict(sorted(fractions.items(), key=lambda item: -item[1]))

    def _rates(self, rates: xr.DataArray) -> dict[str, float]:
        """One of this data's rate arrays keyed by noise model label, dropping the models with no shots."""
        return {
            str(label): float(rate)
            for label, rate in zip(self.sweeps[NOISE_MODEL.name], np.asarray(rates))
            if np.isfinite(rate)
        }

    @staticmethod
    def _single_value(values_over_points: xr.DataArray, name: str) -> int:
        """The one value a per-point field holds over a budget, which reports it as a single number."""
        values = np.unique(np.asarray(values_over_points))
        if values.size != 1:
            raise ValueError(f"{name} takes more than one value here ({values.tolist()}), so it has no single value.")
        return int(values[0])

    @staticmethod
    def _segment_styles(channels: list[str]) -> list[tuple[str, str, str | None]]:
        """Order *channels* by operation family, each paired with the hue and hatch it is drawn in.

        Channels come in :data:`BUDGET_STYLES` order, so the stack groups by operation rather than by
        size. A channel that mapping does not name keeps its own hue from :data:`BUDGET_EXTRA_HUES`,
        and falls back to :data:`BUDGET_UNGROUPED_HUE` once those run out; either way it is drawn
        rather than dropped, since a missing segment would silently understate the bar.
        """
        present = set(channels)
        styled = [(channel, *BUDGET_STYLES[channel]) for channel in BUDGET_STYLES if channel in present]
        for index, channel in enumerate(channel for channel in channels if channel not in BUDGET_STYLES):
            hue = BUDGET_EXTRA_HUES[index] if index < len(BUDGET_EXTRA_HUES) else BUDGET_UNGROUPED_HUE
            styled.append((channel, hue, None))
        return styled

    def plot(
        self,
        *,
        title: str = "Error budget of the logical error rate per cycle",
        min_fraction: float = MINOR_CONTRIBUTION_FRACTION,
    ) -> Figure:
        """Plot the budget as one stacked bar against the full model's rate.

        A contribution below *min_fraction* is named in the legend as being under it instead of
        drawn, since its segment would be too thin to see.

        Args:
            title: First title line. The rate line is appended to it.
            min_fraction: Smallest contribution still drawn as a segment.

        Returns:
            The figure, already closed so a notebook does not draw it twice.

        """
        baseline = self._rates(self.normalized_logical_error_rate)[BASELINE_MODEL_LABEL]
        per_cycle = self._rates(self.logical_error_rate)[BASELINE_MODEL_LABEL]
        contributions = self.contributions()
        styles = self._segment_styles(list(contributions))
        width = 0.45

        fig, ax = plt.subplots(figsize=(7.0, 5.0))
        handles: dict[str, Any] = {}
        bottom = 0.0
        for channel, hue, hatch in styles:
            fraction = contributions[channel]
            if fraction < min_fraction:
                continue
            height = fraction * baseline
            # ``edgecolor`` draws the hatch as well as the segment's separator, so the one white
            # setting both parts the stack and renders the texture over the fill.
            bars = ax.bar(
                0.0,
                height,
                width=width,
                bottom=bottom,
                label=channel,
                facecolor=hue,
                hatch=hatch,
                edgecolor="white",
                linewidth=0.8,
                zorder=3,
            )
            handles.setdefault(channel, bars)
            ax.annotate(
                f"{fraction:.1%}",
                xy=(width / 2, bottom + height / 2),
                # Clear of the bar's edge, and of the dashed line's overhang past it.
                xytext=(12, 0),
                textcoords="offset points",
                ha="left",
                va="center",
                fontsize=9,
                fontweight="bold",
            )
            bottom += height
        # Draw the baseline as a segment rather than an axhline.
        overhang = width * 0.55
        (line,) = ax.plot(
            [-overhang, overhang],
            [baseline, baseline],
            color="black",
            linestyle="--",
            linewidth=1.4,
            zorder=4,
        )

        # A single bar needs no tick of its own: the legend already names every segment.
        ax.set_xticks([])
        # Just enough room to the right of the bar for the labels and the legend.
        ax.set_xlim(-0.5, 1.0)
        ax.set_ylim(min(0.0, bottom) * 1.15, (max(baseline, bottom) or 1.0) * 1.15)
        # Formatted with no arguments: the template only escapes its mathtext braces.
        ax.set_ylabel(NORMALIZED_RATE_AXIS_LABEL)
        # The bar is in normalized units, so the rate it all came from is stated rather than implied.
        # The budget sweeps models over one code at one depth, so both hold a single value here.
        subtitle = BUDGET_SUBTITLE.format(
            baseline_label=BASELINE_MODEL_LABEL,
            rate=per_cycle,
            distance=self._single_value(self.distance, "distance"),
            cycle_count=self._single_value(self.cycle_count, "cycle_count"),
        )
        ax.set_title(f"{title}\n{subtitle}", fontsize=11)
        ax.grid(True, axis="y", linestyle=":", linewidth=0.5, zorder=0)
        # A closed frame, rather than the left and bottom spines alone.
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.8)
        # Reference line first, then the channels top-down as the stack reads, then the ones too
        # small to have a segment.
        minor = [(channel, hue, hatch) for channel, hue, hatch in styles if channel not in handles]
        extra = [Patch(facecolor=hue, hatch=hatch, edgecolor="white") for _channel, hue, hatch in minor]
        extra_labels = [
            MINOR_CONTRIBUTION_LABEL.format(channel=channel, threshold=min_fraction) for channel, _hue, _hatch in minor
        ]
        drawn = list(handles)[::-1]
        ax.legend(
            [line, *(handles[channel] for channel in drawn), *extra],
            # The rate itself is on the title, so the legend only names the line.
            [BASELINE_MODEL_LABEL, *drawn, *extra_labels],
            loc="upper right",
            framealpha=0.9,
        )
        fig.tight_layout()
        plt.close(fig)
        return fig


@dataclass
class ErrorBudget:
    """Memory simulation of one code, swept over the channels of one noise model.

    The sweep holds the base model and one variant per channel, with that channel disabled. Taking a
    channel away gives :meth:`ErrorBudgetData.contributions`, the fraction of the error rate that
    disappears with it, ``(p_full - p_without) / p_full``, and :meth:`ErrorBudgetData.plot` stacks
    those fractions against the full model's rate. That is ``N + 1`` simulations for ``N`` channels.

    The base model is ``options.noise_model``, or a mock model when that is ``None``. The budget
    does not sum to 1: the logical error rate is nonlinear in the set of active channels.
    """

    code: StabilizerCode
    """The code whose memory experiment is budgeted."""

    options: MemorySimulationOptions = field(default_factory=MemorySimulationOptions)
    """Simulation options. Their ``noise_model`` is the base model, or a mock model when ``None``."""

    @property
    def memory_simulation(self) -> MemorySimulation:
        """The memory simulation this budget sweeps, rebuilt on each access."""
        return MemorySimulation(code=self.code, options=self.options)

    def budget_models(self, simulation: MemorySimulation | None = None) -> list[NoiseModel]:
        """Return the base model, then one variant per channel.

        Every active channel of the base model gets a variant; a channel that never fires simply
        comes out at a contribution of zero. Every model is a copy, so the caller's model is never
        mutated.

        Args:
            simulation: The simulation whose layout the mock fallback is built over. Defaults to a
                fresh :attr:`memory_simulation`, and is passed in by :meth:`run` so that the models
                and the run that uses them cannot resolve different layouts.

        Returns:
            The models, starting with the baseline, then the ``without`` variant of every channel.

        """
        simulation = simulation if simulation is not None else self.memory_simulation
        circuit = build_memory_circuit(self.code, self.options.initial_state, self.options.cycle_count)
        layout = simulation.resolve_layout(circuit.num_qubits)
        base = self.options.noise_model if self.options.noise_model is not None else NoiseModel.from_mock(layout)

        baseline = base.copy()
        baseline.label = BASELINE_MODEL_LABEL
        models = [baseline]

        names = list(dict.fromkeys(c.name for c in base.channels if c.enabled and c.scale != 0.0))
        for name in names:
            model = base.copy()
            model.label = WITHOUT_CHANNEL_LABEL.format(channel=name)
            for channel in model.channels:
                # A name can repeat, so every match has to be switched, not only the first.
                if channel.name == name:
                    channel.enabled = False
            models.append(model)
        return models

    def run(self, *, num_workers: int = 4, max_shots: int = 100_000, max_errors: int = 1_000) -> ErrorBudgetData:
        """Run the budget: one simulation of the base model, then one per disabled channel.

        There is no sweep to pass. The budget sweeps its own channel models, and a second axis would
        leave it without a single rate per model to difference.

        Args:
            num_workers: Worker processes passed to :func:`sinter.collect`.
            max_shots: Maximum shots per model.
            max_errors: Maximum logical errors per model.

        Returns:
            The data swept over :meth:`budget_models`, carrying the contributions and their plot.

        """
        # Built once and shared, so the models and the run resolve the same layout.
        simulation = self.memory_simulation
        data = simulation.run(
            default_sweep=Sweep(parameter=NOISE_MODEL, data=self.budget_models(simulation)),
            num_workers=num_workers,
            max_shots=max_shots,
            max_errors=max_errors,
        )
        # A rewrap rather than a copy: ErrorBudgetData adds two methods to the parent's fields and
        # holds no fields of its own, so every attribute of the parent's data is a field of it.
        return ErrorBudgetData(**vars(data))
