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

import numpy as np

from exa.common.data import DataType, Parameter

PHYSICAL_ERROR = Parameter("physical_error_rate", "Added error rate to circuit", unit="", data_type=DataType.FLOAT)
"""Error rate of the noisy circuit."""

NOISE_MODEL = Parameter("noise_model", "Noise model applied to the circuit", unit="", data_type=DataType.ANYTHING)
"""Noise model applied to the circuit.

Use this to sweep over :class:`~iqm.qecs.error_model.NoiseModel` instances. Models are identified in
``json_metadata`` by their :attr:`~iqm.qecs.error_model.NoiseModel.label`, so set that to name the
points of your sweep.
"""

DISTANCE = Parameter("distance", "Code distance of the simulated patch", unit="", data_type=DataType.INT)
"""Code distance of the simulated patch.

The axis a :class:`~iqm.qecs.simulations.LambdaSimulation` reports on. Results are reassembled by
the swept parameter's name, so the axis a run declares has to be the one its tasks are labeled by.
"""

DEFAULT_ERROR_RATES = np.logspace(-4, -2, 5)
"""Error rates covered by :meth:`MemorySimulation.get_default_sweep`."""

NOISE_MODEL_CONFLICTS = frozenset({"layout"})
"""Parameters a :data:`NOISE_MODEL` sweep cannot be combined with.

A swept model brings its own rate tables, already keyed by physical qubit, so ``layout`` has
nothing left to remap. A :data:`PHYSICAL_ERROR` sweep is likewise ignored, but it is dropped rather
than rejected, since it is also the default sweep a model sweep is expected to replace.
"""

BASELINE_MODEL_LABEL = "full model"
"""Label of the unmodified base model of an error budget, the reference of every contribution."""

WITHOUT_CHANNEL_LABEL = "without {channel}"
"""Label template of the error budget variant that has one channel disabled."""

IDLING_HUE = "#2a78d6"  # blue
TQB_HUE = "#eb6834"  # orange
READOUT_HUE = "#1baf7a"  # green
SQB_HUE = "#eda100"  # amber

BUDGET_STYLES: dict[str, tuple[str, str | None]] = {
    "idling": (IDLING_HUE, None),
    "idling_no_gate": (IDLING_HUE, None),
    "tqb_depolarize": (TQB_HUE, None),
    "tqb_idling": (TQB_HUE, "//"),
    "readout_flip": (READOUT_HUE, None),
    "readout_qnd": (READOUT_HUE, "//"),
    "sqb_depolarize": (SQB_HUE, None),
    "sqb_idling": (SQB_HUE, "//"),
}
""":meth:`ErrorBudgetData.plot` segment styling: the hue and hatch each channel is drawn in.

One hue per operation family, so a family reads as a single block of the bar whatever its channels
contribute; within a family, a solid fill is the operation's own infidelity and a hatched one the
error that rides along with it.

Insertion order is the stack order, so the channels of a family have to stay adjacent for it to come
out as one block. The order is therefore by family rather than by size, the size being printed on
each segment anyway.

``"idling"`` and ``"idling_no_gate"`` are both named because a model carries one or the other, never
both: the unsplit channel and the no-gate share of
:data:`~iqm.qecs.error_model.noise_model.IDLING_CHANNEL_TARGET_GROUPS` mean the same thing here.

Hues are the first four slots of a categorical palette validated for adjacent-pair separation under
color-vision deficiency. Two of them fall below a 3:1 contrast ratio on a light surface, which the
palette permits only beside visible labels, so the per-segment percentages are load-bearing rather
than decorative.
"""

BUDGET_EXTRA_HUES: tuple[str, ...] = (
    "#e87ba4",  # pink
    "#008300",  # dark green
    "#4a3aa7",  # purple
    "#e34948",  # red
)
"""Hues for channels :data:`BUDGET_STYLES` does not name, assigned in order, never cycled.

Continues the same categorical palette. A budget with more unnamed channels than hues leaves the
surplus grey rather than reusing one, since a repeated hue reads as a repeated entity.
"""

BUDGET_UNGROUPED_HUE = "#8c8c88"
"""Hue of every channel past :data:`BUDGET_EXTRA_HUES`, drawn as one visually undifferentiated set."""

MINOR_CONTRIBUTION_FRACTION = 0.01
""":meth:`ErrorBudgetData.plot` default below which a contribution is a legend entry, not a segment."""

MINOR_CONTRIBUTION_LABEL = "{channel} (<{threshold:.0%})"
"""Legend entry template of an error budget contribution too small to plot."""

BUDGET_SUBTITLE = r"{baseline_label}:  $\epsilon = {rate:.2e}$,  $d = {distance}$,  $t = {cycle_count}$"
"""Second title line of an error budget, stating the rate the fractions are shares of."""

NORMALIZED_RATE_AXIS_LABEL = r"Normalized logical error rate,  $\epsilon^{2/(d+1)}$"
"""Axis label naming the normalization in matplotlib mathtext."""
