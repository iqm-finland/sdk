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

"""Generic detection event fraction and heatmap plots for stim circuits."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import re
from typing import Any, Literal, SupportsFloat

from matplotlib import colormaps, colors
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import stim
import xarray as xr

from iqm.qecs.core import StabilizerCode, Tile, min_max_complex
from iqm.qecs.core.utils import code_has_overlapping_tiles, get_qubit_to_tile_map
from iqm.qecs.experiments.analysis_helpers.detectors import compute_detection_probabilities, get_detector_bulk_average
from iqm.qecs.experiments.analysis_helpers.fitting import loglinear_regression
from iqm.qecs.utils.visualize import plot_codes

DETECTOR_DIM = "detector"
"""Name of the flat dimension of a detection data array. One entry per detector, i.e. per qubit and
QEC cycle."""

NO_BASIS = ""
"""Basis of a detector whose stabilizer basis is unknown, e.g. because no code was given. The empty
string rather than ``None``, because ``groupby`` drops the groups of missing coordinate values."""

BASIS_PANEL_ORDER = ("Z", "X")
"""Stabilizer bases in the order their panels are drawn, Z leftmost. Any other basis follows them,
in alphabetical order."""


def _basis_of(tile: Tile | None) -> str:
    """The stabilizer basis of a tile, :data:`NO_BASIS` when there is no tile or it has no basis."""
    return tile.basis if tile is not None and tile.basis else NO_BASIS


def _basis_panel_key(basis: str) -> tuple[int, str]:
    """Sort key putting the panel of a basis where :data:`BASIS_PANEL_ORDER` wants it."""
    known = basis in BASIS_PANEL_ORDER
    return (BASIS_PANEL_ORDER.index(basis) if known else len(BASIS_PANEL_ORDER), basis)


def detection_data_array(
    ancilla_qubits: Sequence[str],
    stabilizer_weights: Sequence[int],
    stabilizer_bases: Sequence[str],
    detection_probability: np.ndarray,
    cycles: Sequence[float] | np.ndarray | None = None,
) -> xr.DataArray:
    """Build a detection data array out of per-qubit detection event fractions and their metadata.

    The detection data array is the flat table that the extraction functions, e.g.
    :func:`extract_detection_probabilities`, hand to the plotting functions, e.g.
    :func:`plot_detection_probability_panels`. It holds one detection-event fraction per detector,
    over the dimension ``DETECTOR_DIM``, with a column for the qubit measuring the stabilizer
    (``ancilla_qubits``), the weight (``stabilizer_weights``) and the basis (``stabilizer_bases``)
    of that stabilizer, and the QEC cycle (``cycle``). The basis decides which subplot a detector is
    drawn in, the weight how it is grouped, styled and colored within that subplot, and the qubit
    labels it.

    Args:
        ancilla_qubits: Label of the qubit measuring each stabilizer.
        stabilizer_weights: Weight of each stabilizer, i.e. how many data qubits it touches, 0 when unknown.
        stabilizer_bases: Basis of each stabilizer, :data:`NO_BASIS` when unknown.
        detection_probability: Detection-event fractions of shape ``(len(ancilla_qubits), cycle_count)``,
            NaN in the cycles in which a qubit has no detector.
        cycles: The QEC cycle each column of ``detection_probability`` was measured in, i.e. the
            detector times of the experiment, which must be distinct. Omit it when the columns are
            consecutive cycles starting at 0, which is what it falls back to.

    Returns:
        Detection data array of ``len(ancilla_qubits) * cycle_count`` entries.

    Raises:
        ValueError: ``cycles`` does not have one distinct entry per column of
            ``detection_probability``.

    """
    probabilities = np.asarray(detection_probability, dtype=float)
    num_ancilla_qubits, num_cycles = probabilities.shape
    # The detector times are what the cycle axis is drawn along, so taking the column index instead
    # would move the detectors: times [1, 2, 3] would be drawn at 0, 1, 2, and the gaps of a sweep
    # measuring every other cycle, [0, 2, 4], would be squashed away into 0, 1, 2.
    # atleast_1d, so that the single cycle of a one-column array may be given as a scalar.
    cycle_times = np.arange(num_cycles) if cycles is None else np.atleast_1d(np.asarray(cycles))
    if cycle_times.ndim != 1 or cycle_times.shape[0] != num_cycles:
        raise ValueError(
            f"Got cycles of shape {cycle_times.shape} for detection probabilities of {num_cycles} cycles, "
            "there must be one cycle per column."
        )
    # The cycle is half of the index of a detector, so a repeated time would make two detectors of a
    # qubit the same one. Caught here rather than in the unstack of to_qubit_cycle_matrix, which
    # fails far from the call with nothing but "index contains duplicate entries".
    if len(np.unique(cycle_times)) != num_cycles:
        raise ValueError(f"Got the duplicate cycles {cycle_times.tolist()}, the detector times must be distinct.")
    return xr.DataArray(
        probabilities.reshape(-1),
        dims=[DETECTOR_DIM],
        coords={
            "ancilla_qubits": (DETECTOR_DIM, np.repeat(np.asarray(ancilla_qubits, dtype=str), num_cycles)),
            "stabilizer_weights": (DETECTOR_DIM, np.repeat(np.asarray(stabilizer_weights, dtype=int), num_cycles)),
            "stabilizer_bases": (DETECTOR_DIM, np.repeat(np.asarray(stabilizer_bases, dtype=str), num_cycles)),
            "cycle": (DETECTOR_DIM, np.tile(cycle_times, num_ancilla_qubits)),
        },
        name="detection_probability",
    )


def group_detection_data_by_basis(detection_data: xr.DataArray) -> list[tuple[str, xr.DataArray]]:
    """Group a detection data array into the subplots its detectors belong to.

    Args:
        detection_data: Detection data array, as built by :func:`detection_data_array`.

    Returns:
        The stabilizer basis and the detectors measuring it, one entry per subplot, in
        :data:`BASIS_PANEL_ORDER`. Empty detection data gives one empty group, so that a figure of
        it still has a panel to draw.

    """
    if detection_data.sizes.get(DETECTOR_DIM, 0) == 0:
        return [(NO_BASIS, detection_data)]
    panels = [(str(basis), group) for basis, group in detection_data.groupby("stabilizer_bases")]
    return sorted(panels, key=lambda panel: _basis_panel_key(panel[0]))


def group_detection_data_by_weight(detection_data: xr.DataArray) -> list[tuple[int, xr.DataArray]]:
    """Group a detection data array by the weight of the stabilizer its detectors measure.

    Args:
        detection_data: Detection data array, as built by :func:`detection_data_array`.

    Returns:
        The stabilizer weight and the detectors of that weight, by ascending weight. Empty detection
        data gives no groups.

    """
    if detection_data.sizes.get(DETECTOR_DIM, 0) == 0:
        return []
    return [(int(weight), group) for weight, group in detection_data.groupby("stabilizer_weights")]


def _qubit_sort_key(qubit: str) -> tuple[str | int, ...]:
    """Sort key ordering a qubit label by the numbers in it, so that ``QB9`` comes before ``QB10``."""
    # Splitting on a capturing group keeps the separators, so the parts alternate text, number,
    # text, ... for every label. Equal positions therefore always compare like with like.
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", qubit))


def qubit_labels(detection_data: xr.DataArray) -> list[str]:
    """The labels of the qubits in a detection data array, sorted and without repetition.

    Args:
        detection_data: Detection data array, as built by :func:`detection_data_array`.

    Returns:
        Qubit labels, sorted by the qubit numbers in them, e.g. ``QB9`` before ``QB10``. Labels
        without a number are sorted alphabetically.

    """
    return sorted({str(qubit) for qubit in detection_data.ancilla_qubits.values}, key=_qubit_sort_key)


def qubits_by_weight(detection_data: xr.DataArray) -> list[str]:
    """The qubits of a detection data array, grouped by the weight of the stabilizer they measure.

    Args:
        detection_data: Detection data array, as built by :func:`detection_data_array`.

    Returns:
        Qubit labels, by ascending stabilizer weight and, within one weight, sorted by qubit number.

    """
    return [qubit for _, group in group_detection_data_by_weight(detection_data) for qubit in qubit_labels(group)]


def to_qubit_cycle_matrix(detection_data: xr.DataArray) -> xr.DataArray:
    """Reshape a flat detection data array into a qubit by cycle matrix.

    Args:
        detection_data: Detection data array, as built by :func:`detection_data_array`.

    Returns:
        Detection-event fractions with dimensions ``(ancilla_qubits, cycle)``, both sorted ascending.

    """
    flat = detection_data.drop_vars(["stabilizer_weights", "stabilizer_bases"])
    # The stub of set_index takes one coordinate per dimension, but it does accept several.
    multi_index = flat.set_index({DETECTOR_DIM: ["ancilla_qubits", "cycle"]})  # type: ignore[dict-item]
    return multi_index.unstack(DETECTOR_DIM)


def _widest_limit(limits: Sequence[tuple[float, float]], inverted: bool) -> tuple[float, float]:
    """The smallest range covering all of ``limits``, in the direction the axis is drawn in."""
    low = min(min(limit) for limit in limits)
    high = max(max(limit) for limit in limits)
    return (high, low) if inverted else (low, high)


def unify_axis_limits(axes: Sequence[plt.Axes]) -> None:
    """Give every panel the same x and the same y range, the widest one any of them needs.

    Matplotlib scales every subplot to its own data, which pulls the panels of one figure apart:
    a basis without a detector in the first and the last cycle gets a shorter cycle axis, and a
    basis with fewer detectors a shorter qubit axis. Panels of the same figure are meant to be
    compared, so they are given a common range instead.

    Args:
        axes: Panels of one figure. Colorbar axes must not be included.

    """
    x_limits = [ax.get_xlim() for ax in axes]
    y_limits = [ax.get_ylim() for ax in axes]
    for ax in axes:
        ax.set_xlim(_widest_limit(x_limits, ax.xaxis_inverted()))
        ax.set_ylim(_widest_limit(y_limits, ax.yaxis_inverted()))


def _plot_basis_panels(
    detection_data: xr.DataArray,
    draw_panel: Callable[[plt.Axes, xr.DataArray, str], None],
    *,
    panel_size: tuple[float, float],
    sharey: bool,
    title: str | None,
) -> Figure:
    """Draw one subplot per stabilizer basis, all of them with the same axis ranges.

    Args:
        detection_data: Detection data array, as built by :func:`detection_data_array`.
        draw_panel: Draws the detectors of one basis on one axes, given the axes, the detection
            data of that basis and its basis label.
        panel_size: Width and height of a single panel, in inches.
        sharey: Whether the panels share their y axis, i.e. their tick labels.
        title: Optional figure title.

    Returns:
        Matplotlib figure.

    """
    panels = group_detection_data_by_basis(detection_data)
    panel_width, panel_height = panel_size

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(panel_width * len(panels), panel_height),
        squeeze=False,
        sharey=sharey,
    )
    panel_axes: list[plt.Axes] = list(axes.flatten())

    for ax, (basis, panel_data) in zip(panel_axes, panels, strict=True):
        draw_panel(ax, panel_data, basis)

    unify_axis_limits(panel_axes)

    if title is not None:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_2d_detection_probability(
    ax: plt.Axes,
    detection_data: xr.DataArray,
    basis: str,
    vmax: float,
) -> None:
    """Plot detection-event fractions in 2D matrix.

    Args:
        ax: Matplotlib axes to draw on.
        detection_data: Detection data array of this panel. Its qubits become the rows of the
            matrix, grouped by the weight of the stabilizer they measure.
        basis: Basis label for the panel title, or :data:`NO_BASIS`.
        vmax: Upper end of the color scale, shared by every panel so they stay comparable.

    """
    det_prob = to_qubit_cycle_matrix(detection_data).sel(ancilla_qubits=qubits_by_weight(detection_data))
    det_prob.attrs["long_name"] = "Detection event fraction"
    # Explicitly a pcolormesh: the generic plot dispatches on the squeezed shape, so a panel with a
    # single detector would end up a line plot.
    det_prob.plot.pcolormesh(ax=ax, vmin=0, vmax=vmax)
    ax.set_xlabel("QEC cycle")
    ax.set_ylabel("Physical qubit")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if basis != NO_BASIS:
        ax.set_title(f"{basis}-type detectors", fontsize=10)


_WEIGHT_MARKERS: dict[int, str] = {2: "s", 3: "^", 4: "o", 6: "H", 8: "D"}
_WEIGHT_LINESTYLES: dict[int, str] = {2: "--", 3: "-.", 4: "-", 6: "-", 8: ":"}

MAX_MARKERS_PER_LINE = 20
"""Longest line, in points, that is still drawn with per-point markers. Beyond this the markers
overlap into an unreadable band, so only the line itself is drawn."""

DEF_AXIS_MARGIN = 0.05
"""Relative y-axis margin of detection-event fraction plots."""

MAX_QUBITS_PER_LEGEND = 20
"""Most qubits that still get a per-qubit legend. Above this the legend is taller than the
figure and the ``tab20`` colors start repeating, so ``hue="auto"`` resolves to ``"weight"``."""


def _get_color_map_for_plot(
    hue: Literal["auto", "qubit", "weight"],
    weight_groups: dict[int, list[str]],
    num_qubits: int,
) -> tuple[dict[int, tuple[float, float, float, float]], Literal["qubit", "weight"]]:
    """Get a color map for the selected hue and the available weight groups.

    The default color map is "tab10". A larger color map for hue "qubit"
    is used if there are more than 10 qubits.

    Args:
        hue: The hue of the color map: auto, qubit, or weight.
        weight_groups: The weight groups to use for hue "weight".
        num_qubits: The number of qubits to plot.

    Returns:
        A dictionary mapping a qubit or weight to a color, and the resolved hue.

    """
    resolved_hue = ("weight" if num_qubits > MAX_QUBITS_PER_LEGEND else "qubit") if hue == "auto" else hue
    if resolved_hue == "weight":
        cmap = colormaps["tab10"]
        return ({weight: cmap(i % cmap.N) for i, weight in enumerate(weight_groups)}, "weight")
    else:
        cmap = colormaps["tab20"] if num_qubits > colormaps["tab10"].N else colormaps["tab10"]
        return ({i: cmap(i) for i in range(cmap.N)}, "qubit")


def plot_1d_detection_probability(
    ax: plt.Axes,
    detection_data: xr.DataArray,
    hue: Literal["auto", "qubit", "weight"],
    basis: str,
) -> None:
    """Render a 1D plot detection-event fractions for each detector.

    Args:
        ax: Matplotlib axes to draw on.
        detection_data: Detection data array of this panel.
        hue: Coloring strategy.  ``"auto"`` picks ``"weight"`` above ``MAX_QUBITS_PER_LEGEND``
            qubits and ``"qubit"`` below; ``"qubit"`` and ``"weight"`` are always honored.
        basis: Basis label for the panel title, or :data:`NO_BASIS`.

    """
    weight_data = group_detection_data_by_weight(detection_data)
    weight_groups = {weight: qubit_labels(group) for weight, group in weight_data}
    single_weight_group: bool = weight_groups.keys() == {0}

    show_markers = len(np.unique(detection_data.cycle.values)) <= MAX_MARKERS_PER_LINE

    color_map, resolved_hue = _get_color_map_for_plot(hue, weight_groups, len(qubit_labels(detection_data)))
    color_idx = 0

    weight_mean_def: dict[int, float] = {}
    for weight, group in weight_data:
        marker = _WEIGHT_MARKERS.get(weight, "x")
        ls = _WEIGHT_LINESTYLES.get(weight, "-") if len(weight_data) > 1 else "-"
        qubit_means: list[float] = []
        # By qubit number rather than in the lexicographic order of a groupby, so that the colors
        # are handed out in the order the legend lists the qubits in. Otherwise the light and the
        # dark half of a tab20 pair, color 0 and 1, end up on qubits far apart in the legend, e.g.
        # on QB1 and QB10, and the entries next to each other get near identical shades.
        for qubit in qubit_labels(group):
            detectors = np.flatnonzero(group.ancilla_qubits.values == qubit)
            trace = group.isel({DETECTOR_DIM: detectors}).sortby("cycle")
            qubit_means.append(float(trace.mean()))

            if resolved_hue == "qubit":
                ax.plot(
                    trace.cycle.values,
                    trace.values,
                    marker=marker if show_markers else "None",
                    linestyle=ls,
                    color=color_map[color_idx % len(color_map)],
                    alpha=0.7,
                    markersize=4,
                    label=str(qubit),
                )
                color_idx += 1
            else:
                ax.plot(
                    trace.cycle.values,
                    trace.values,
                    linestyle="-",
                    color=color_map[weight],
                    alpha=0.3,
                    linewidth=1.5,
                )

        if qubit_means:
            weight_mean_def[weight] = np.mean(qubit_means).item()

        if resolved_hue == "weight":
            mean_over_qubits = to_qubit_cycle_matrix(group).mean("ancilla_qubits")
            weight_label = f"Weight-{weight}" if not single_weight_group and weight > 0 else "Mean"
            ax.plot(
                mean_over_qubits.cycle.values,
                mean_over_qubits.values,
                linestyle="-",
                color=color_map[weight],
                alpha=1,
                linewidth=2.3,
                label=weight_label,
            )

    # Axes formatting
    ax.set_xlabel("QEC cycle")
    ax.set_ylabel("Detection event fraction")
    ax.margins(y=DEF_AXIS_MARGIN)
    ax.tick_params(labelleft=True)
    # A handful of evenly spaced ticks, however many QEC cycles the sweep has.
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.3)

    if single_weight_group:
        mean_parts = [f"{round(weight_mean_def[w] * 100, 2):g}%" for w in sorted(weight_mean_def)]
    else:
        mean_parts = [f"W{w}={round(weight_mean_def[w] * 100, 2):g}%" for w in sorted(weight_mean_def)]
    subtitle = f"(Mean DEF: {', '.join(mean_parts)})" if mean_parts else ""
    if basis != NO_BASIS:
        main_title = f"{basis}-type detectors"
        ax.set_title(f"{main_title}\n{subtitle}" if subtitle else main_title, fontsize=12)
    elif subtitle:
        ax.set_title(subtitle, fontsize=12)

    # Legend
    if single_weight_group:
        ax.legend(
            fontsize=10,
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            borderaxespad=0,
            frameon=False,
        )
    else:
        add_1d_detection_probability_legend(ax, weight_groups, list(weight_groups), resolved_hue)


def add_1d_detection_probability_legend(
    ax: plt.Axes,
    weight_groups: dict[int, list[str]],
    sorted_weights: list[int],
    hue: Literal["qubit", "weight"],
) -> None:
    """Add a legend to a 1D detection event fraction plot.

    For ``hue="qubit"`` the legend entries are grouped by stabilizer weight
    with section headers when there is more than one weight group.  For ``hue="weight"`` a
    simple legend is used.

    Args:
        ax: Matplotlib axes containing the plotted lines.
        weight_groups: Mapping from stabilizer weight to the qubit names of that weight, each list as returned by
            :func:`qubit_labels` for the weight group. The legend lists the qubits of a weight in the order they are
            given.
        sorted_weights: Weights in ascending order.
        hue: Coloring strategy.

    """
    single_weight_group: bool = weight_groups.keys() == {0}
    legend_kwargs: dict[str, Any] = {
        "loc": "upper left",
        "bbox_to_anchor": (1.02, 1.0),
        "borderaxespad": 0,
        "frameon": False,
    }

    if hue != "qubit":
        ax.legend(fontsize=10, **legend_kwargs)
        return

    label_to_handle = dict(zip(*reversed(ax.get_legend_handles_labels()), strict=False))

    grouped_handles: list[Any] = []
    grouped_labels: list[str] = []
    for weight in sorted_weights:
        qubits = weight_groups[weight]
        if not single_weight_group:
            grouped_handles.append(plt.Line2D([], [], color="none"))
            grouped_labels.append(f"Weight-{weight}" if weight > 0 else "Unknown weight")
        for qname in qubits:
            if qname in label_to_handle:
                grouped_handles.append(label_to_handle[qname])
                grouped_labels.append(qname if single_weight_group else f"  {qname}")

    ax.legend(grouped_handles, grouped_labels, fontsize=10, alignment="left", **legend_kwargs)


def extract_detection_probabilities(
    circuit: stim.Circuit,
    detection_samples: np.ndarray,
    code: StabilizerCode | None = None,
    *,
    qubit_names: Sequence[str] | None = None,
    by_basis: bool = True,
) -> xr.DataArray:
    """Extract detection-event fractions and their plot metadata from a stim circuit and measurement samples.

    The detection event fractions come from the samples, everything needed to lay them out comes from the
    circuit annotations and the code: ``DETECTOR`` and ``QUBIT_COORDS`` say which qubit and QEC cycle a
    detector belongs to, the code tiles indicate the basis and stabilizer weight of the ancilla qubit.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` and ``DETECTOR`` annotations.
        detection_samples: Boolean array of shape ``(shots, n_detectors)``.
        code: Optional ``StabilizerCode`` for weight/basis grouping. Without it, all detectors end up
            in a single panel without weight information.
        qubit_names: Optional physical qubit names, indexed by stim qubit index. When omitted, the stim
            qubit indices are used as labels.
        by_basis: When ``True`` (default) and a code is given, give every detector the basis it
            measures, which splits the plots into one panel per basis.

    Returns:
        Detection data array, as built by :func:`detection_data_array`. With a code, only the qubits
        measuring one of its stabilizers are kept.

    """
    det_prob = compute_detection_probabilities(circuit, detection_samples)
    if qubit_names is not None:
        det_prob = det_prob.assign_coords(qubit=[qubit_names[int(i)] for i in det_prob.qubit.values])
    det_prob = det_prob.sortby("qubit").transpose("qubit", "time")

    qubit_to_tile = get_qubit_to_tile_map(circuit, code, qubit_names) if code is not None else {}
    qubits = [str(qubit) for qubit in det_prob.qubit.values]
    tiles = [qubit_to_tile.get(qubit) for qubit in qubits]

    detection_data = detection_data_array(
        ancilla_qubits=qubits,
        stabilizer_weights=[len(tile.data_qubits) if tile is not None else 0 for tile in tiles],
        stabilizer_bases=[_basis_of(tile) for tile in tiles] if by_basis else [NO_BASIS] * len(tiles),
        detection_probability=det_prob.values,
        # The detector times the DETECTOR annotations give, which need not start at 0 or be consecutive.
        cycles=det_prob.time.values,
    )
    if code is not None:
        # Only the qubits measuring a stabilizer of the code have a weight; the rest are not plotted.
        detection_data = detection_data.where(detection_data.stabilizer_weights > 0, drop=True)
    return detection_data


def plot_detection_probability_panels(
    detection_data: xr.DataArray,
    *,
    hue: Literal["auto", "qubit", "weight"] = "auto",
    title: str | None = "Detection event fractions",
) -> Figure:
    """Plot detection-event fractions over QEC cycles as line plots, one subplot per stabilizer basis.

    Detectors are grouped by the stabilizer weight recorded in the detection data; ``NaN`` entries,
    e.g. cycles in which an ancilla has no detector, leave a gap in the plot. Every panel gets the
    same cycle and detection-event-fraction range, so the panels stay comparable. For the same data
    as a qubit × cycle heatmap, see :func:`plot_2d_detection_probability_panels`.

    Args:
        detection_data: Detection data array, as returned by an extraction function such as
            :func:`extract_detection_probabilities`.
        hue: Coloring mode.  ``"qubit"`` assigns a unique color per qubit.
            ``"weight"`` assigns one color per stabilizer weight, draws individual qubit traces
            faintly, and overlays the per-weight mean in bold.  ``"auto"`` (default) picks
            ``"weight"`` above 20 qubits, where a per-qubit legend no
            longer fits, and ``"qubit"`` below.
        title: Optional figure title.

    Returns:
        Matplotlib figure.

    """
    return _plot_basis_panels(
        detection_data,
        lambda ax, panel_data, basis: plot_1d_detection_probability(ax, panel_data, hue, basis),
        panel_size=(7, 6),
        sharey=True,
        title=title,
    )


def plot_2d_detection_probability_panels(
    detection_data: xr.DataArray,
    *,
    title: str | None = "Detection event fractions",
) -> Figure:
    """Plot detection-event fractions as a qubit × cycle heatmap, one subplot per stabilizer basis.

    Every panel gets the same color scale and the same cycle and qubit range, so the panels stay
    comparable and their cells keep the same size. The detectors become the rows of their panel,
    grouped by the weight of the stabilizer they measure. For the same data as line plots, see
    :func:`plot_detection_probability_panels`.

    Args:
        detection_data: Detection data array, as returned by an extraction function such as
            :func:`extract_detection_probabilities`.
        title: Optional figure title.

    Returns:
        Matplotlib figure.

    Raises:
        ValueError: There is nothing to plot.

    """
    if detection_data.sizes.get(DETECTOR_DIM, 0) == 0:
        raise ValueError("No detection data given, a heatmap needs at least one detector.")

    # The detection event fractions are never negative, so filling the cycles without a detector with
    # zero keeps the maximum and gives a color scale even for a panel that is all NaN.
    vmax = float(detection_data.fillna(0).max())
    return _plot_basis_panels(
        detection_data,
        lambda ax, panel_data, basis: plot_2d_detection_probability(ax, panel_data, basis, vmax),
        panel_size=(10, 8),
        sharey=False,
        title=title,
    )


def plot_detection_probabilities(
    circuit: stim.Circuit,
    detection_samples: np.ndarray,
    code: StabilizerCode | None = None,
    *,
    qubit_names: Sequence[str] | None = None,
    by_basis: bool = True,
    hue: Literal["auto", "qubit", "weight"] = "auto",
    title: str | None = "Detection event fractions",
) -> Figure:
    """Plot detection-event fractions for each detector over QEC cycles as line plots.

    Extracts the detection event fractions and their plot metadata with
    :func:`extract_detection_probabilities` and draws them with
    :func:`plot_detection_probability_panels`. For a qubit × cycle heatmap of the same data, see
    :func:`plot_2d_detection_probabilities`.

    If a ``StabilizerCode`` is supplied, detectors are grouped by stabilizer
    weight and, when ``by_basis=True``, split into one subplot per stabilizer
    basis.  Without a code all detectors are shown in a single panel without
    weight information.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` and ``DETECTOR`` annotations.
        detection_samples: Boolean array of shape ``(shots, n_detectors)``.
        code: Optional ``StabilizerCode`` for weight/basis grouping.
        qubit_names: Optional physical qubit names.
        by_basis: When ``True`` (default) and a code is given, split into one subplot per
            stabilizer basis.
        hue: Coloring mode.  ``"qubit"`` assigns a unique color per qubit.
            ``"weight"`` assigns one color per stabilizer weight, draws individual qubit traces
            faintly, and overlays the per-weight mean in bold.  ``"auto"`` (default) picks
            ``"weight"`` above 20 qubits, where a per-qubit legend no
            longer fits, and ``"qubit"`` below.
        title: Optional figure title.

    Returns:
        Matplotlib figure.

    """
    detection_data = extract_detection_probabilities(
        circuit,
        detection_samples,
        code,
        qubit_names=qubit_names,
        by_basis=by_basis,
    )
    return plot_detection_probability_panels(detection_data, hue=hue, title=title)


def plot_2d_detection_probabilities(
    circuit: stim.Circuit,
    detection_samples: np.ndarray,
    code: StabilizerCode | None = None,
    *,
    qubit_names: Sequence[str] | None = None,
    by_basis: bool = True,
    title: str | None = "Detection event fractions",
) -> Figure:
    """Plot detection-event fractions for each detector as a qubit × cycle heatmap.

    Extracts the detection event fractions and their plot metadata with
    :func:`extract_detection_probabilities` and draws them with
    :func:`plot_2d_detection_probability_panels`. For line plots of the same data, see
    :func:`plot_detection_probabilities`.

    If a ``StabilizerCode`` is supplied and ``by_basis=True``, the detectors are split into one
    subplot per stabilizer basis. Without a code all detectors are shown in a single panel.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` and ``DETECTOR`` annotations.
        detection_samples: Boolean array of shape ``(shots, n_detectors)``.
        code: Optional ``StabilizerCode`` for basis grouping.
        qubit_names: Optional physical qubit names.
        by_basis: When ``True`` (default) and a code is given, split into one subplot per
            stabilizer basis.
        title: Optional figure title.

    Returns:
        Matplotlib figure.

    """
    detection_data = extract_detection_probabilities(
        circuit,
        detection_samples,
        code,
        qubit_names=qubit_names,
        by_basis=by_basis,
    )
    return plot_2d_detection_probability_panels(detection_data, title=title)


def _build_tile_visuals(
    code: StabilizerCode,
    tile_avg: dict[int, float],
    tile_to_phys: dict[int, str],
    tile_label: bool,
) -> tuple[dict[int, str], dict[int, str], Normalize]:
    """Build tile fill-color and label mappings for the heatmap given bulk detection event fractions.

    Args:
        code: The stabilizer code instance.
        tile_avg: Per-tile bulk-average detection event fractions keyed by ``id(tile)``.
        tile_to_phys: Mapping from tile (stabilizer) to physical ancilla qubit name measuring it.
        tile_label: Whether to generate labels with qubit name and detection event fraction for each tile.

    Returns:
        Tuple of ``(tile_fill_colors, tile_labels, norm)`` where *norm* is the
        ``Normalize`` instance used for color mapping.

    """
    cmap = colormaps["RdYlGn_r"]
    color_normalizer = Normalize(vmin=0.0, vmax=0.5)

    tile_fill_colors: dict[int, str] = {}
    tile_labels: dict[int, str] = {}
    for tile in code.tiles:
        if not tile.data_set:
            continue
        avg = tile_avg.get(id(tile), 0.0)
        rgba = cmap(color_normalizer(avg))
        tile_fill_colors[id(tile)] = f"#{int(rgba[0] * 255):02x}{int(rgba[1] * 255):02x}{int(rgba[2] * 255):02x}"
        if tile_label:
            phys_name = tile_to_phys.get(id(tile), "")
            avg_display = tile_avg.get(id(tile))
            tile_labels[id(tile)] = f"{phys_name} ({avg_display:.2f})" if avg_display is not None else phys_name

    return tile_fill_colors, tile_labels, color_normalizer


def plot_detection_heatmap(
    circuit: stim.Circuit,
    detection_samples: np.ndarray,
    code: StabilizerCode,
    *,
    qubit_names: Sequence[str] | None = None,
    show_tile_labels: bool = True,
    title: str | None = "Detection event fraction heatmap",
) -> Figure:
    """Plot the stabilizer code tiles colored by their mean bulk detection-event fraction.

    Each tile's fill color encodes the average detection event fraction over
    the bulk (interior) rounds of the QEC experiment.  The first and last
    detector rounds are excluded from the average when there are more than two rounds.

    For codes with overlapping tiles (e.g. X- and Z-type stabilizers sharing the same
    data qubits), each basis is drawn in a separate subplot.

    Uses :func:`~iqm.qecs.utils.visualize.plot_codes` to render tiles.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` and ``DETECTOR`` annotations.
        detection_samples: Boolean array of shape ``(shots, n_detectors)``.
        code: The ``StabilizerCode`` instance.
        qubit_names: Optional physical qubit names for tile mapping.  When
            ``None``, stim qubit indices are used.
        show_tile_labels: When ``True`` (default) show qubit name and average
            detection event fraction on each tile.
        title: Optional figure title.  Defaults to
            ``"Detection event fraction heatmap"``.

    Returns:
        Matplotlib figure showing tile-level detection heatmap.

    Raises:
        ValueError: If ``code`` is ``None``.

    """
    if code is None:
        raise ValueError("A StabilizerCode must be provided for the detection heatmap.")

    det_prob = compute_detection_probabilities(circuit, detection_samples)

    if qubit_names is not None:
        det_prob = det_prob.assign_coords(qubit=[qubit_names[int(i)] for i in det_prob.qubit.values])

    qubit_to_tile = get_qubit_to_tile_map(circuit, code, qubit_names=qubit_names)
    tile_to_phys: dict[int, str] = {id(tile): qname for qname, tile in qubit_to_tile.items()}

    qubit_avg = get_detector_bulk_average(det_prob)
    tile_avg = {id(tile): qubit_avg[qname] for qname, tile in qubit_to_tile.items() if qname in qubit_avg}
    tile_fill_colors, tile_labels, norm = _build_tile_visuals(code, tile_avg, tile_to_phys, show_tile_labels)

    # Determine panel layout: split by basis only for codes with overlapping tiles
    has_overlapping = code_has_overlapping_tiles(code)
    bases: list[str] = sorted(b for b in {t.basis for t in code.tiles} if b is not None)
    use_multi_panel = has_overlapping and len(bases) > 1
    bases_to_plot: list[str | None] = list(bases) if use_multi_panel else [None]

    # Compute code spatial extent to size figures proportionally
    all_points = code.used_set
    min_c, max_c = min_max_complex(all_points, default=0)
    margin = 1.0
    min_c -= margin + margin * 1j
    max_c += margin + margin * 1j
    code_w = max_c.real - min_c.real
    code_h = max(max_c.imag - min_c.imag, 0.1)
    aspect = code_w / code_h
    # Extra vertical space for suptitle and colorbar
    colorbar_extra = 1.5

    if use_multi_panel:
        n_panels = len(bases_to_plot)
        panel_w = max(5.0, 4.0 * aspect)
        panel_h = panel_w / max(aspect, 0.3)

        fig, axes_arr = plt.subplots(
            1,
            n_panels,
            figsize=(panel_w * n_panels + 0.5 * (n_panels - 1), panel_h + colorbar_extra),
            squeeze=False,
        )
        axes_list = list(axes_arr.flatten())

        for ax, basis_filter in zip(axes_list, bases_to_plot, strict=True):
            panel_title = f"{basis_filter}-type stabilizers" if basis_filter is not None else None

            def basis_pred(t: Tile, _b: str | None = basis_filter) -> bool:
                return _b is None or t.basis == _b

            plot_codes(
                [code],
                title=panel_title,
                show_observable=False,
                tile_fill_colors=tile_fill_colors,
                tile_labels=tile_labels,
                tile_filter=basis_pred,
                ax=ax,
            )
            ax.axis("off")

        colorbar_ax: plt.Axes | list[plt.Axes] = axes_list
    else:
        base_w = 7.0
        fig_w = base_w
        fig_h = base_w / max(aspect, 0.3) + colorbar_extra
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        plot_codes(
            [code],
            show_observable=False,
            tile_fill_colors=tile_fill_colors,
            tile_labels=tile_labels,
            ax=ax,
        )
        ax.axis("off")
        colorbar_ax = ax

    if title is not None:
        fig.suptitle(title)
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.96))

    sm = plt.cm.ScalarMappable(cmap=colormaps["RdYlGn_r"], norm=norm)
    sm.set_array([])
    fig.colorbar(
        sm,
        ax=colorbar_ax,
        label="Detection event fraction",
        orientation="horizontal",
        fraction=0.05,
        pad=0.08,
        shrink=0.6,
    )

    return fig


def plot_detector_correlations(  # noqa: PLR0915 PLR0913
    circuit: stim.Circuit,
    corr_mat: np.ndarray,
    node_ordering: Literal["space-first", "time-first"] = "time-first",
    qubit_names: dict[int, str] | None = None,
    exclude_terminal_cycles: bool = True,
    exclude_indices: list[int] | None = None,
    major_ticks_cutoff: int = 40,
    minor_ticks_cutoff: int = 400,
    title: str | None = None,
) -> Figure:
    """Plot the correlation matrix of detector event correlations. NaN values are drawn in black.

    Detector structure (rounds, ancilla ordering) is derived from the circuit's detector
    coordinates.

    In **space-first** ordering the outer axis groups detectors by QEC round; in
    **time-first** ordering they are grouped by ancilla qubit across rounds.

    Args:
        circuit: Stim circuit with detectors. The third index of the detector coordinate should
            be time (e.g. DETECTOR(8, 1, 0) rec[-1]).
        corr_mat: Correlation matrix in the stim detector order (space-first),
            of shape ``(n_detectors, n_detectors)``.
        node_ordering: ``'time-first'`` (default) groups by ancilla; ``'space-first'``
            groups by QEC round.
        qubit_names: Optional mapping from stim qubit index to physical qubit name used
            for axis labels in time-first mode.
        exclude_terminal_cycles: When ``True`` (default) strip the first and last round
            from the matrix before plotting.
        exclude_indices: Indices in the outer dimension of the chosen ordering to exclude.
        major_ticks_cutoff: Hide major-tick labels when the outer dimension exceeds this.
        minor_ticks_cutoff: Hide minor ticks when the total detector count exceeds this.
        title: Optional figure title. Defaults to a title derived from ``node_ordering``.

    Returns:
        Matplotlib figure with the detector event correlation matrix.

    Raises:
        ValueError: If ``node_ordering`` is neither ``"space-first"`` nor ``"time-first"``.

    """
    if node_ordering not in ("space-first", "time-first"):
        raise ValueError("node_ordering must be 'space-first' or 'time-first'.")

    det_coords = circuit.get_detector_coordinates()
    qubit_coords = circuit.get_final_qubit_coordinates()
    coords_2d_to_qubit: dict[tuple[float, float], int] = {(c[0], c[1]): qi for qi, c in qubit_coords.items()}

    # Group detector indices by t-coordinate, preserving circuit order within each round.
    rounds_by_t: dict[float, list[int]] = defaultdict(list)
    for det_idx in range(circuit.num_detectors):
        coords = det_coords.get(det_idx, [0.0, 0.0, 0.0])
        t = coords[2] if len(coords) > 2 else 0.0
        rounds_by_t[t].append(det_idx)

    sorted_times = sorted(rounds_by_t.keys())

    if exclude_terminal_cycles and len(sorted_times) > 2:
        active_times = sorted_times[1:-1]
        n_skip = len(rounds_by_t[sorted_times[0]])
        corr_mat = corr_mat[n_skip:-n_skip, n_skip:-n_skip]
    else:
        active_times = sorted_times
        n_skip = 0

    active_rounds_local = [[d - n_skip for d in rounds_by_t[t]] for t in active_times]

    # Group local indices by spatial position (x, y) for time-first ordering.
    xy_groups: dict[tuple[float, float], list[int]] = defaultdict(list)
    for round_dets in active_rounds_local:
        for local_idx in round_dets:
            coords = det_coords.get(local_idx + n_skip, [0.0, 0.0, 0.0])
            xy_groups[(coords[0], coords[1])].append(local_idx)

    # Canonical ancilla order: first appearance in circuit (space-first) order.
    sorted_xys = sorted(xy_groups.keys(), key=lambda xy: xy_groups[xy][0])

    ancilla_labels: list[str] = []
    for xy in sorted_xys:
        qb_idx = coords_2d_to_qubit.get(xy)
        if qubit_names is not None and qb_idx is not None and qb_idx in qubit_names:
            ancilla_labels.append(qubit_names[qb_idx])
        elif qb_idx is not None:
            ancilla_labels.append(str(qb_idx))
        else:
            ancilla_labels.append(f"({xy[0]:.0f},{xy[1]:.0f})")

    if node_ordering == "time-first":
        perm = np.concatenate([xy_groups[xy] for xy in sorted_xys])
        corr_mat = corr_mat[np.ix_(perm, perm)]
        node_deltas = np.array([len(xy_groups[xy]) for xy in sorted_xys], dtype=int)
        outer_labels = ancilla_labels
        axis_label = "Ancilla qubit"
    else:
        node_deltas = np.array([len(r) for r in active_rounds_local], dtype=int)
        round_start = 1 if (exclude_terminal_cycles and len(sorted_times) > 2) else 0
        outer_labels = [str(i + round_start) for i in range(len(active_rounds_local))]
        axis_label = "QEC cycle"

    node_offsets = np.cumsum(np.r_[0, node_deltas])

    if exclude_indices is not None:
        mask = np.ones(len(node_deltas), dtype=bool)
        mask[exclude_indices] = False
        kept = np.where(mask)[0]
        indices = np.concatenate([np.arange(node_offsets[i], node_offsets[i] + node_deltas[i]) for i in kept])
        corr_mat = corr_mat[np.ix_(indices, indices)]
        node_deltas = node_deltas[kept]
        outer_labels = [outer_labels[i] for i in kept]
        node_offsets = np.cumsum(np.r_[0, node_deltas])

    num_detectors = corr_mat.shape[0]

    fig, ax = plt.subplots(figsize=(16, 7))
    cmap = colormaps.get_cmap("coolwarm")
    cmap.set_bad(color="black")

    pos = ax.imshow(
        corr_mat,
        extent=(0, num_detectors, 0, num_detectors),
        origin="lower",
        cmap=cmap,
        norm=colors.CenteredNorm(vcenter=0.0),
    )

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.2)
    fig.colorbar(pos, cax=cax)

    ax.set_xticks(np.arange(0, num_detectors), minor=True)
    ax.set_xticks(node_offsets[:-1], labels=[])
    ax.set_yticks(np.arange(0, num_detectors), minor=True)
    ax.set_yticks(node_offsets[:-1], labels=[])

    if num_detectors > minor_ticks_cutoff:
        ax.minorticks_off()

    if len(outer_labels) < major_ticks_cutoff:
        tick_label_pos = node_offsets[:-1] + node_deltas // 2

        secx = ax.secondary_xaxis("bottom")
        secy = ax.secondary_yaxis("left")

        secx.spines["bottom"].set_visible(False)
        secy.spines["left"].set_visible(False)

        secx.tick_params(length=0, pad=5)
        secy.tick_params(length=0, pad=10)

        secx.set_xticks(tick_label_pos)
        secx.set_xticklabels(
            outer_labels,
            ha="center",
            minor=False,
            fontsize="x-small",
        )

        secy.set_yticks(tick_label_pos)
        secy.set_yticklabels(
            outer_labels,
            ha="center",
            minor=False,
            fontsize="x-small",
            rotation=90,
        )

    ax.set_xlabel(axis_label, labelpad=10)
    ax.set_ylabel(axis_label, labelpad=10)

    ax.set_xlim(0, num_detectors)
    ax.set_ylim(0, num_detectors)

    ax.grid(which="major", alpha=0.3)

    fig.suptitle(title if title is not None else f"Correlation matrix $p_{{ij}}$ ({node_ordering} ordering)")

    return fig


def plot_detector_autocorrelations(
    autocorrelations: Mapping[int, SupportsFloat],
    start_tau: int | None = None,
    end_tau: int | None = None,
    title: str | None = None,
) -> Figure:
    """Plot the averaged detector autocorrelations over QEC cycle gaps.

    Also calculates and plots an exponential decay fit, a linear regression over the logarithm of the provided
    autocorrelations. If start_tau and/or end_tau are provided then only the data points within the slice
    [start_tau:end_tau] are plotted and fitted.

    Args:
        autocorrelations: Dictionary of (int, float) pairs whose keys represent QEC cycle gaps and whose
            values represent corresponding autocorrelation values.
        start_tau: First QEC cycle gap to plot and fit. For example,
            ``start_tau = 3`` causes the plot and fit to only consider autocorrelation values for a cycle gap >= 3.
        end_tau: End of the QEC cycle gaps to plot and fit. For example,
            ``end_tau = 10`` causes the plot and fit to only consider autocorrelation values for a cycle gap < 10.
        title: Optional figure title. Defaults to "Space-averaged autocorrelations over cycle gaps".

    Returns:
        A matplotlib figure with the autocorrelations and their exponential decay fit plotted. The y-axis is
        logscale.

    """
    tau_values = sorted(autocorrelations.keys())
    tau_values = [
        tau for tau in tau_values if (start_tau is None or tau >= start_tau) and (end_tau is None or tau < end_tau)
    ]
    autocorr_values = [float(autocorrelations[tau]) for tau in tau_values]
    sliced_autocorrelations = {tau: autocorrelations[tau] for tau in tau_values}
    exp_decay_fitted_values, _, _ = loglinear_regression(sliced_autocorrelations)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(tau_values, autocorr_values, marker="o", color="green", linestyle="none")
    ax.plot(tau_values, exp_decay_fitted_values, linewidth=1, color="green")
    ax.set_yscale("log")
    ax.set_xlabel(r"QEC cycle gap, $\tau$")
    ax.set_ylabel(r"Autocorrelation, $C(\tau)$")
    ax.grid(True, which="both", alpha=0.3)

    fig.suptitle(title if title is not None else "Space-averaged autocorrelations over cycle gaps")

    return fig
