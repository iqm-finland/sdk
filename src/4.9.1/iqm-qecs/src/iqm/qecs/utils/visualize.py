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
#
# Portions of this file are adapted from stimflow (``stimflow/_viz/_viz_patch_svg.py``,
# https://github.com/quantumlib/Stim) by Craig Gidney, Copyright Google LLC, licensed under the Apache License,
# Version 2.0. Modified by IQM Quantum Computers: ported from SVG to matplotlib, with
# custom tile colors, tile labels and tile filtering added.

"""Plotting utilities for stabilizer codes."""

from collections import defaultdict
from collections.abc import Callable, Iterable
import math
from typing import cast

from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Patch, Polygon, Wedge
import matplotlib.pyplot as plt

from iqm.qecs import core
from iqm.qecs.core import PauliMap, min_max_complex

BASE_COLORS = {"X": "#FF8080", "Z": "#8080FF", "Y": "#80FF80", None: "gray"}
BASE_COLORS_DARK = {"X": "#B01010", "Z": "#1010B0", "Y": "#10B010", None: "black"}
FLAG_COLORS = {"g": "#A8D6B4", "r": "#ECBAB7", "b": "#A7C1F4", None: "gray"}


def draw_tile(
    tile: core.Tile,
    ax: plt.Axes,
    fill_color: str = "lightgray",
    opacity: float = 1.0,
    contract_towards: complex | None = None,
) -> Patch | None:
    """Draws a tile. Depending on the number of data qubits in the tile support different drawing methods are used:
    - 0: No tile is drawn.
    - 1: A circle around the data qubit is drawn.
    - 2: A half circle facing the measure qubit (hint point) is drawn.
    - 3+: A polygon is drawn.

    Args:
        tile (core.Tile): the tile to draw.
        ax: The matplotlib axes to draw the tile on.
        fill_color: Which color to use for the fill.
        opacity: Opacity of the tile.
        contract_towards: For tiles with 3+ points, contract the polygon towards this point (in data coordinates)
            and drop its outline. Allows one to make overlaying tiles visible in a multi-stabilizer per patch scenario.

    Returns:
        The matplotlib patch representing the tile, or None if no tile is drawn.

    """
    if not tile.data_set:
        return None

    hint_point = tile.measure_qubit
    if hint_point is None or any(abs(q - hint_point) < 1e-4 for q in tile.data_set):
        hint_point = sum(tile.data_set) / len(tile.data_set)

    points = sorted(
        tile.data_set,
        key=lambda p: math.atan2(p.imag - hint_point.imag, p.real - hint_point.real),
    )

    if len(points) == 1:
        q = points[0]
        patch = Circle(
            (q.real, q.imag), radius=0.1, facecolor=fill_color, edgecolor="black", linewidth=0.5, alpha=opacity
        )
        ax.add_patch(patch)
        return patch

    if len(points) == 2:
        a, b = points[0], points[1]

        # Swap so arc faces the hint_point
        da = a - hint_point
        db = b - hint_point
        angle = math.atan2(da.imag, da.real) - math.atan2(db.imag, db.real)
        angle %= math.pi * 2

        if angle >= math.pi:
            a, b = b, a

        mid = complex((a.real + b.real) / 2, (a.imag + b.imag) / 2)
        r = abs(b - a) / 2

        # angles from mid to each endpoint
        theta_a = math.degrees(math.atan2(a.imag - mid.imag, a.real - mid.real))
        theta_b = math.degrees(math.atan2(b.imag - mid.imag, b.real - mid.real))

        wedge: Patch = Wedge(
            center=(mid.real, mid.imag),
            r=r,
            theta1=theta_a,
            theta2=theta_b,
            facecolor=fill_color,
            edgecolor="black",
            linewidth=0.5,
            alpha=opacity,
        )

        ax.add_patch(wedge)
        return wedge

    # 3+ points: polygon, optionally contracted
    if contract_towards is not None:
        c = 0.8
        points = [p * c + (1 - c) * contract_towards for p in points]

    vertices = [(p.real, p.imag) for p in points]
    polygon: Patch = Polygon(
        vertices,
        closed=True,
        facecolor=fill_color,
        edgecolor="black" if contract_towards is None else "none",
        linewidth=0.5,
        alpha=opacity,
    )

    ax.add_patch(polygon)
    return polygon


def _tile_data_span(tile: core.Tile) -> tuple[float, str]:
    """Sort key ordering tiles by data qubit extent, ties broken by bases."""
    min_c, max_c = min_max_complex(tile.data_set, default=0)
    return max_c.real - min_c.real + max_c.imag - min_c.imag, tile.bases


def _draw_patch(  # noqa: PLR0912, PLR0913
    patch: core.StabilizerCode,
    ax: plt.Axes,
    show_data_qubits: bool = True,
    show_measure_qubits: bool = True,
    show_observable: bool = True,
    use_tile_flag_color: bool = False,
    qubit_radius: float = 0.1,
    tile_fill_colors: dict[int, str] | None = None,
    tile_labels: dict[int, str] | None = None,
    tile_label_offset: tuple[float, float] = (0.0, 0.20),
    tile_label_fontsize: float = 6,
    tile_filter: Callable[[core.Tile], bool] | None = None,
) -> None:
    """Plot a stabilizer code.

    Args:
        patch: A stabilizer code to draw.
        ax: The matplotlib axis to which the patch should be added to.
        show_data_qubits: Plot data qubits as black circles.
        show_measure_qubits: Plot measurement qubits as white circles with black edges.
        show_observable: Highlight qubits which are part of the observable.
        use_tile_flag_color: Use additional metadata stored in tile flags to select tile color.
            The flag should have the format ``color=x``.
        qubit_radius: Radius of the qubit markers in data coordinates. Observable rings are 1.5 times larger.
        tile_fill_colors: Optional mapping from ``id(tile)`` to a fill color string.
            When provided these colors take priority over basis / flag colors.
        tile_labels: Optional mapping from ``id(tile)`` to a text label to render
            near the tile's measure qubit.
        tile_label_offset: ``(dx, dy)`` offset in data coordinates from the measure qubit
            position for the label text.
        tile_label_fontsize: Font size for tile labels.
        tile_filter: Optional predicate; when provided only tiles for which
            ``tile_filter(tile)`` returns ``True`` are drawn.  Data and measure
            qubits are always drawn for the full code.

    Returns:
        None

    """
    all_tiles = sorted(patch.tiles, key=_tile_data_span, reverse=True)
    sorted_tiles = [t for t in all_tiles if tile_filter is None or tile_filter(t)]
    d2tiles = defaultdict(list)

    for tile in sorted_tiles:
        for d in tile.data_set:
            d2tiles[d].append(tile)

    def contraction_point(tile: core.Tile) -> complex | None:
        """Check if tile is contained in another tile and return its center of gravity.

        Used to make tiles visible, by slightly contracting them, when two or more tiles have
        the same data qubit support but measure different stabilizers.
        """
        if len(tile.data_set) <= 2:
            return None
        for d in tile.data_set:
            for other_tile in d2tiles[d]:
                if other_tile is not tile and (
                    tile.data_set < other_tile.data_set
                    or (tile.data_set == other_tile.data_set and tile.bases < other_tile.bases)
                ):
                    return sum(other_tile.data_set) / len(other_tile.data_set)
        return None

    # Draw tiles
    for tile in sorted_tiles:
        # Priority: tile_fill_colors > flag color > basis color
        custom_color = tile_fill_colors.get(id(tile)) if tile_fill_colors else None
        if custom_color is not None:
            color = custom_color
        elif use_tile_flag_color:
            flag_dict = dict(f.split("=", 1) for f in tile.flags if "=" in f)
            color = FLAG_COLORS.get(flag_dict.get("color"), "")
            if not color:
                color = BASE_COLORS.get(tile.basis, "lightgray")
        else:
            color = BASE_COLORS.get(tile.basis, "lightgray")

        tile_patch = draw_tile(tile, ax, fill_color=color, contract_towards=contraction_point(tile))

        # Mixed-basis tiles without a custom color get per-qubit basis glows clipped to the tile shape
        if tile_patch is None or custom_color is not None or len(set(tile.bases)) == 1:
            continue
        for q, basis in zip(tile.data_qubits, tile.bases, strict=False):
            if q is None:
                continue
            glow = Circle((q.real, q.imag), radius=0.6, facecolor=BASE_COLORS[basis], edgecolor="none", zorder=1)
            glow.set_clip_path(tile_patch)
            ax.add_patch(glow)
        tile_patch.set_facecolor("none")
        tile_patch.set_zorder(2)

    if show_data_qubits:
        ax.add_collection(
            PatchCollection(
                [Circle((q.real, q.imag), qubit_radius) for q in patch.data_set],
                facecolor="black",
                edgecolor="none",
                zorder=3,
            )
        )

    if show_measure_qubits:
        ax.add_collection(
            PatchCollection(
                [Circle((q.real, q.imag), qubit_radius) for q in patch.measure_set],
                facecolor="white",
                edgecolor="black",
                linewidth=1,
                zorder=3,
            )
        )

    # Draw logical observables: rings around qubits in support, colored by Pauli basis
    if show_observable:
        rings = [
            (q, basis)
            for logical in patch.logicals
            for obs in ([logical] if isinstance(logical, PauliMap) else logical)
            for q, basis in obs.items()
        ]
        ax.add_collection(
            PatchCollection(
                [Circle((q.real, q.imag), 1.5 * qubit_radius) for q, _ in rings],
                facecolor="none",
                edgecolor=[BASE_COLORS_DARK.get(basis, "orange") for _, basis in rings],
                linewidth=2,
                zorder=5,
            )
        )

    # Draw tile labels
    if tile_labels:
        dx, dy = tile_label_offset
        for tile in sorted_tiles:
            if tile.measure_qubit is None:
                continue
            label = tile_labels.get(id(tile))
            if label is None:
                continue
            ax.text(
                tile.measure_qubit.real + dx,
                tile.measure_qubit.imag + dy,
                label,
                ha="center",
                va="bottom",
                fontsize=tile_label_fontsize,
                fontweight="bold",
            )


def plot_codes(  # noqa: PLR0913
    codes: Iterable[core.StabilizerCode],
    *,
    title: str | None = None,
    show_data_qubits: bool = True,
    show_measure_qubits: bool = True,
    show_observable: bool = True,
    use_tile_flag_color: bool = False,
    qubit_radius: float = 0.1,
    tile_fill_colors: dict[int, str] | None = None,
    tile_labels: dict[int, str] | None = None,
    tile_label_offset: tuple[float, float] = (0.0, 0.20),
    tile_label_fontsize: float = 6,
    tile_filter: Callable[[core.Tile], bool] | None = None,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot a list of stabilizer codes.

    Args:
        codes: List of stabilizer codes to plot.
        title: Title of the plot.
        show_data_qubits: Plot data qubits as black circles.
        show_measure_qubits: Plot measurement qubits as white circles with black edges.
        show_observable: Highlight qubits which are part of the observable.
        use_tile_flag_color: Use additional metadata stored in tile flags to select tile color.
            The flag should have the format ``color=x``.
        qubit_radius: Radius of the qubit markers in data coordinates. Observable rings are 1.5 times larger.
        tile_fill_colors: Optional mapping from ``id(tile)`` to a fill color string.
            When provided these colors take priority over basis / flag colors.
        tile_labels: Optional mapping from ``id(tile)`` to a text label to render
            near the tile's measure qubit.
        tile_label_offset: ``(dx, dy)`` offset in data coordinates from the measure qubit
            position for the label text.
        tile_label_fontsize: Font size for tile labels.
        tile_filter: Optional predicate; when provided only tiles for which
            ``tile_filter(tile)`` returns ``True`` are drawn.
        ax: Optional pre-existing axes to draw on.  When ``None`` a new figure
            and axes are created.

    Returns:
        Tuple of the matplotlib figure and axes objects containing the plot.

    """
    patches = tuple(codes)
    all_points = {q for patch in patches for q in patch.used_set}
    min_c, max_c = min_max_complex(all_points, default=0)
    min_c -= 1 + 1j
    max_c += 1 + 1j

    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = cast(plt.Figure, ax.figure)

    # draw each code independently
    for patch in patches:
        _draw_patch(
            patch,
            ax,
            show_data_qubits,
            show_measure_qubits,
            show_observable,
            use_tile_flag_color,
            qubit_radius,
            tile_fill_colors=tile_fill_colors,
            tile_labels=tile_labels,
            tile_label_offset=tile_label_offset,
            tile_label_fontsize=tile_label_fontsize,
            tile_filter=tile_filter,
        )

    if title is not None:
        ax.set_title(title)
    ax.set_ylim(min_c.imag, max_c.imag)
    ax.set_xlim(min_c.real, max_c.real)
    ax.set_aspect("equal")

    return fig, ax
