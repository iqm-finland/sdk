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

"""Utilities for surface code layouts in exa."""

from collections.abc import Callable
import logging
from typing import Literal

import numpy as np

from exa.common.qcm_data import ChipTopology
from exa.core import ComponentGrouping
from exa.core.util import natural_keys
from exa.core.util.topology import get_chip_graph_matcher, validate_components
from iqm.qecs.parameters import StabilizerCodeOptions
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.framework import (
    SurfaceExperimentType,
    SurfaceStabilizerType,
)
from iqm.qecs.utils.layout import convert_layout, exact_max_k_cover_bruteforce

logger = logging.getLogger(__name__)


def get_all_layouts(
    distance: int,
    chip_topology: ChipTopology,
    initial_state: Literal["0", "1", "+", "-"] = "0",
    stabilizer_type: str | SurfaceStabilizerType = SurfaceStabilizerType.CSS,
    experiment: str | SurfaceExperimentType | None = SurfaceExperimentType.MEMORY,
) -> list[dict[str, str]]:
    """Get all possible layouts for a given distance, chip topology and initial state.

    Layouts are the same for X and Z basis states, but could be different for Y basis states (not implemented yet).

    Args:
        distance: Surface code distance.
        chip_topology: Full chip topology.
        initial_state: Initial state of the logical qubit.
        stabilizer_type: Stabilizer type of the surface code.
        experiment: Type of experiment to get layouts for.

    Returns:
        List of all layouts.

    """
    framework = SurfaceFramework(
        distance=distance,
        initial_state=initial_state,
        stabilizer_type=stabilizer_type,
        experiment=experiment,
    )
    framework_connection_graph, _ = framework.get_connection_graph()

    matcher = get_chip_graph_matcher(framework_connection_graph, chip_topology)

    return list(matcher.subgraph_isomorphisms_iter())


def memory_equivalent_filter_func(distance: int) -> Callable:
    """Keep layout for memory if the index of the first ancilla is lower than last ancilla.

    Filters out identical layouts for memory with X or Z basis initial logical state. For stability experiments and
    more complicated experiments, these are no longer identical.

    Args:
        distance: Surface code distance.

    Returns:
        Filter function taking a layout map from physical qubit name to framework qubit label (``A_<i>`` or
        ``D_<i>``).

    """

    def filter_func(layout_map: dict[str, str]) -> bool:
        last_ancilla = f"A_{distance**2 - 2}"
        rev_layout_map = dict(zip(layout_map.values(), layout_map.keys()))
        return natural_keys(rev_layout_map[last_ancilla]) > natural_keys(rev_layout_map["A_0"])

    return filter_func


def same_components_equivalent_filter_func(distance: int) -> Callable:
    """Keep layout if the lowest corner data qubit corresponds to the lowest physical index.

    This removes 3 layouts with the same components, but rotated by 90, 180 and 270 degrees. For even distances those
    are equivalent.

    Args:
        distance: Surface code distance.

    Returns:
        Filter function taking a layout map from physical qubit name to framework qubit label (``A_<i>`` or
        ``D_<i>``).

    """

    def filter_func(layout_map: dict[str, str]) -> bool:
        corner_data = [
            "D_0",
            f"D_{distance - 1}",
            f"D_{distance**2 - distance}",
            f"D_{distance**2 - 1}",
        ]
        rev_layout_map = dict(zip(layout_map.values(), layout_map.keys()))
        physical_data_corners = [rev_layout_map[data] for data in corner_data]

        return physical_data_corners[0] == sorted(physical_data_corners, key=natural_keys)[0]

    return filter_func


def layout_options_filter_func(qubit_a_0: str | None, qubit_d_0: str | None, qubit_d_1: str | None) -> Callable:
    """Filter function to select user defined map.

    Args:
        qubit_a_0: Physical qubit name corresponds to framework index label A_0.
        qubit_d_0: Physical qubit name corresponds to framework index label D_0.
        qubit_d_1: Physical qubit name corresponds to framework index label D_1.

    Returns:
        Filter function taking a layout map from physical qubit name to framework qubit label (``A_<i>`` or
        ``D_<i>``).

    """

    def filter_func(layout_map: dict[str, str]) -> bool:
        if qubit_a_0 is not None and layout_map.get(qubit_a_0) != "A_0":
            return False
        if qubit_d_0 is not None and layout_map.get(qubit_d_0) != "D_0":
            return False
        return not (qubit_d_1 is not None and layout_map.get(qubit_d_1) != "D_1")

    return filter_func


def find_maximum_cover_layouts(distance: int, layouts: list[dict[str, str]], k: int) -> list[list[str]]:
    """Find up to k surface code layouts of given distance which best cover the chip.

    Args:
        distance: Code distance.
        layouts: List of all layout mappings from physical qubits to their roles.
        k: Maximum number of chosen layouts.

    Returns:
        Chosen layouts as lists of components.

    """
    if len(layouts) <= k:
        return [convert_layout(layout) for layout in layouts]

    filter_func = same_components_equivalent_filter_func(distance)
    filtered_layouts = list(filter(filter_func, layouts))
    if len(filtered_layouts) <= k:
        return [convert_layout(layout) for layout in filtered_layouts]

    all_component_subsets = [set(layout.keys()) for layout in filtered_layouts]
    indices, total_components = exact_max_k_cover_bruteforce(all_component_subsets, k)
    logger.debug(f"Total cover: {total_components}.")
    return [convert_layout(filtered_layouts[idx]) for idx in indices]


def find_highest_overlap_layout(components: list[str], layouts: list[dict[str, str]]) -> list[str]:
    """Find the best layout from list of layout by maximizing the overlap with input components.

    Args:
        components: List of qubit names.
        layouts: List of layout maps from physical qubit name to framework qubit label.

    Returns:
        List of sorted qubit names.

    """
    max_overlap = -np.inf
    best_index = 0
    for idx, layout in enumerate(layouts):
        overlap_length = len(set(components).intersection(layout.keys()))
        if overlap_length > max_overlap:
            max_overlap = overlap_length
            best_index = idx

    return convert_layout(layouts[best_index])


def process_surface_code_layout(
    components: list[str], chip_topology: ChipTopology, options: StabilizerCodeOptions
) -> tuple[ComponentGrouping, list[str] | dict[str, list[str]]]:
    """Get the best layout from the chip topology.

    Tries to maximize the overlap between final layout and given components.

    Args:
        components: List of qubit names.
        chip_topology: Chip topology from the experiment.
        options: Exa experiment options.

    Returns:
        Component group and subscribe components.

    Raises:
        ValueError: If the chip has no layout for the code, or none is left after filtering by the ``qubit_index_*``
            options.

    """
    layouts = get_all_layouts(
        options.code_distance,
        chip_topology,
        options.initial_state,
        options.stabilizer_type,
        options.experiment_type,
    )
    filter_func = layout_options_filter_func(
        options.qubit_index_a_0,
        options.qubit_index_d_0,
        options.qubit_index_d_1,
    )
    filtered_layouts = list(filter(filter_func, layouts))

    if len(layouts) == 0:
        raise ValueError("No layout has been found. Chip is not compatible for the code. ")
    if len(filtered_layouts) == 0:
        raise ValueError("No layout was found after filtering, try another layout_filter option.")

    best_layout = find_highest_overlap_layout(components, filtered_layouts)

    return (
        ComponentGrouping([[tuple(best_layout)]]),
        options.subscribed_components or best_layout,
    )


def validate_surface_code_components(
    components: list[list[tuple[str, ...]]],
    chip_topology: ChipTopology,
    options: StabilizerCodeOptions,
) -> None:
    """Check whether the given components each correspond to a valid surface code layout.

    Args:
        components: Component groups to validate.
        chip_topology: Topology of the chip the components are placed on.
        options: Surface code configuration defining the expected layout.

    Raises:
        ValueError: If any component group is not a valid layout for the described surface code.

    """
    framework = SurfaceFramework(
        distance=options.code_distance,
        initial_state=options.initial_state,
        stabilizer_type=options.stabilizer_type,
        experiment=options.experiment_type,
    )
    framework_connection_graph, _ = framework.get_connection_graph()

    for matching in components:
        validate_components(matching, framework_connection_graph, chip_topology)
