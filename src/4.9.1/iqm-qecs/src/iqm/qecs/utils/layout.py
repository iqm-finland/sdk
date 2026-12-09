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

"""General tools to find layouts and colorings for codes and stabilizers."""

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import heapq
import itertools
import logging
from math import comb

import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher
import numpy as np
import stim

from exa.common.qcm_data import ChipTopology
from exa.core.util.topology import get_connectivity_graph, make_bitsets
from iqm.qecs.qpu import CircuitLayout
from iqm.station_control.client.qon import locus_to_locus_str

logger = logging.Logger(__name__)


class NoPlacementError(ValueError):
    """No physical qubit placement of a circuit honors the chip connectivity and the fixed components."""


def map_circuit_graph_to_chip_topology(
    circuit_connectivity_graph: nx.Graph,
    chip_topology: ChipTopology,
    fixed_components: Mapping[int, str] | None = None,
    limit_to_components: set[str] | None = None,
) -> CircuitLayout:
    """Find one physical qubit placement for `circuit_connectivity_graph`, honoring a partial pinning.

    The partial pinning of circuit qubits to physical components is honored by solving a subgraph monomorphism
    problem. Nodes of `circuit_connectivity_graph` present as keys in `fixed_components` are constrained to map onto
    their given physical qubit.

    Note: Only the first placement found is returned. Enumerating every placement, as
    :func:`~exa.core.util.topology.get_naive_morphisms` does, is prohibitively slow whenever the circuit
    graph fits the chip in many ways, such as a repetition code line on a lattice chip.

    Args:
        circuit_connectivity_graph: A graph that has a node per unique qubit in a quantum circuit and an edge
            between qubits for each operation in the quantum circuit that targets more than one qubit. An example
            is the graph returned by :func:`map_stim_circuit_onto_graph`. Its nodes must be the Stim qubit
            indices ``0`` to ``n - 1``.
        chip_topology: Topology of the chip.
        fixed_components: Partial mapping from Stim qubit index (a `circuit_connectivity_graph` node) to
            physical component name. Unmapped nodes are placed freely.
        limit_to_components: Only place the circuit on these components. If None, uses all components on the chip.

    Returns:
        A `CircuitLayout` mapping Stim qubit indices to physical components.

    Raises:
        NoPlacementError: If no placement honors both `fixed_components` and the chip connectivity.
        ValueError: If the circuit graph nodes are not the Stim indices ``0`` to ``n - 1``, or if `fixed_components`
            names a component unavailable for placement or a qubit the circuit does not use.

    """
    fixed_components = fixed_components or {}
    circuit_nodes = set(circuit_connectivity_graph.nodes)
    if circuit_nodes != set(range(len(circuit_nodes))):
        raise ValueError("Malformed circuit, make sure defined qubits run from 0 to n")

    chip_graph = get_connectivity_graph(chip_topology)

    if limit_to_components is not None:
        chip_graph.remove_nodes_from(set(chip_graph.nodes) - limit_to_components)

    unknown_pins = {node: component for node, component in fixed_components.items() if component not in chip_graph}
    if unknown_pins:
        raise ValueError(f"The fixed components {unknown_pins} are not available on the chip.")
    if unplaceable := set(fixed_components) - circuit_nodes:
        raise ValueError(f"The fixed components pin the qubits {unplaceable}, which the circuit does not use.")

    for node in chip_graph.nodes:
        chip_graph.nodes[node]["name"] = node

    circuit_connectivity_graph = circuit_connectivity_graph.copy()
    for node in circuit_connectivity_graph.nodes:
        circuit_connectivity_graph.nodes[node]["fixed"] = fixed_components.get(node)

    matcher = GraphMatcher(
        chip_graph,
        circuit_connectivity_graph,
        node_match=lambda chip_qb, circ_qb: circ_qb["fixed"] in (None, chip_qb["name"]),
    )
    mapping = next(matcher.subgraph_monomorphisms_iter(), None)
    if mapping is None:
        circuit_size = len(circuit_nodes)
        available_components = chip_graph.number_of_nodes()
        if circuit_size > available_components:
            reason = (
                f"The circuit requires {circuit_size} qubits, but only {available_components} computational "
                "components are available. Reduce the circuit size or use a chip with more components."
            )
        elif fixed_components:
            reason = (
                f"The circuit requires {circuit_size} qubits, but no placement honors the fixed components "
                f"{dict(fixed_components)} and the chip connectivity."
            )
        else:
            reason = (
                f"The circuit requires {circuit_size} qubits and {available_components} computational components "
                "are available, but the chip connectivity cannot accommodate the required couplings. "
                "Use a chip with connectivity that supports the circuit."
            )
        raise NoPlacementError(f"No physical qubit placement exists. {reason}")

    components_by_stim_index = {stim_index: component for component, stim_index in mapping.items()}
    component_names = [components_by_stim_index[stim_index] for stim_index in sorted(circuit_nodes)]

    return CircuitLayout.from_component_names(component_names)


def no_excluded_qubits_filter_func(excluded_qubits: set[str]) -> Callable:
    """Keep layout if it does not contain excluded qubits.

    Args:
        excluded_qubits: Set of excluded physical qubits.

    Returns:
        Filter function taking a layout map from physical qubit name to framework qubit label.

    """

    def filter_func(layout_map: dict[str, str]) -> bool:
        physical_qubits = set(layout_map.keys())
        return not physical_qubits & excluded_qubits

    return filter_func


def no_excluded_pairs_filter_func(excluded_pairs: list[tuple[str, str]]) -> Callable:
    """Keep layout if it does not contain excluded pairs.

    Args:
        excluded_pairs: Set of excluded physical qubit pairs.

    Returns:
        Filter function taking a layout map from physical qubit name to framework qubit label.

    """
    forbidden_map = defaultdict(set)
    for first_qubit, second_qubit in excluded_pairs:
        forbidden_map[first_qubit].add(second_qubit)
        forbidden_map[second_qubit].add(first_qubit)

    def filter_func(layout_map: dict[str, str]) -> bool:
        physical_qubits = set(layout_map.keys())

        for qubit in list(physical_qubits):
            partners = forbidden_map.get(qubit)
            if not partners:
                continue
            if physical_qubits & partners:
                return False
        return True

    return filter_func


def lazy_greedy_max_k_cover(all_subsets: list[set[str]], k: int) -> tuple[list[int], int]:
    """Solve the max-k-cover for sets with a "lazy" greedy algorithm.

    The algorithm guesses which subset would cover the most of the uncovered elements and selects that one until there
    are k selected subsets.

    Args:
        all_subsets: List of all the subsets.
        k: How many subsets to select.

    Returns:
        Indices of chosen subsets, how many items were covered.

    """
    bitsets = make_bitsets(all_subsets)
    n = len(bitsets)

    covered = 0
    chosen = []
    used = [False] * n

    heap = []
    for i, mask in enumerate(bitsets):
        est = mask.bit_count()
        heap.append((-est, i))
    heapq.heapify(heap)

    for _ in range(k):
        while heap:
            neg_est, i = heapq.heappop(heap)
            if used[i]:
                continue

            old_est = -neg_est
            real_gain = ((~covered) & bitsets[i]).bit_count()

            if real_gain == old_est:
                chosen.append(i)
                used[i] = True
                covered |= bitsets[i]
                break
            else:
                heapq.heappush(heap, (-real_gain, i))
        else:
            break

    return chosen, covered.bit_count()


def exact_max_k_cover_bruteforce(
    all_subsets: list[set[str]], k: int, max_combinations: int = 2_000_000
) -> tuple[list[int], int]:
    """Solve the max-k-cover for sets with an exact algorithm.

    The algorithm tries every combination of k subsets and keeps the one whose union is largest. If there are more
    than ``max_combinations`` combinations, it falls back to :func:`lazy_greedy_max_k_cover`.

    Args:
        all_subsets: List of all the subsets.
        k: How many subsets to select.
        max_combinations: If the possible number of combinations is higher than this, run greedy algorithm instead.

    Returns:
        Indices of chosen subsets, how many items were covered.

    """
    bitsets = make_bitsets(all_subsets)
    n = len(bitsets)
    c = comb(n, k) if k <= n else 0
    if c > max_combinations:
        logger.info("Too many combinations, running the greedy max-k-cover algorithm.")
        return lazy_greedy_max_k_cover(all_subsets, k)
    best_union = 0
    best_choice = None
    for combi in itertools.combinations(range(n), k):
        mask = 0
        for i in combi:
            mask |= bitsets[i]
        size = mask.bit_count()
        if size > best_union:
            best_union = size
            best_choice = combi
    return list(best_choice) if best_choice is not None else [], best_union


def convert_layout(layout: dict[str, str]) -> list[str]:
    """Convert dictionary layout to a list of sorted components.

    Ancilla qubits are given in order, followed by data qubits.

    Args:
        layout: Mapping from physical qubits to their roles.

    Returns:
        Physical qubits in order.

    """
    sorted_layout_tuples = sorted(layout.items(), key=lambda x: (x[1][0], int(x[1][2:])))
    return [item[0] for item in sorted_layout_tuples]


def map_stim_circuit_onto_graph(circuit: stim.Circuit) -> tuple[nx.Graph, dict[int, tuple[float, float]]]:
    """Extract the circuit connectivity requirements of a Stim circuit and map them onto a networkx Graph.

    Each qubit used in the circuit is represented as a node in the graph.
    The coordinates of the qubit introduced by QUBIT_COORDS are stored as a node attribute with fallback (0.0, 0.0).
    A gate between two qubits is represented as an edge between the two nodes representing those qubits.

    Args:
        circuit: Stim circuit to map.

    Returns:
        Graph with a node per qubit used in the circuit and an edge per two-qubit gate, and the mapping from
        qubit index to its first two coordinates.

    """
    circuit = circuit.without_noise()

    pos: dict[int, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
    for qubit, coords in circuit.get_final_qubit_coordinates().items():
        pos[qubit] = (coords[0], coords[1])

    qubits: set[int] = set()
    edges: set[tuple[int, int]] = set()

    def collect(block: stim.Circuit) -> None:
        """Gather qubits and two-qubit gate pairs, descending into REPEAT blocks."""
        for inst in block:
            if isinstance(inst, stim.CircuitRepeatBlock):
                collect(inst.body_copy())
                continue
            for target in inst.targets_copy():
                if target.is_qubit_target:
                    qubits.add(target.qubit_value)
            if stim.gate_data(inst.name).is_two_qubit_gate:
                for group in inst.target_groups():
                    if group[0].is_qubit_target and group[1].is_qubit_target:
                        edges.add((group[0].qubit_value, group[1].qubit_value))

    collect(circuit)

    graph: nx.Graph = nx.Graph()
    for qubit in sorted(qubits):
        graph.add_node(qubit, coords=pos[qubit])
    graph.add_edges_from(edges)

    return graph, pos


def get_physical_locus_from_stim_coords(
    group: Sequence[str], circuit: stim.Circuit | None, pos: dict[int, tuple[float, float]] | None = None
) -> str:
    """Make a locus string from a tuple of physical qubits and the coordinates of qubits used in the Stim circuit.

    The locus string always contains the first two qubits. If non-trivial coordinates are known, the third qubit is
    either the first defined qubit whose coordinates are not collinear with the line going through the first two,
    or, if all qubits lie on a line, just the third qubit. This ensures there is no symmetry of the stim Circuit which
    would transform one group of physical components into the other such that both component groups are labeled with
    the same locus string.

    If there are no coordinates, this task is not possible, so just take all the qubits as the locus string.

    Args:
        group: Physical qubits.
        circuit: Stim circuit with defined coordinates, not necessary if `pos` is given.
        pos: Mapping of qubit indices to their coordinates, coming from the stim Circuit. Not necessary if `circuit`
            is given.

    Returns: Locus string used to label data variables and noisy circuits.

    """
    num_qubits = len(group)

    if pos is None:
        _, pos = map_stim_circuit_onto_graph(circuit)
    x0, y0 = pos[0]
    x1, y1 = pos[1]
    reversed_coords = False

    if x1 == x0:
        x0, x1, y0, y1 = y0, y1, x0, x1
        reversed_coords = True

    if x1 == x0:
        # no valid coordinates, so make the locus string all qubits
        return locus_to_locus_str(group)

    m = (y1 - y0) / (x1 - x0)

    third_qubit = None
    for qb in range(2, num_qubits):
        if reversed_coords:
            x, y = pos[qb][1], pos[qb][0]
        else:
            x, y = pos[qb]

        if not np.isclose(y - y0, m * (x - x0)):
            third_qubit = group[qb]
            break

    if third_qubit is None:
        third_qubit = group[2]

    return locus_to_locus_str((group[0], group[1], third_qubit))
