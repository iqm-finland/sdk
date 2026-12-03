# Copyright (c) 2024 IQM Quantum Computers Oyj
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without modification, are permitted (subject to the
# limitations in the disclaimer below) provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this list of conditions and the following
#   disclaimer.
# * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following
#   disclaimer in the documentation and/or other materials provided with the distribution.
# * Neither the name of IQM Quantum Computers Oyj nor the names of its contributors may be used to endorse or promote
#   products derived from this software without specific prior written permission.
#
# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY THIS LICENSE. THIS SOFTWARE IS PROVIDED BY
# THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
# THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

"""Module containing the :func:`two_color_mapper` function, which creates the initial mapping.

The created :class:`~iqm.qaoa.transpiler.routing.Mapping` is based on the edge coloring of the graph created by
the :func:`~iqm.qaoa.transpiler.sparse.edge_coloring.find_edge_coloring` function.
"""

from __future__ import annotations

from collections.abc import Iterator
import itertools
from typing import cast

from dimod import BinaryQuadraticModel, to_networkx_graph
from iqm.applications.graph_utils import residual_degree
from iqm.qaoa.transpiler.quantum_hardware import QPU, HardEdge, HardQubit, LogEdge, LogQubit
from iqm.qaoa.transpiler.routing import Mapping
import networkx as nx
import numpy as np


def _cannot_be_monomorphic(host: nx.Graph, pattern: nx.Graph) -> bool:
    """Cheap necessary conditions for a subgraph monomorphism from ``pattern`` into ``host``.

    Returns ``True`` only if a monomorphism provably cannot exist, so it can be used to skip expensive VF2 searches
    without changing results. A monomorphism maps each pattern node to a distinct host node of at least the same degree,
    hence the sorted degree sequence of ``pattern`` must be dominated element-wise by that of ``host``.

    Args:
        host: The graph to embed into.
        pattern: The graph to be embedded.

    Returns:
        ``True`` if ``pattern`` certainly cannot be embedded in ``host``, ``False`` if it might be.

    """
    if pattern.number_of_nodes() > host.number_of_nodes() or pattern.number_of_edges() > host.number_of_edges():
        return True
    host_degrees = sorted((d for _, d in host.degree), reverse=True)
    pattern_degrees = sorted((d for _, d in pattern.degree), reverse=True)
    return any(p > h for p, h in zip(pattern_degrees, host_degrees, strict=False))


def _decompose_into_chains_and_loops(
    problem_bqm: BinaryQuadraticModel, color_sets: tuple[set[LogEdge], set[LogEdge]]
) -> tuple[list[list[LogQubit]], list[list[LogQubit]]]:
    r"""Decomposes a subgraph of the problem graph into chains and loops.

    This function calls ``find_edge_coloring``. Then, it takes a subgraph of the problem graph defined by the two
    biggest colors (by the number of edges) and decomposes this subgraph into ``loops`` and ``chains`` which is always
    possible.

    Args:
        problem_bqm: The problem defined as :class:`~dimod.BinaryQuadraticModel`. The problem graph is obtained
            from this variable.
        color_sets: The two sets of edges (of the problem graph) colored by two selected colors. This is necessary for
            the initial placement of the problem qubits onto the hardware qubits.

    Returns:
        Two lists containing the chains and loops of :class:`LogQubit`\s defined by the two biggest colors.

    """
    problem_graph: nx.Graph = to_networkx_graph(problem_bqm)

    # A list of edges of the two largest colors (remade so that they're tuples and not frozensets).
    # Because ``edge`` is a ``frozenset``, ``mypy`` doesn't know that ``tuple(edge)`` has length 2 without the ``cast``.
    twocolor_edges = [cast(tuple[LogQubit, LogQubit], tuple(edge)) for edge in color_sets[0] | color_sets[1]]
    # Create a subgraph, containing only the edges of the two largest colors.
    twocolor_graph = problem_graph.edge_subgraph(twocolor_edges)
    components = [twocolor_graph.subgraph(c).copy() for c in nx.connected_components(twocolor_graph)]
    chains, loops = [], []

    # Go through the components.
    for component in components:
        deg: int = 3
        # For chains, find one of the endpoints, for loops just select one of its nodes.
        node0 = min(component, key=lambda n: component.degree[n])
        deg = cast(int, component.degree[node0])  # For some reason ``degree`` returns ``float``.
        node1 = next(component.neighbors(node0))
        lst = [node0, node1]
        # Go through all of the nodes of the component, and add them into a list in order.
        for _ in range(len(component) - 2):
            for neighbor in component.neighbors(node1):
                if neighbor != node0:
                    node0 = node1
                    node1 = neighbor
                    lst.append(node1)
                    break
        # Based on whether the component is a loop or a chain, add the list of nodes to ``loops`` / ``chains``.
        if deg == 1:
            chains.append(lst)
        elif deg == 2:  # noqa: PLR2004
            loops.append(lst)

    return chains, loops


def _embed_chain(
    chain: list[LogQubit],
    hardware_graph: nx.Graph,
    backtracking: bool = True,
    search_all_neighbors: bool = False,
    search_all_starting_nodes: bool = False,
) -> dict[HardQubit, LogQubit]:
    r"""Attempt to embed a chain of :class:`LogQubit`\s into an arbitrary hardware topology, more advanced algorithm.

    This algorithm is based on the ``_embed_chain_basic`` function, but with added backtracking. The two boolean
    parameters widen the breadth of the backtracking and effectively turn it from a greedy algorithm to an exhaustive
    algorithm.

    Args:
        chain: A list of :class:`LogQubit`\s forming a chain in the problem graph.
        hardware_graph: A :class:`~networkx.Graph` describing the hardware topology.
        backtracking: Should the algorithm with backtracking be used or a simpler one?
        search_all_neighbors: Should the backtracking algorithm branch into all neighbors at each step? Ignored if
            ``backtracking`` is ``False``.
        search_all_starting_nodes: Should the backtracking algorithm consider all nodes of the graph as starting nodes?
            Ignored if ``backtracking`` is ``False``.

    Returns:
        An embedding in the form of a dictionary.

    Raises:
        RuntimeError: If the algorithm reaches a dead end before assigning all logical qubits from the ``chain``.

    """
    if backtracking:
        longest_path_found = _greedy_longest_path_with_backtracking(
            hardware_graph, search_all_neighbors, search_all_starting_nodes
        )
    else:
        longest_path_found = _greedy_longest_path_basic(hardware_graph)

    if len(longest_path_found) < len(chain):
        raise RuntimeError(
            f"The greedy algorithm with{'' if backtracking else 'out'} backtracking for embedding the chain failed. "
            "Long enough path through the QPU graph has not been found."
        )

    # In most cases it is expected for ``longest_path_found`` to be longer than ``chain``, so the ``zip`` isn't strict.
    return dict(zip(longest_path_found, chain, strict=False))


def _greedy_longest_path_basic(graph: nx.Graph) -> list[HardQubit]:
    """Contains just the graph logic of finding the longest path with a very basic greedy algorithm.

    Steps:

    1. Start with the node with the lowest degree and remove it from the graph.
    2. Go to the neighboring node with the lowest degree and remove it from the graph.
    3. Repeat step 2 as long as there are nodes to go to.


    Args:
        graph: The :class:`~networkx.Graph` to be traversed.

    Returns:
        A list of nodes containing the longest found path through the graph. The nodes of the graph are type-hinted as
        :class:`~iqm.qaoa.transpiler.quantum_hardware.HardQubit` because the graph is typically a QPU topology graph.

    """
    # Select the lowest-degree node of the graph. The `n` breaks ties (starting from the lowest node).
    current_node = min(graph.nodes(), key=lambda n: (graph.degree[n], n))

    path = []
    visited: set[HardQubit] = set()
    while True:
        path.append(current_node)
        neighbors = set(graph.neighbors(current_node)) - visited
        if not neighbors:
            break
        new_node = min(neighbors, key=lambda n: residual_degree(graph, n, visited))
        visited.add(current_node)
        current_node = new_node

    return path


def _greedy_longest_path_with_backtracking(
    graph: nx.Graph, search_all_neighbors: bool = False, search_all_starting_nodes: bool = False
) -> list[HardQubit]:
    """Contains just the graph logic of finding the longest path with backtracking.

    Args:
        graph: The :class:`~networkx.Graph` to be traversed.
        search_all_neighbors: Should the algorithm branch into all neighbors at each step?
        search_all_starting_nodes: Should the algorithm consider all nodes of the graph as starting nodes?

    Returns:
        A list of nodes containing the longest found path through the graph. The nodes of the graph are type-hinted as
        :class:`~iqm.qaoa.transpiler.quantum_hardware.HardQubit` because the graph is typically a QPU topology graph.

    """

    def dfs(current_node: HardQubit, path: list[HardQubit], visited: set[HardQubit]) -> list[HardQubit]:
        """The depth-first search that searches the graph for the longest path.

        Args:
            current_node: The node that the search is currently visiting.
            path: The path found so far (out of previously visited nodes).
            visited: The set of previously visited nodes. Those are effectively removed from the graph for the rest of
                the search.

        Returns:
            The longest path found.

        """
        path.append(current_node)
        visited.add(current_node)

        neighbors = [n for n in graph.neighbors(current_node) if n not in visited]
        if not neighbors:
            visited.remove(current_node)
            path_at_hitting_a_dead_end = path[:]
            path.pop()
            return path_at_hitting_a_dead_end

        best_path = path[:]

        if search_all_neighbors:
            # sort neighbors by residual degree
            neighbors.sort(key=lambda n: residual_degree(graph, n, visited))

        else:
            degrees = [(n, residual_degree(graph, n, visited)) for n in neighbors]
            min_deg = min(d for _, d in degrees)
            neighbors = [
                n for n, d in degrees if d == min_deg
            ]  # Just include the neighbors that share the minimum degree.

        for new_node in neighbors:
            candidate_path = dfs(new_node, path, visited)
            if len(candidate_path) > len(best_path):
                best_path = candidate_path

        visited.remove(current_node)
        path.pop()
        return best_path

    if search_all_starting_nodes:
        start_nodes = list(graph.nodes())
    else:
        # find all nodes with the lowest degree (in the original graph)
        min_deg = min(graph.degree[n] for n in graph.nodes())
        start_nodes = [n for n in graph.nodes() if graph.degree[n] == min_deg]

    best_overall: list[HardQubit] = []
    for start_node in start_nodes:
        candidate = dfs(start_node, [], set())
        if len(candidate) > len(best_overall):
            best_overall = candidate

    return best_overall


def _append_to_layer(mapping: Mapping, log_qb0: LogQubit, log_qb1: LogQubit, int_layer: list[HardEdge]) -> None:
    """Appends an interaction between ``log_qb0`` and ``log_qb1`` to ``int_layer`` (using ``mapping``).

    This function modifies ``int_layer`` in-place.

    Args:
        mapping: The log <-> hard :class:`~iqm.qaoa.transpiler.routing.Mapping` used.
        log_qb0: The first qubit in the interaction to be added to ``int_layer``.
        log_qb1: The second qubit in the interaction to be added to ``int_layer``.
        int_layer: The list of interactions to be applied in one layer.

    """
    hard_qb0, hard_qb1 = mapping.log2hard[log_qb0], mapping.log2hard[log_qb1]
    int_layer.append(frozenset((hard_qb0, hard_qb1)))


def two_color_mapper(
    problem_bqm: BinaryQuadraticModel, qpu: QPU, color_sets: tuple[set[LogEdge], set[LogEdge]]
) -> tuple[Mapping, list[list[HardEdge]]]:
    """Finds an initial mapping between logical and hardware qubits.

    The mapping is constructed so that almost all interactions of two colors of an edge coloring of the problem graph
    can be executed in the first two layers of the phase separator. It uses an internal function to find
    a (near-)optimal coloring of the problem graph, take the subgraph induced by the two largest colors and decompose
    the subgraph into chains and loops. The loops are then broken down into chains and all these small chains are then
    placed onto a big chain embedded along the ``qpu``.

    Args:
        problem_bqm: The :class:`~dimod.BinaryQuadraticModel` representation of the problem.
        qpu: The QPU, an object of the :class:`~iqm.qaoa.transpiler.quantum_hardware.QPU` class (or any of its
            subclasses).
        color_sets: The two sets of edges (of the problem graph) colored by two selected colors. This is necessary for
            the initial placement of the problem qubits onto the hardware qubits.

    Returns:
        The initial mapping (as :class:`~iqm.qaoa.transpiler.routing.Mapping`) and a list of two lists of
        :class:`~iqm.qaoa.transpiler.quantum_hardware.LogEdge` interactions that can be implemented in the first two
        layers of the routing algorithm.

    """
    chains, loops = _decompose_into_chains_and_loops(problem_bqm, color_sets)

    # Concatenate all of the chains and loops in one long list.
    concatenated_chains_and_loops = list(itertools.chain(*chains, *loops))

    # For some cases we want to save time and attach a suitable embedding to the QPU object.
    if hasattr(qpu, "embedded_chain"):
        embedding = dict(zip(qpu.embedded_chain(), concatenated_chains_and_loops, strict=False))
    else:
        # Use a helper function to find the embedding (because that depends a bit on the QPU).
        # `Variables` inherits from `set`, so it's safe to cast it as such.
        embedding = _get_embedding(qpu, concatenated_chains_and_loops, cast(set[LogQubit], problem_bqm.variables))

    # Initialize a mapping from the embedding (which doesn't necessarily define all hard <-> log qubit pairs).
    # This ``mapping`` will assign the remaining :class:`LogQubit`\s and :class:`HardQubit`\s.
    mapping = Mapping(qpu, problem_bqm.variables, embedding)

    # Create the first two layers of interactions from the chains and loops
    int_layer0: list[HardEdge] = []
    int_layer1: list[HardEdge] = []
    for chain in chains:
        for log_qb0, log_qb1 in zip(chain[::2], chain[1::2], strict=False):
            _append_to_layer(mapping, log_qb0, log_qb1, int_layer0)
        for log_qb0, log_qb1 in zip(chain[1::2], chain[2::2], strict=False):
            _append_to_layer(mapping, log_qb0, log_qb1, int_layer1)
    for loop in loops:
        for log_qb0, log_qb1 in zip(loop[::2], loop[1::2], strict=False):
            _append_to_layer(mapping, log_qb0, log_qb1, int_layer0)
        for log_qb0, log_qb1 in zip(loop[1::2], loop[2::2], strict=False):
            _append_to_layer(mapping, log_qb0, log_qb1, int_layer1)

    return mapping, [int_layer0, int_layer1]


def _get_embedding(qpu: QPU, long_chain: list[LogQubit], all_log_qbs: set[LogQubit]) -> dict[HardQubit, LogQubit]:
    """A helper function for finding an embedded path through the QPU graph.

    The goal is not just to embed the chain of logical qubits on the QPU, but to embed them close to each other (so that
    not many swaps are needed). This is done in two steps. We iterate over some possible shapes of qubits close to each
    other (assuming square grid topology) using ``_subgraph_iterator``. For each such subgraph, we embed the chain in it
    and check if it can fit into the QPU graph. If both checks pass, then this is returned as the embedding. If neither
    subgraph passes both checks, the function defaults to a "fallback routine": It tries to find a Hamiltonian path
    greedily through the QPU graph. If it can find a path long enough to place the ``long_chain`` qubits along it, it is
    used. The qubits are possibly placed not particularly close to each other, but it's better than nothing.

    Args:
        qpu: A QPU whose graph we want to embed a path into.
        long_chain: A list of variables which is meant to be embedded as a path onto the QPU.
        all_log_qbs: The set of all logical qubits in the problem (possibly including qubits not in ``long_chain``).

    Returns:
        A mapping between the qubits of the QPU and the variables provided in ``long_chain``.

    Raises:
        RuntimeError: If none of the subgraphs from ``_subgraph_iterator`` passes the checks (chain can be embedded in
            it and it fits in the QPU) and a Hamiltonian path through the QPU can't be found greedily.

    """
    n = len(all_log_qbs)
    for subgraph in _subgraph_iterator(n):
        try:
            # Try to embed a chain in the subgraph greedily.
            embedding_on_subgraph = _embed_chain(long_chain, subgraph)

            # The following lines make it so that the embedding covers the full ``subgraph``.
            unassigned_nodes = set(subgraph.nodes) - set(embedding_on_subgraph.keys())
            available_values = all_log_qbs - set(long_chain)
            for key, value in zip(unassigned_nodes, available_values, strict=True):
                embedding_on_subgraph[key] = value

        except RuntimeError:
            continue

        # Skip subgraphs that provably can't fit, before running the (potentially very slow) VF2 search.
        if _cannot_be_monomorphic(qpu.hardware_graph, subgraph):
            continue

        # Find a subgraph isomorphism of the subgraph into the QPU graph (if it exists).
        gm = nx.isomorphism.GraphMatcher(qpu.hardware_graph, subgraph)
        try:
            isomorphism = next(gm.subgraph_monomorphisms_iter())
        except StopIteration:
            continue
        # If both ``try`` blocks are passed, a suitable subgraph was found.
        embedding = {qpu_qb: embedding_on_subgraph[subgraph_node] for qpu_qb, subgraph_node in isomorphism.items()}
        return embedding

    try:
        # If none of the "compact" subgraphs can be embedded on the QPU, a Hamiltonian path is embedded greedily.
        # This is sometimes referred to as "fallback routine".
        backup_embed = _embed_chain(long_chain, qpu.hardware_graph)
    except RuntimeError as e:  # If the chain can't be embedded
        raise RuntimeError(
            "No embedding for the sparse transpiler found: 'compact' subgraphs don't fit the QPU and no "
            "Hamiltonian path long enough exists."
        ) from e

    # The following lines make it so that the embedding covers the full ``subgraph``.
    unassigned_nodes = set(qpu.hardware_graph.nodes) - set(backup_embed.keys())
    available_values = all_log_qbs - set(long_chain)
    for key, value in zip(unassigned_nodes, available_values, strict=False):
        backup_embed[key] = value

    return backup_embed


def _subgraph_iterator(n: int) -> Iterator[nx.Graph]:
    """An iterator that yields :class:`networkx.Graph` of ``n`` nodes to be embedded on a QPU.

    Because these graphs are to be embedded on a QPU, they need to be subgraphs of the 2D square lattice. They should
    also be "somewhat packed together", so that when routing is performed on them, not many swap gates are needed.

    Args:
        n: The size of the graphs to be yielded.

    Yields:
        An almost-circle (in Euclidean metric) of size ``n``, followed by an almost-square and an almost-rectangle
        whose sides have 1:2 length ratio.

    """
    # Start with a square 2D grid (which we will remove nodes from).
    # To be sure that this will work, start with a relatively big square grid, to have some "buffer".
    almost_circle_graph = nx.grid_2d_graph(int(np.sqrt(2 * n) + 1), int(np.sqrt(2 * n) + 1))
    # In order for there to be any chance of an embedded path, we center the circle at the center of a 2-by-2 square.
    center_coords = np.ceil(np.sqrt(2 * n) / 2) - 0.5
    # We sort the nodes by their Euclidean distance from the center of the circle (squared).
    # Ties are broken by the node coordinates (lowest first).
    sorted_nodes = sorted(
        almost_circle_graph.nodes(),
        key=lambda x: ((x[0] - center_coords) ** 2 + (x[1] - center_coords) ** 2, -x[0], -x[1]),
        reverse=True,
    )
    # And we keep only ``n`` nodes closest to the center.
    nodes_to_remove = sorted_nodes[: len(almost_circle_graph.nodes) - n]
    almost_circle_graph.remove_nodes_from(nodes_to_remove)

    yield almost_circle_graph

    # Start with a larger square and then remove nodes along the "lowest-order" row and column.
    # For example for n = 11, the result should look like this (. are removed nodes, o are kept nodes):
    #           . . . .
    #           . o o o
    #           o o o o
    #           o o o o
    almost_square_graph = nx.grid_2d_graph(int(np.sqrt(n) + 1), int(np.sqrt(n) + 1))
    sorted_nodes = sorted(almost_square_graph.nodes(), key=lambda x: (min(x), x[0], x[1]))
    nodes_to_remove = sorted_nodes[: len(almost_square_graph.nodes) - n]
    almost_square_graph.remove_nodes_from(nodes_to_remove)

    yield almost_square_graph

    # Same as above, except for now we remove two rows and one column (because we start with a 2-by-1 rectangle).
    almost_1_to_2_rectangle_graph = nx.grid_2d_graph(int(np.sqrt(2 * n) + 1), int(np.sqrt(n / 2) + 1))
    sorted_nodes = sorted(almost_1_to_2_rectangle_graph.nodes(), key=lambda x: (min(x[0], 2 * x[1]), x[0], x[1]))
    nodes_to_remove = sorted_nodes[: len(almost_1_to_2_rectangle_graph.nodes) - n]
    almost_1_to_2_rectangle_graph.remove_nodes_from(nodes_to_remove)

    yield almost_1_to_2_rectangle_graph
