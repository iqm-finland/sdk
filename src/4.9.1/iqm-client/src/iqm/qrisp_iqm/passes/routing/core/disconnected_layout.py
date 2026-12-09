# Copyright 2026 IQM Quantum Computers Oyj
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

"""Layout on a topology that splits into several connected components.

:func:`~iqm.qrisp_iqm.passes.routing.plasma_layout` uses :func:`disconnected_layout` when a circuit
needs routing on a disconnected topology.  SWAP gates only run along edges, so
they never move a logical qubit from one connected component to another, while the
standard layout search assumes that they can.  Every *group* of qubits that interact
through two-qubit gates, directly or through other qubits, is therefore placed
within a single component, and each component is laid out on its own:

1. Group the circuit qubits by the connected components of the circuit's
   interaction graph.  Qubits without two-qubit gates are *free*.
2. Assign each group to a component (see ``_assign_groups``): largest group
   first, each into the component with the most room left.
3. For each component that receives groups, run the layout pass on the
   subcircuit of those groups and on the component's edges.
4. Place the free qubits on the remaining physical qubits, filling the
   components that host no group first.  The spare qubits next to the placed
   groups then stay fresh padding qubits, which make cheaper SWAP partners.

Only the layout is split.  :func:`~iqm.qrisp_iqm.passes.routing.plasma_route`
routes the full circuit on the full topology, and its SWAP gates stay within
each component.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

from iqm.qrisp_iqm.passes.routing.core.qubit_padding import pad_qubits
from iqm.qrisp_iqm.passes.routing.core.vf2pp import qc_to_interaction_graph
import numpy as np
from qrisp import QuantumCircuit, Qubit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

if TYPE_CHECKING:
    from iqm.qrisp_iqm.passes.routing.core.graph_processing_tools import QPUTopology


def disconnected_layout(
    qc: QuantumCircuit,
    topology: QPUTopology,
    make_layout: Callable[[list[tuple[int, int]]], Callable[[QuantumCircuit], QuantumCircuit]],
) -> QuantumCircuit:
    """Lay out a circuit on a disconnected topology, one connected component at a time.

    Args:
        qc: The circuit to place.  It must not have more qubits than the topology.
        topology: The topology of the device.
        make_layout: Creates the layout pass for one connected component, given
            its edges relabelled to ``0..k-1`` in ascending order of the
            physical qubits.

    Returns:
        A copy of ``qc``, padded to the number of physical qubits, whose qubit
        at position ``p`` is the one placed on physical qubit ``p``.

    Raises:
        ValueError: If the groups of interacting qubits cannot be distributed
            over the components.

    """
    n_physical = topology.dist_matrix.shape[0]
    components = _components(topology.indptr, topology.indices)
    # Only components with an edge can host a group
    hosts = [component for component in components if len(component) > 1]
    groups = [group for group in _components(*qc_to_interaction_graph(qc)) if len(group) > 1]
    assignment = _assign_groups(groups, hosts)

    hosted: list[list[int]] = [[] for _ in hosts]
    for group, target in zip(groups, assignment, strict=True):
        hosted[target].extend(int(qubit) for qubit in group)

    placement: list[Qubit | None] = [None] * n_physical
    in_used_host = np.zeros(n_physical, dtype=bool)
    for host, qubits in zip(hosts, hosted, strict=True):
        if qubits:
            in_used_host[host] = True
            layout = make_layout(_component_edges(topology, host))
            placed = _layout_component(qc, [qc.qubits[qubit] for qubit in sorted(qubits)], host, layout)
            for physical, qubit in placed.items():
                placement[physical] = qubit

    return _complete_layout(qc, placement, in_used_host)


def _assign_groups(groups: Sequence[np.ndarray], hosts: Sequence[np.ndarray]) -> list[int]:
    """Assign groups of qubits to connected components without exceeding their sizes.

    Groups are placed largest first, each into the component with the most
    room left, so the largest group lands in the largest component.  If that
    greedy choice fails, the search backtracks, so an assignment is found
    whenever one exists.  Partial states known to fail are remembered by the
    multiset of remaining capacities, which keeps the search fast for realistic
    device sizes.

    Args:
        groups: The circuit qubits of each group.
        hosts: The physical qubits of each component that can host a group.

    Returns:
        The index into ``hosts`` of the component assigned to each group.

    Raises:
        ValueError: If the groups do not fit into the components.

    """
    sizes = [len(group) for group in groups]
    capacities = [len(host) for host in hosts]
    reason = (
        "The circuit cannot be placed on this connectivity: SWAP gates cannot move qubits between connected "
        "components, so every group of qubits that interact through two-qubit gates must lie within one component."
    )
    largest = max(groups, key=len, default=None)
    if largest is not None and len(largest) > max(capacities, default=0):
        raise ValueError(
            f"{reason} Circuit qubits {largest.tolist()} interact and need {len(largest)} connected physical "
            f"qubits, but the largest component has {max(capacities, default=0)}."
        )

    order = sorted(range(len(sizes)), key=lambda group: -sizes[group])
    remaining = list(capacities)
    assignment = [-1] * len(sizes)
    dead_ends: set[tuple[int, tuple[int, ...]]] = set()

    def place(position: int) -> bool:
        """Assign the groups ``order[position:]`` and return whether they all fit."""
        if position == len(order):
            return True
        state = (position, tuple(sorted(remaining)))
        if state in dead_ends:
            return False
        group = order[position]
        size = sizes[group]
        tried: set[int] = set()
        for component in sorted(range(len(remaining)), key=lambda c: -remaining[c]):
            if remaining[component] < size:
                break
            # Components with equal room left are interchangeable for the
            # groups still to come, so trying one of them is enough.
            if remaining[component] in tried:
                continue
            tried.add(remaining[component])
            remaining[component] -= size
            assignment[group] = component
            if place(position + 1):
                return True
            remaining[component] += size
        dead_ends.add(state)
        return False

    if not place(0):
        raise ValueError(
            f"{reason} Groups of {sorted(sizes, reverse=True)} interacting qubits do not fit into components of "
            f"{sorted(capacities, reverse=True)} qubits."
        )
    return assignment


def _components(indptr: np.ndarray, indices: np.ndarray) -> list[np.ndarray]:
    """Split an undirected graph in CSR form into its connected components.

    Args:
        indptr: Row pointers of the graph's adjacency matrix.
        indices: Column indices of the graph's adjacency matrix.

    Returns:
        One array per connected component with its nodes in ascending order.
        The components are ordered by their smallest node, and a node without
        edges forms a component of its own.

    """
    n_nodes = len(indptr) - 1
    adjacency = csr_matrix((np.ones(len(indices)), indices, indptr), shape=(n_nodes, n_nodes))
    n_components, labels = connected_components(adjacency, directed=False)
    components = [np.flatnonzero(labels == label) for label in range(n_components)]
    return sorted(components, key=lambda component: component[0])


def _component_edges(topology: QPUTopology, component: np.ndarray) -> list[tuple[int, int]]:
    """Return the edges of one component, relabelled to ``0..k-1`` in ascending physical order."""
    local = {int(physical): index for index, physical in enumerate(component)}
    return [
        (local[a], local[int(b)])
        for a in local
        for b in topology.indices[topology.indptr[a] : topology.indptr[a + 1]]
        if a < b
    ]


def _subcircuit(qc: QuantumCircuit, qubits: list[Qubit]) -> QuantumCircuit:
    """Restrict a circuit to the given qubits.

    Instructions acting only on these qubits are kept, and barriers are cut
    down to the qubits they share with them.  The subcircuit only feeds the
    layout search, so dropping the rest affects layout quality, never
    correctness.
    """
    sub = qc.clearcopy()
    sub.qubits = list(qubits)
    kept = set(qubits)
    for instr in qc.data:
        if all(qubit in kept for qubit in instr.qubits):
            sub.data.append(instr)
        elif instr.op.name == "barrier":
            shared = [qubit for qubit in instr.qubits if qubit in kept]
            if shared:
                sub.barrier(shared)
    return sub


def _layout_component(
    qc: QuantumCircuit,
    qubits: list[Qubit],
    component: np.ndarray,
    layout: Callable[[QuantumCircuit], QuantumCircuit],
) -> dict[int, Qubit]:
    """Lay out the given qubits on one component.

    Args:
        qc: The full circuit.
        qubits: The circuit qubits of the groups assigned to this component.
        component: The component's physical qubits in ascending order.
        layout: The layout pass for this component, built from its relabelled edges.

    Returns:
        Mapping from physical qubit (indexed on the full device) to the circuit
        qubit placed on it.  It covers only the physical qubits that receive one
        of ``qubits``.

    """
    laid_out = layout(_subcircuit(qc, qubits))
    # The layout keeps the Qubit objects.  The padding qubits it adds are dropped.
    kept = set(qubits)
    return {int(component[local]): qubit for local, qubit in enumerate(laid_out.qubits) if qubit in kept}


def _complete_layout(qc: QuantumCircuit, placement: list[Qubit | None], in_used_host: np.ndarray) -> QuantumCircuit:
    """Fill the open physical qubits and apply the placement to a padded copy of ``qc``.

    The free circuit qubits come before the padding qubits, so they take the
    physical qubits outside the components that host a group first.

    Args:
        qc: The full circuit.
        placement: List indexed by physical qubit, holding the circuit qubit
            placed on it, or ``None`` if the physical qubit is still open.
        in_used_host: Boolean mask over the physical qubits, true for those in a
            component that hosts a group.

    Returns:
        A copy of ``qc``, padded to the number of physical qubits, whose qubit
        at position ``p`` is the one placed on physical qubit ``p``.

    """
    n_physical = len(placement)
    new_qc = qc.copy()
    pad_qubits(new_qc, n_physical)
    placed = {qubit for qubit in placement if qubit is not None}
    rest = [qubit for qubit in new_qc.qubits if qubit not in placed]
    open_slots = sorted(
        (slot for slot in range(n_physical) if placement[slot] is None), key=lambda slot: bool(in_used_host[slot])
    )
    filled = list(placement)
    for slot, qubit in zip(open_slots, rest, strict=True):
        filled[slot] = qubit
    new_qc.qubits = filled
    return new_qc
