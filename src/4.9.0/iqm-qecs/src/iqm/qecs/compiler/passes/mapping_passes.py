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

"""Map Stim circuits onto physical chip components."""

from typing import Any

import stim

from exa.common.qcm_data import ChipTopology
from exa.core.util.topology import validate_components
from iqm.cpc.core.config import ComponentGrouping, ComponentGroupingMode
from iqm.qecs.compiler.utils.stim_circuit import _collect_qubit_indices
from iqm.qecs.utils.layout import (
    NoPlacementError,
    map_circuit_graph_to_chip_topology,
    map_stim_circuit_onto_graph,
)


def validate_circuit_capacity(circuit: stim.Circuit, chip_topology: ChipTopology) -> stim.Circuit:
    """Reject oversized circuits without expanding REPEAT blocks or searching for a placement.

    Counts distinct qubit indices rather than the largest index, since transpilation normalizes
    sparse indices. Noise-only targets are excluded, matching transpilation.

    Args:
        circuit: Full circuit to check.
        chip_topology: Connectivity of the chip.

    Returns:
        The circuit, unchanged.

    Raises:
        NoPlacementError: If the circuit needs more computational components than the chip has.

    """
    needed = len(_collect_qubit_indices(circuit.without_noise()))
    available = len(chip_topology.qubits) + len(chip_topology.computational_resonators)
    if needed > available:
        raise NoPlacementError(
            f"No physical qubit placement exists. The circuit requires {needed} qubits, but only "
            f"{available} computational components are available. Reduce the circuit size or use a chip "
            "with more components."
        )
    return circuit


def map_stim_circuit_to_components(
    circuit: stim.Circuit,
    components: ComponentGrouping,
    chip_topology: ChipTopology,
    context: dict[str, Any],
) -> stim.Circuit:
    """Replace the context `components` variable with one suitable for running this circuit.

    Determine a suitable layout for running the Stim circuit. Also store a copy of the components in the
    context under ``copy_components``.

    Args:
        circuit: Full noiseless circuit.
        components: Component grouping provided by the user.
        chip_topology: Connectivity of the chip.
        context: Compiler context.

    Returns:
        The circuit, unchanged. Modifies components and context.

    """
    graph, _ = map_stim_circuit_onto_graph(circuit)

    if not components or components.grouping_mode == ComponentGroupingMode.LIST:
        # TODO Fixed components (e.g. A0 -> QB1) cannot be passed yet,
        # as there is no code layout mapping code components to stim.
        layout = map_circuit_graph_to_chip_topology(graph, chip_topology)
        components = ComponentGrouping([[tuple(layout.component_names)]])
    elif components.grouping_mode == ComponentGroupingMode.GROUP:
        color = components.to_list().copy()
        components = ComponentGrouping([color])  # type: ignore[arg-type]
    for color in components:
        validate_components(color, graph, chip_topology)

    context["components"] = components
    context["copy_components"] = components.copy()

    return circuit
