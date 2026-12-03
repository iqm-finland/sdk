# Copyright 2023 IQM Quantum Computers Oyj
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

"""Transpilation pass to optimize the decomposition of single-qubit gates tailored to IQM hardware."""

import math
import warnings

import numpy as np
from packaging.version import Version
from qiskit import QuantumCircuit
from qiskit import __version__ as qiskit_version
from qiskit.circuit.controlflow import IfElseOp
from qiskit.circuit.equivalence_library import SessionEquivalenceLibrary
from qiskit.circuit.library import RGate, RZGate, UnitaryGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.transpiler.passes import (
    BasisTranslator,
    Optimize1qGatesDecomposition,
    RemoveBarriers,
)
from qiskit.transpiler.passmanager import PassManager

TOLERANCE = 1e-10  # The tolerance for equivalence checking against zero.


class IQMOptimizeSingleQubitGates(TransformationPass):
    r"""Optimize the decomposition of single-qubit gates for the IQM gate set.

    This optimization pass expects the circuit to be correctly layouted and translated to the IQM
    architecture and raises an error otherwise.  The optimization logic follows these steps:

    1. Convert all single-qubit gates to U gates, and then combine all neighboring U gates.
    2. Decompose U gates according to
       :math:`\text{U}(\theta , \phi , \lambda) = e^{i \frac{\phi + \lambda}{2}}
       \text{RZ}(\phi + \lambda) \text{R}(\theta, \pi / 2  - \lambda)`.
    3. Commute RZ gates to the end of the circuit using the fact that RZ and CZ gates commute, and
       :math:`\text{R}(\theta , \phi) \text{RZ}(\lambda) = \text{RZ}(\lambda) \text{R}(\theta, \phi - \lambda)`.
    4. Drop RZ gates immediately before measurements.

    Args:
        drop_final_rz (bool): Drop terminal RZ gates even if there are no measurements following them
            (since they do not affect the measurement results this way either).
            Note that this will change the unitary propagator of the circuit.
            Defaults to False.
        ignore_barriers (bool): Remove the barriers from the circuit before optimization. Defaults to False.

    """

    def __init__(self, drop_final_rz: bool = False, ignore_barriers: bool = False):
        super().__init__()
        self._basis = ["r", "cz", "move", "if_else"]
        self._intermediate_basis = ["u", "cz", "move", "if_else"]
        self._drop_final_rz = drop_final_rz
        self._ignore_barriers = ignore_barriers

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Run the single-qubit gate optimization pass.

        Args:
            dag: The input DAG circuit to optimize. Modified in place.

        Returns:
            The optimized DAG circuit.

        """
        # Handle old conditional gates
        if Version(qiskit_version) < Version("2.0"):
            # This needs to be done before the BasisTranslation as that pass does not retain the condition.
            self._handle_c_if_blocks(dag)

        # all ops in the circuit must be compatible with this pass
        self._validate_ops(dag)

        # Convert all gates in the circuit to U, CZ and MOVE gates. These passes work recursively inside if_else blocks.
        dag = BasisTranslator(SessionEquivalenceLibrary, self._intermediate_basis).run(dag)
        # combine all sequential U gates into one.
        dag = Optimize1qGatesDecomposition(self._intermediate_basis).run(dag)

        # accumulated RZ angles for each qubit, from the beginning of the circuit to the current gate
        rz_angles: list[float] = [0] * dag.num_qubits()
        # commute RZs to the end
        rz_angles = self._optimize(dag, rz_angles)

        if not self._drop_final_rz:
            self._apply_final_rz_gates(dag, rz_angles)

        return dag

    def _optimize(self, dag: DAGCircuit, rz_angles: list[float]) -> list[float]:
        """Commute RZ gates in ``dag`` to the end of the circuit.

        Args:
            dag: The DAG circuit we are optimizing. Modified in place.
            rz_angles: The accumulated RZ angles for each qubit before ``dag``.

        Returns:
            Accumulated RZ angles after ``dag``.

        """
        rz_angles = rz_angles.copy()  # make a copy, do not modify the original

        if self._ignore_barriers:
            dag = RemoveBarriers().run(dag)

        # commute rzs to the end
        for node in dag.topological_op_nodes():
            match node.name:
                case "u":
                    self._handle_u_gate(dag, node, rz_angles)
                case "measure" | "reset":
                    # measure and reset destroy phase information. The local phases before and after such
                    # an operation are in principle independent, and the local computational frame phases
                    # are arbitrary so we could set rz_angles to any values here, but zeroing the
                    # angles results in fewest changes to the circuit.
                    for qubit in node.qargs:
                        rz_angles[dag.find_bit(qubit).index] = 0
                case "barrier":
                    # TODO barriers are meant to restrict circuit optimization, so strictly speaking
                    # we should output any accumulated ``rz_angles`` here as explicit z rotations (like
                    # the final rz:s). However, ``rz_angles`` simply represents a choice of phases for the
                    # local computational frames for the rest of the circuit (the initial part has already
                    # been transformed). This choice of local phases is in principle arbitrary, so maybe it
                    # makes no sense to convert it into active z rotations if we hit a barrier?
                    pass
                case "move":
                    # acts like iSWAP with RZ, moving it to the other component
                    qb, res = (
                        dag.find_bit(node.qargs[0]).index,
                        dag.find_bit(node.qargs[1]).index,
                    )
                    rz_angles[res], rz_angles[qb] = rz_angles[qb], rz_angles[res]
                case "cz" | "delay":
                    pass  # commutes with RZ gates
                case "if_else":
                    self._handle_if_else_block(dag, node, rz_angles)
                case _:
                    raise ValueError(
                        f"Unexpected operation '{node.name}' in circuit given to IQMOptimizeSingleQubitGates pass"
                    )
        return rz_angles

    def _apply_final_rz_gates(self, dag: DAGCircuit, rz_angles: list[float]) -> None:
        """Add the final RZ gates to the circuit according to the accumulated RZ angles.

        Args:
            dag: The input DAG circuit we are optimizing. Modified in place.
            rz_angles: The accumulated RZ angles for each qubit after ``dag``.

        """
        for qubit, angle in zip(dag.qubits, rz_angles):
            if not math.isclose(angle, 0, abs_tol=TOLERANCE):
                dag.apply_operation_back(RZGate(angle), qargs=(qubit,))

    def _handle_u_gate(self, dag: DAGCircuit, node: DAGOpNode, rz_angles: list[float]) -> None:
        r"""Commute the accumulated RZ through a U gate.

        Merges the accumulated RZ to the U gate, converts the result to an (R, RZ) gate pair,
        replaces the U in the DAG with the R (unless it's trivial, in which case it's just removed),
        and adds the RZ to the accumulation.

        Also keeps track of the global phase included in the U gate.

        .. math::

           \text{U}(\theta , \phi , \lambda)
           = e^{i \frac{\phi + \lambda}{2}} \text{RZ}(\phi) \text{RY}(\theta) \text{RZ}(\lambda)
           = e^{i \frac{\phi + \lambda}{2}} \text{RZ}(\phi + \pi/2) \text{RX}(\theta) \text{RZ}(\lambda - \pi/2)
           = e^{i \frac{\phi + \lambda}{2}} \text{RZ}(\phi + \lambda) \text{R}(\theta, \pi / 2  - \lambda).

        Args:
            dag: The input DAG circuit we are optimizing. Modified in place.
            node: The DAG node containing the U gate to convert.
            rz_angles: The accumulated RZ angles for each qubit before ``node``. Modified in place.

        """
        qubit_index = dag.find_bit(node.qargs[0]).index
        if isinstance(node.op.params[0], float) and math.isclose(node.op.params[0], 0, abs_tol=TOLERANCE):
            # if theta is 0, the U gate corresponds to an RZ
            dag.remove_op_node(node)
        else:
            dag.substitute_node(
                node,
                RGate(
                    node.op.params[0],
                    np.pi / 2 - node.op.params[2] - rz_angles[qubit_index],
                ),
            )
        phase = node.op.params[1] + node.op.params[2]
        dag.global_phase += phase / 2
        rz_angles[qubit_index] += phase

    def _handle_if_else_block(self, dag: DAGCircuit, node: DAGOpNode, rz_angles: list[float]) -> None:
        """Commute the accumulated RZ through an if_else node.

        The accumulated RZ angles are commuted through both branches.
        The RZ angles after the node are taken from the false_block,
        and their adjoints are applied to the end of the true_block in addition to true_block's own RZ angles
        as actual RZ gates. These RZs cannot be commuted away since the false_block already
        fixed the RZ angles after the node.

        Args:
            dag: The input DAG circuit we are optimizing. Modified in place.
            node: The DAG node containing the if_else block to optimize.
            rz_angles: The accumulated RZ angles for each qubit before ``node``. Modified in place.

        """
        # qubit indices in ``dag`` the if_else block acts on
        block_qubit_indices = [dag.find_bit(qubit).index for qubit in node.qargs]
        # Initial RZ angles, same for all the conditional circuit blocks
        before_block_rz_angles = [rz_angles[idx] for idx in block_qubit_indices]

        # Run the optimization pass recursively on each if/else circuit block.
        block_dags = []
        after_block_rz_angles = []
        # false block can be empty, in which case it is missing from IfElseOp.blocks
        for block_circuit in node.op.blocks:
            block_dag = circuit_to_dag(block_circuit)
            after_block_rz_angles.append(self._optimize(block_dag, before_block_rz_angles))
            block_dags.append(block_dag)

        assert 1 <= len(block_dags) <= 2, "IfElseOp should have one or two circuit blocks"  # noqa: PLR2004

        # We take the after-false_block rz_angles as the ones to continue pushing through the circuit
        # because we don't support non-empty false_blocks in the circuit at the moment.
        # If false_block is empty, the rz angles are unchanged.
        commuted_rz_angles = after_block_rz_angles[1] if len(block_dags) == 2 else before_block_rz_angles  # noqa: PLR2004
        for idx, angle in zip(block_qubit_indices, commuted_rz_angles, strict=True):
            rz_angles[idx] = angle

        # true_block needs compensating RZs appended to it
        true_block_rz_angles = np.array(after_block_rz_angles[0]) - np.array(commuted_rz_angles)
        for qubit, angle in zip(block_dags[0].qubits, true_block_rz_angles, strict=True):
            if not math.isclose(angle, 0):
                block_dags[0].apply_operation_back(RZGate(angle), qargs=(qubit,))

        # Replace the circuit blocks in the if_else node
        new_blocks = [dag_to_circuit(block_dag) for block_dag in block_dags]
        dag.substitute_node(node, node.op.replace_blocks(new_blocks))

    def _handle_c_if_blocks(self, dag: DAGCircuit) -> None:
        """Replace all classically controlled RGates with an if_else operator.

        This is needed because the BasisTranslator pass does not retain the condition on the nodes.
        This is only needed for Qiskit versions < 2.0.0.

        Args:
            dag: The input DAG circuit we are optimizing. Modified in place.

        """
        for node in dag.topological_op_nodes():
            if hasattr(node, "condition") and node.condition and node.name != "if_else":
                # Manually parse the node to a circuit because helper functions don't exist
                # NOTE if_block needs to have the same size as node or else it cannot be replaced later.
                if_block = QuantumCircuit(list(node.qargs))
                # NOTE Need to reconstruct the node.op manually because rust panics when using node.op directly
                if node.op.name != "r":
                    raise ValueError(
                        f"Unexpected operation '{node.name}' in circuit given to IQMOptimizeSingleQubitGates pass"
                    )
                if_block.append(RGate(node.op.params[0], node.op.params[1], label=node.op.label), node.qargs)
                new_op = IfElseOp(
                    node.condition,
                    if_block,
                )
                dag.substitute_node(
                    node,
                    new_op,
                )

    def _validate_ops(self, dag: DAGCircuit) -> None:
        """Validate that the operations in the circuit are compatible with the IQMOptimizeSingleQubitGates pass.

        Args:
            dag: The input DAG circuit to validate before optimization.

        Raises:
            ValueError: If an invalid operation is found in the circuit.

        """
        valid_ops = self._basis + ["measure", "reset", "delay", "barrier"]
        for node in dag.op_nodes():
            if node.name not in valid_ops:
                raise ValueError(
                    f"Invalid operation '{node.name}' found in IQMOptimize1QbDecomposition pass, "
                    + f"expected operations {valid_ops}"
                )


def optimize_single_qubit_gates(
    circuit: QuantumCircuit, drop_final_rz: bool = False, ignore_barriers: bool = False
) -> QuantumCircuit:
    """Optimize number of single-qubit gates in a transpiled circuit exploiting the IQM specific gate set.

    Args:
        circuit: quantum circuit to optimize
        drop_final_rz: Drop terminal RZ gates even if there are no measurements following them (since they do not affect
            the measurement results). Note that this will change the unitary propagator of the circuit.
            Defaults to False.
        ignore_barriers: Removes barriers from the circuit if they exist (default = False) before optimization.

    Returns:
        optimized circuit

    """
    warnings.warn(
        DeprecationWarning(
            "This function is deprecated and will be removed in a later version of `iqm.qiskit_iqm`. "
            + "Single qubit gate optimization is now automatically applied when running `qiskit.transpile()` on any "
            + "IQM device. If you want to have more fine grained control over the optimization, please use the "
            + "`iqm.qiskit_iqm.transpile_to_IQM` function."
        )
    )
    # Code not updated to use transpile_to_IQM due to circular imports
    new_circuit = PassManager(IQMOptimizeSingleQubitGates(drop_final_rz, ignore_barriers)).run(circuit)
    new_circuit._layout = circuit.layout
    return new_circuit


class IQMReplaceGateWithUnitaryPass(TransformationPass):
    """Transpiler pass that replaces all gates with given name in a circuit with a UnitaryGate.

    Args:
        gate: The name of the gate to replace.
        unitary: The unitary matrix to replace the gate with.

    """

    def __init__(self, gate: str, unitary: list[list[float]]):
        super().__init__()
        self.gate = gate
        self.unitary = unitary

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        """Run the pass on the given circuit."""
        for node in dag.op_nodes():
            if node.name == self.gate:
                dag.substitute_node(node, UnitaryGate(self.unitary))
        return dag
