#  ********************************************************************************
#    _____  ____ _
#   / _ \ \/ / _` |  Framework for control
#  |  __/>  < (_| |  and measurement of
#   \___/_/\_\__,_|  superconducting qubits
#
#  Copyright 2019 IQM Quantum Computers Oyj
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#  ********************************************************************************

"""Class for 1- and 2-qubit quantum circuits consisting of an arbitrary number of native instructions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from iqm.pulse.gates.enums import TWO_QUBIT_UNITARIES, XYGATE_UNITARIES, TwoQubitGate, XYGate
import numpy as np


@dataclass(frozen=True)
class NativeInstruction:
    """Combines a native quantum gate with the chip components it is applied on.

    The gates are represented by :class:`~enum.Enum` values.
    A ``native gate`` is a gate operation that can actually be executed on the hardware,
    by controlling one or more chip components.

    * Single-qubit gates require the name of the qubit the gate is applied on.
    * Two-qubit gates require the name of the coupler coupling the qubits the gate is applied on.
      In addition to the coupler, the gate may involve single-qubit operations applied on nearby qubits.

    Examples:

    .. code-block:: python

        NativeInstruction(XYGate.X90, 'QB1')
        NativeInstruction(TwoQubitGate.CZ, 'TC-2-3')
        NativeInstruction(XYGate.IDENTITY, 'QB1', op_name='physical_rz')

    Args:
        gate: enum value defining native gate.
        component: Name of the component the gate acts on. For single-qubit gates, the qubit.
            For two-qubit gates, the coupler.
        op_name: Operation name, e.g. "prx". By default, set to `None`.

    """

    gate: XYGate | TwoQubitGate
    component: str
    op_name: str | None = None


class Circuit:
    """Single- and two-qubit quantum circuits consisting of an arbitrary number of native instructions.

    A quantum circuit is defined by a list of qubits and a sequence of native instructions applied to the
    qubits. The class contains a method for obtaining the unitary matrix corresponding to the sequence of
    native instructions.

    Importantly, the class currently supports quantum circuits, in which at most 2 qubits participate, and
    two-qubit gates that act symmetrically on the qubits, such as CZ or iSWAP (e.g. CNOT is not supported).

    Args:
        qubits: list of names for the qubits that participate in the quantum circuit. The list should
            contain 1 or 2 qubit names depending on how many qubits participate in the circuit
        all_native_instructions: an iterable containing the native instructions applied to the qubits
            in time order, i.e., the first instruction in the iterable is applied first in time.
            Note that the qubit names in the native instructions should be found in ``qubits``.

    """

    def __init__(self, qubits: Sequence[str], all_native_instructions: Sequence[NativeInstruction]):
        if len(qubits) not in (1, 2):
            raise ValueError(f"Circuit can be defined for only 1 or 2 qubits, but {len(qubits)} were provided")
        self.qubits = list(qubits)
        self.all_native_instructions = tuple(all_native_instructions)
        self.unitary: np.ndarray | None = None

    @property
    def unitary(self):  # noqa: ANN201
        r"""Outputs the unitary corresponding to the sequence of native instructions in this circuit.

        Note that the unitary is saved after it is computed for the first time to avoid unnecessary
        re-computations.

        Note:
            The order of qubits in ``self.qubits`` determines the kronecker product convention as
            :math:`\mathrm{self.qubits[0]} \otimes \mathrm{self.qubits[1]}``

        Returns:
            numpy array corresponding to the net unitary of the sequence of native instructions.
                The dimensions of the numpy array will be ``(2 ** number of qubits, 2 ** number of qubits)``

        """
        if self._unitary is None:
            # Compute the unitary if it has not been computed before
            net_unitary = np.eye(2 ** len(self.qubits))
            for instruction in self.all_native_instructions:
                current_unitary = self._convert_native_instruction_to_unitary(instruction)
                # Note that the order of multiplication goes from right to left if the gates are
                # applied in time from left to right.
                net_unitary = np.dot(current_unitary, net_unitary)
            self._unitary = net_unitary
        return self._unitary

    @unitary.setter
    def unitary(self, value):  # noqa: ANN001, ANN202
        """Sets the value to the unitary"""
        self._unitary = value

    def __add__(self, other: Circuit) -> Circuit:
        """Creates a new circuit, in which the native instructions of the other circuit are
        appended after the native instructions of this circuit.

        Note that the unitary of the new circuit is computed using the (pre-computed) unitaries of
        this circuit and the other circuit.

        Note:
            The list of qubits of this circuit and the other circuit should be equal such that it is possible to
            combine the circuits.

        Args:
            other: another circuit object whose native instructions should be appended after the native instructions
                of this circuit

        Returns:
            a new circuit object

        """
        if self.qubits != other.qubits:
            raise ValueError(
                "The qubits of current circuit are not equal to the qubits of the circuit that you are trying to add"
            )
        all_new_native_instructions = self.all_native_instructions + other.all_native_instructions
        qubits = self.qubits.copy()
        new_circuit = Circuit(qubits=qubits, all_native_instructions=all_new_native_instructions)
        # Compute the unitary using the possibly pre-computed unitaries of this circuit and the other circuit
        new_circuit.unitary = np.dot(other.unitary, self.unitary)  # Note the order
        return new_circuit

    def _convert_native_instruction_to_unitary(self, native_instruction: NativeInstruction) -> np.ndarray:
        r"""Outputs the unitary of a single native instruction.

        Note:
            The order of qubits in ``self.qubits`` determines the kronecker product convention as
            :math:`\mathrm{self.qubits[0]} \otimes \mathrm{self.qubits[1]}``

        Returns:
            numpy array corresponding to the unitary of a single native instruction
                The dimensions of the numpy array will be ``(2 ** number of qubits, 2 ** number of qubits)``

        """
        # Determine the unitary. The single- and two-qubit case needs to be treated separately
        if len(self.qubits) == 1:
            # Only one-qubit -> the gate must be a single-qubit rotation
            unitary = XYGATE_UNITARIES[native_instruction.gate]  # type: ignore[index]
        # Two qubits -> we must check if the gate is a 1-qubit gate or a 2-qubit gate
        elif isinstance(native_instruction.gate, XYGate):
            # single-qubit gate
            if native_instruction.component == self.qubits[0]:
                # Gate is applied to the first qubit
                unitary = np.kron(XYGATE_UNITARIES[native_instruction.gate], np.eye(2))
            else:
                # Gate is applied to the second qubit
                unitary = np.kron(np.eye(2), XYGATE_UNITARIES[native_instruction.gate])
        else:
            # (symmetric) two-qubit gate
            unitary = TWO_QUBIT_UNITARIES[native_instruction.gate]
        return unitary
