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

"""Container for Clifford circuits."""

from collections.abc import Callable
from os.path import abspath, dirname, join

from exa.core.experiment.utils.gates_utils import cz_n_quantum_op, id_quantum_op
from iqm.pulse.builder import CircuitOperation, build_quantum_ops
from iqm.pulse.circuit_operations import CircuitOperationList
from iqm.pulse.quantum_ops import QuantumOpTable
import numpy as np

from .clifford_decomposition_1qb import (
    NUMBER_OF_SINGLE_QUBIT_CLIFFORDS,
    Clifford1QbDecompositionOption,
    get_1qb_cliffords_decomposition,
)
from .clifford_decomposition_2qb import (
    TOTAL_NUMBER_OF_CLIFFORDS,
    CZBasicOption,
    get_2qb_clifford_circuit_from_index,
    get_cz_circuit,
)
from .clifford_group_base import get_hash_string_from_clifford_unitary

# TODO this table and the QuantumOps inside it are global objects, and while frozen,
# the dicts inside them are mutable. There could be a function that constructs returns them instead.
TABLE = build_quantum_ops({})
"""Default quantum operations plus id and cz_n, for CliffordGenerator and RB interleaved sequences."""
TABLE["id"] = id_quantum_op
TABLE["cz_n"] = cz_n_quantum_op


class CliffordGenerator:
    """Generator for Clifford circuits.

    This class is used to operate on :class:`~iqm.pulse.builder.CircuitOperation` s and
    :class:`~iqm.pulse.circuit_operations.CircuitOperationList` s which implement Cliffords. It currently supports 1
    and 2-qubit Clifford groups. The class needs a decomposition of single qubit Cliffords into elementary
    operations, and a definition of a CZ gate to generate all elements of the two-qubit Clifford group in a manner
    similar to one described in :cite:`Epstein_2014`. The class is also able to generate identity Clifford sequences
    for Randomized Benchmarking, including interleaved circuits if provided.

    Like :class:`~iqm.pulse.circuit_operations.CircuitOperationList`, this class has two important attributes,
    :attr:`num_qubits`, which describes the number of qubits in the Clifford group, and :attr:`table`,
    the :class:`QuantumOpTable` containing all possible :class:`~iqm.pulse.quantum_ops.QuantumOp` s which can be used
    to construct circuits. Any :class:`~iqm.pulse.circuit_operations.CircuitOperationList` created by the class will
    share those attributes. The default table is taken from iqm-pulse, but if using this in a context of
    :class:`~exa.core.Experiment`, the correct choice is to pass ``table=experiment.gate_definitions``.

    At initialization, the class also requires a definition of single qubit decomposition of Cliffords. This needs to
    be given by a dictionary matching an index from 0-23 to a CircuitOperationList with one qubit, describing the
    circuit in terms of operations present in the table. Alternatively, giving an int from 0 to 3 or a
    :class:`.Clifford1QbDecompositionOption`, the dictionary is automatically constructed from one of the defaults.
    Keep in mind each alternative decomposition needs to have the single qubit Cliffords matched to the same indices.

    If ``num_qubits=2``, the class requires a ``cz_circuit``, which needs to be a two-qubit circuit whose unitary is
    the CZ unitary. Similarly to single qubit case, you may give a :class:`CZBasicOption` or its name instead. The
    default is just a default implementation of a direct CZ gate.

    At init, additionally any interleaved circuits may be provided. They need to be given as a dictionary,
    matching names to either CircuitOperationLists or functions :math:`f(n)` -> CircuitOperationList, where n is the
    number of sequences executed. Specifically it needs to behave such that :math:`U(f(n)) = U(f(1))^n`, the unitary
    of :math:`f(n)` corresponds to the n-th matrix power of the unitary of :math:`f(1)`. Any interleaved circuit must
    implement a Clifford.

    Interleaved gates and circuits may be added later using the :meth:`add_interleaved_circuit` method.

    The main usage of the class after it is created is the :meth:`get_clifford_seq` method, which for given
    interleaved gate and number of Cliffords produces a random identity Clifford sequence, that is a circuit
    constructed with a given number of Cliffords interleaved with the requested circuit, and finishing with an
    inverting Clifford bringing the total unitary to be an identity of corresponding size.

    The already created Clifford identity sequences are stored in the attribute :attr:`identity_sequences`. This
    attribute is cleared every time the single qubit decomposition, cz circuit or the entirety of the interleaved
    circuits dictionary is changed. Adding new interleaved circuits does not remove it.

    Args:
        num_qubits: Number of qubits, either one or two
        single_qubit_gate_decomposition: Decomposition of single qubit Cliffords into gates, given by a default option
            or a dictionary mapping indices 0-23 to circuits.
        cz_circuit: A circuit describing a CZ gate.
        interleaved_circuits: A dictionary of interleaved circuits.
        table: A table of allowed quantum operations.

    """

    num_qubits: int
    """Number of qubits. Supported 1 or 2."""

    table: QuantumOpTable | None = None
    """Allowed operations."""

    def __init__(
        self,
        num_qubits: int,
        single_qubit_gate_decomposition: int | Clifford1QbDecompositionOption | dict[int, CircuitOperationList],
        cz_circuit: CZBasicOption
        | str
        | CircuitOperation
        | CircuitOperationList
        | list[CircuitOperation] = CZBasicOption.CZ_DIRECT,
        interleaved_circuits: dict[str, CircuitOperationList | Callable] | None = None,
        table: QuantumOpTable | None = None,
    ) -> None:
        self.circuits: dict[int, CircuitOperationList] = {}
        """Mapping of Clifford indices to the circuits representing them."""

        self.identity_sequences: dict[tuple[int, int, int, int, str], CircuitOperationList] = {}
        """Mapping of tuples consisting of the main seed, the supplementary seed, number of random Cliffords,
        number of interleaved sequences and the name of the interleaved sequence to the full identity circuits generated
        from this seed combination, containing the given number of Cliffords and given number of interleaved sequences
        of the specific kind. The interleaved sequence can be found in :attr:`interleaved_circuits` under its name."""

        self.table = table or TABLE
        self.num_qubits = num_qubits
        self.single_qubit_gate_decomposition = single_qubit_gate_decomposition
        if num_qubits > 1:
            self.cz_circuit = cz_circuit

        self.interleaved_circuits = interleaved_circuits

        self.from_hash_to_idx = self._get_mapping_from_hash_string_to_idx()

    @property
    def single_qubit_gate_decomposition(self):  # noqa: ANN201
        """Mapping of single qubit Clifford gate indices to the circuits representing them."""
        return self._single_qubit_gate_decomposition

    @single_qubit_gate_decomposition.setter
    def single_qubit_gate_decomposition(  # noqa: ANN202
        self, single_qubit_gate_decomposition: int | Clifford1QbDecompositionOption | dict[int, CircuitOperationList]
    ):
        if isinstance(single_qubit_gate_decomposition, int):
            decomposition = get_1qb_cliffords_decomposition(
                Clifford1QbDecompositionOption(single_qubit_gate_decomposition), table=self.table
            )
        elif isinstance(single_qubit_gate_decomposition, Clifford1QbDecompositionOption):
            decomposition = get_1qb_cliffords_decomposition(single_qubit_gate_decomposition, table=self.table)

        elif isinstance(single_qubit_gate_decomposition, dict):
            # The user might give just a list of CircuitOperations
            decomposition = {
                i: CircuitOperationList(num_qubits=1, table=self.table) for i in range(NUMBER_OF_SINGLE_QUBIT_CLIFFORDS)
            }
            for key, circuit in single_qubit_gate_decomposition.items():
                if not isinstance(circuit, CircuitOperationList):
                    circ = list(circuit)
                    if not circ or isinstance(circ[0], CircuitOperation):
                        new_circ = CircuitOperationList(circ, table=self.table)
                        new_circ.find_qubits()
                        decomposition[key].compose(new_circ, [0])
                    else:
                        raise TypeError("Single qubit decomposition must be a dict of lists of CircuitOperation.")
                else:
                    decomposition[key].compose(circuit, [0])

        else:
            raise TypeError(
                f"The single qubit decomposition is invalid. Provide"
                f" a dictionary of CircuitOperationLists or one of the known options: "
                f"{list(Clifford1QbDecompositionOption)}."
            )

        default_decomposition = get_1qb_cliffords_decomposition(table=self.table)
        is_equivalent = verify_two_decompositions_equivalent(default_decomposition, decomposition)
        if not is_equivalent:
            raise ValueError(
                "Given single qubit gate decomposition is not equivalent to other decompositions"
                " in terms of the produced unitary matrices."
            )
        self._single_qubit_gate_decomposition = decomposition
        self.circuits = {}
        self.identity_sequences = {}

    @property
    def cz_circuit(self):  # noqa: ANN201
        """A circuit used to realize the CZ gate, relevant for 2QB Clifford circuits."""
        return self._cz_circuit

    @cz_circuit.setter
    def cz_circuit(  # noqa: ANN202
        self,
        cz_clifford: CZBasicOption
        | str
        | CircuitOperation
        | CircuitOperationList
        | list[CircuitOperation] = CZBasicOption.CZ_DIRECT,
    ):
        """Produce a circuit containing a single CZ acting on qubit indices 0 and 1."""
        if isinstance(cz_clifford, str):
            cz_clifford = CZBasicOption(cz_clifford)
        if isinstance(cz_clifford, CZBasicOption):
            cz_circ = get_cz_circuit(cz_clifford, self.table)
        elif isinstance(cz_clifford, CircuitOperation):
            cz_circ = CircuitOperationList([cz_clifford], table=self.table)
            cz_circ.find_qubits()
        else:
            cz_circ = CircuitOperationList(cz_clifford, table=self.table)
            cz_circ.find_qubits()

        cz_unitary = cz_circ.get_unitary()
        if not np.allclose(cz_unitary, np.array(np.diag([1, 1, 1, -1]))):
            raise ValueError("The provided operation must implement a CZ.")
        self._cz_circuit = cz_circ
        self.circuits = {}
        self.identity_sequences = {}

    @property
    def interleaved_circuits(self):  # noqa: ANN201
        """A dict of possible interleaved circuits."""
        return self._interleaved_circuits

    @interleaved_circuits.setter
    def interleaved_circuits(  # noqa: ANN202
        self,
        interleaved_circuits: dict[str, CircuitOperationList | Callable] | None = None,
    ):
        """Validate the interleaved circuits and store them."""
        internal_interleaved_circuits = {}
        if interleaved_circuits is None:
            interleaved_circuits = {}
        for key, circuit in interleaved_circuits.items():
            internal_interleaved_circuits[key] = self._resolve_circuit(circuit)
        self._interleaved_circuits = internal_interleaved_circuits
        self.identity_sequences = {}

    def _resolve_circuit(self, circuit: CircuitOperationList | Callable) -> Callable[[int], CircuitOperationList]:
        """Validate a circuit implementing a Clifford and convert it to a callable :math:`f(n)` producing the n copies
        of the circuit.
        """
        error_msg = (
            "Interleaved circuit must be a list of CircuitOperations or"
            " a function f(n) -> list of CircuitOperations, where"
            " n is the number of repeats of the circuit."
        )
        if isinstance(circuit, CircuitOperationList):
            circ = circuit[:]

            def _circ_gen(n: int) -> CircuitOperationList:
                return circ * n  # type: ignore[operator, return-value]

        elif isinstance(circuit, list):
            circ = CircuitOperationList(circuit, table=self.table)
            circ.find_qubits()

            def _circ_gen(n: int) -> CircuitOperationList:
                return circ * n

        elif callable(circuit):
            if (not isinstance(circuit(1), CircuitOperationList)) and (not isinstance(circuit(1)[0], CircuitOperation)):
                raise TypeError(error_msg)
            _circ_gen = circuit

        else:
            raise TypeError(error_msg)

        try:
            get_hash_string_from_clifford_unitary(_circ_gen(1).get_unitary())
        except ValueError as excp:
            raise NotImplementedError("Interleaved circuit must be Clifford") from excp
        return _circ_gen

    def add_interleaved_circuit(self, name: str, circuit: CircuitOperationList | Callable):  # noqa: ANN201
        """Add a new interleaved circuit.

        The interleaved circuit must either be a list of :class:`~iqm.pulse.builder.CircuitOperation` s,
        :class:`~iqm.pulse.circuit_operations.CircuitOperationList`, or a Callable which takes a number of times the
        circuit is to be executed and returns one of the above types.

        Adding a new circuit in this way preserves the caches of circuits and identity sequences stored in
        :attr:`circuits` and :attr:`identity_sequences` respectively, unless a circuit of this name already exist. In
        such a case, it is replaced, and the :attr:`identity_sequences` cache is cleared.

        Args:
            name: The name of the interleaved circuit.
            circuit: The circuit to be added.

        """
        # if overriding something, the identity sequences cache is cleared
        if name in self._interleaved_circuits:
            self.identity_sequences = {}
        self._interleaved_circuits[name] = self._resolve_circuit(circuit)

    def get_size_of_the_group(self) -> int:
        """Get the total number of Cliffords in the group."""
        if self.num_qubits == 1:
            return NUMBER_OF_SINGLE_QUBIT_CLIFFORDS
        if self.num_qubits == 2:
            return TOTAL_NUMBER_OF_CLIFFORDS
        raise NotImplementedError(f"Cliffords for {self.num_qubits} are not implemented yet.")

    def _get_mapping_from_hash_string_to_idx(self) -> dict[str, int]:
        """Generate or look up a mapping between hash strings representing the Clifford action and their index
        in :attr:`circuits`.
        """
        if self.num_qubits == 1:
            hash_table = self.generate_list_of_hash_strings()
            return dict(zip(hash_table, range(len(hash_table))))
        if self.num_qubits == 2:
            try:
                hash_table_path = join(abspath(dirname(__file__)), "clifford_group_2qb_hash_table.txt")
                with open(hash_table_path, encoding="utf-8") as file:
                    hash_table = [line.rstrip("\n") for line in file]
                # Convert the hash table into a dictionary from a hash value to the gate index
                if len(hash_table) == 0:
                    raise ValueError(f"the file containing the 2QB Clifford group hashes, {hash_table_path} is empty")
                return dict(zip(hash_table, range(len(hash_table))))
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"the file containing the 2QB Clifford group hashes was not found in the location {hash_table_path}"
                ) from error
        raise NotImplementedError(f"Cliffords for {self.num_qubits} are not implemented yet.")

    def get_circuit_from_idx(self, idx: int) -> CircuitOperationList:
        """Return a circuit corresponding to Clifford number idx.

        If that circuit was already calculated, simply fetch it. Otherwise, calculate it using the single qubit
        decomposition and the cz circuit.
        """
        circuit = self.circuits.get(idx)
        if circuit is None:
            if idx >= self.get_size_of_the_group() or idx <= -1:
                raise ValueError(f"Clifford index should be between 0 and {self.get_size_of_the_group() - 1}")
            if self.num_qubits == 1:
                circuit = CircuitOperationList(num_qubits=1, table=self.table)
                circuit.compose(self.single_qubit_gate_decomposition[idx], [0])
                circuit.barrier()
            elif self.num_qubits == 2:
                circuit = get_2qb_clifford_circuit_from_index(
                    idx, self.single_qubit_gate_decomposition, self.cz_circuit, self.table
                )
            else:
                raise NotImplementedError(f"Cliffords for {self.num_qubits} are not implemented yet.")
        self.circuits[idx] = circuit
        return circuit

    def get_unitary_from_idx(self, idx: int) -> np.ndarray:
        """Outputs the unitary corresponding to the ``idx``'th Clifford gate of this group.

        Args:
            idx: unique index identifying the Clifford gate.

        Returns:
            numpy array corresponding to the unitary of the clifford gate

        """
        circuit = self.get_circuit_from_idx(idx)
        return circuit.get_unitary()

    def get_idx_of_inverting_clifford(self, net_unitary: np.ndarray) -> int:
        """Outputs the index of the single-qubit clifford gate inverting ``net_unitary`` that should be equal
        to the unitary of one of the Clifford gates.

        The inverting clifford gate is found by first determining its unitary by inverting ``net_unitary``.
        Subsequently, the Pauli transfer matrix corresponding to the inverting unitary is computed and the Pauli
        transfer matrix is converted to the corresponding unique hash string. The clifford gate index corresponding
        to the hash string is found using the look-up table.

        Args:
            net_unitary: np array corresponding to the net unitary of a clifford gate in this group.

        Returns:
            the index of the clifford gate inverting ``net_unitary``.

        """
        inverting_unitary = np.transpose(np.conj(net_unitary))
        hash_string = get_hash_string_from_clifford_unitary(inverting_unitary)
        clifford_index = self.from_hash_to_idx[hash_string]
        return clifford_index

    def generate_list_of_hash_strings(self) -> list[str]:
        """Outputs a list of all the hash strings such that the ``i``'th hash string in the list corresponds
        to the clifford gate with index ``i``.

        Returns:
            list of hash strings.

        """
        hash_list = []
        group_size = self.get_size_of_the_group()
        for idx in range(group_size):
            unitary = self.get_unitary_from_idx(idx)
            hash_string = get_hash_string_from_clifford_unitary(unitary)
            hash_list.append(hash_string)
        return hash_list

    def get_clifford_seq(
        self,
        seed: int,
        gate_sequence_index: int,
        number_of_cliffords: int,
        num_interleaved: int,
        interleaved_circuit_name: str = "none",
    ) -> CircuitOperationList:
        """Return a full identity Clifford sequence.

        Generates or fetches a sequence of Cliffords of specified length and interleaved sequence. The seed is
        the master seed, and the variable gate_sequence_index modifies the seed, so that there are multiple sequences
        of the same characteristics.

        Args:
            seed: A seed used to initialize the random number generator.
            gate_sequence_index: An index whose only role is to change the seed
            number_of_cliffords: The number of cliffords to generate.
            num_interleaved: The number of interleaved circuits
            interleaved_circuit_name: Name of the interleaved circuit. Should exist in :attr:`interleaved_circuits` as
                a key. If it does not, use :meth:`add_interleaved_circuit`.

        Returns:
            A :class:`CircuitOperationList` containing the identity Clifford sequence.

        """
        circuit = self.identity_sequences.get(
            (seed, gate_sequence_index, number_of_cliffords, num_interleaved, interleaved_circuit_name)
        )
        if circuit is None:
            seed_seq = np.random.SeedSequence([seed, gate_sequence_index, number_of_cliffords])
            interleaved = self.interleaved_circuits.get(interleaved_circuit_name)
            if interleaved is None:
                if num_interleaved == 0:
                    interleaved_circuit = None
                else:
                    raise ValueError(
                        f"Required interleaved {interleaved_circuit_name} circuit not registered."
                        f" Use self.add_interleaved_circuit."
                    )
            else:
                interleaved_circuit = interleaved(num_interleaved)
            circuit = generate_identity_clifford_sequence(
                round(number_of_cliffords),
                np.random.default_rng(seed_seq),
                clifford_generator=self,
                interleaved_circuit=interleaved_circuit,
            )
            self.identity_sequences[
                (seed, gate_sequence_index, number_of_cliffords, num_interleaved, interleaved_circuit_name)
            ] = circuit
        return circuit


def generate_random_clifford_sequence(
    number_of_cliffords: int,
    rng: np.random.Generator,
    clifford_generator: CliffordGenerator,
    interleaved_circuit: CircuitOperationList | list[CircuitOperation] | None = None,
    truncation_length: int | None = None,
) -> CircuitOperationList:
    """Generates a random sequence of Clifford gates with ``number_of_cliffords`` random Clifford gates.

    The Cliffords are sampled uniformly either from the single-qubit Clifford group
    or from the two-qubit Clifford group depending on the inputted ``clifford_group``.
    If ``interleaved_circuit`` is provided as an input parameter, the provided list of native instructions
    is interleaved after each random Clifford gate.

    It is also possible to truncate the random Clifford sequence to contain a specified number of native instructions
    by inputting a ``truncation_length``. Note that the value of ``truncation_length`` should be at most equal to
    ``number_of_cliffords`` to ensure that the generated random Clifford sequence can be truncated to the desired
    length.

    Note that the outputted total gate sequence is not appended to any specific total operation, and the end result
    is random.

    Args:
        number_of_cliffords: the number of random Clifford gates in the generated sequence.
        rng: A Numpy random number generator
        clifford_generator: object of class :class:`.CliffordGenerator`.
        interleaved_circuit: circuit-object containing the native instructions that are interleaved after every random
            Clifford gate. If None, the sequence will only contain the random Clifford gates.
        truncation_length: the number of native instructions in the truncated sequence. By default, the sequence is
            not truncated. If you want to truncate a sequence to :math:`N` instructions, set both ``truncation_length``
            and ``number_of_cliffords`` to :math:`N`.

    Returns:
        Quantum circuit implementing the random Clifford sequence.

    """
    clifford_group_size = clifford_generator.get_size_of_the_group()
    first_circuit = clifford_generator.get_circuit_from_idx(0)
    circuit_for_sequence = CircuitOperationList(
        qubits=first_circuit.qubits, table=first_circuit.table
    )  # start with an empty circuit
    # generate a random clifford sequence with given number of cliffords
    for _ in range(number_of_cliffords):
        random_idx = rng.integers(0, clifford_group_size)
        circuit_for_current_clifford = clifford_generator.get_circuit_from_idx(int(random_idx))
        circuit_for_sequence.compose(circuit_for_current_clifford)
        if interleaved_circuit is not None:
            # Append interleaved circuit after each random Clifford gate
            circuit_for_sequence.compose(interleaved_circuit)

    # If desired, truncate the sequence to the given number of native instructions. For the two-qubit clifford group,
    # this implementation is quite wasteful since a single Clifford gate contains on average a large number of
    # native instructions (~10).
    if truncation_length is not None:
        if truncation_length > number_of_cliffords:
            raise ValueError(
                f"truncation_length (= {truncation_length})"
                f" is larger than number_of_cliffords (= {number_of_cliffords})."
            )
        circuit_for_sequence = circuit_for_sequence[:truncation_length]  # type: ignore[assignment]

    return circuit_for_sequence


def generate_identity_clifford_sequence(
    number_of_cliffords: int,
    rng: np.random.Generator,
    clifford_generator: CliffordGenerator,
    interleaved_circuit: CircuitOperationList | list[CircuitOperation] | None = None,
) -> CircuitOperationList:
    """This function generates a sequence with ``number_of_cliffords`` random Clifford gates and appends the random
    gate sequence with one additional Clifford gate in order to turn the total sequence into an identity operation.

    The Cliffords are sampled uniformly either from the single-qubit Clifford group
    or from the two-qubit Clifford group depending on the inputted ``clifford_group``. If ``interleaved_circuit``
    is provided as an input parameter, the provided gates are interleaved after each random Clifford gate.

    Args:
        number_of_cliffords: the number of random Clifford gates in the generated sequence. There will be one
            additional Clifford gate that ensures that the total sequence will correspond to an identity.
        rng: A Numpy random number generator
        clifford_generator: object of class :class:`CliffordGenerator`.
        interleaved_circuit: circuit-object containing the native instructions that are interleaved after every random
            Clifford gate. If None, no interleaved gates are used.

    Returns:
        circuit object containing the native instructions corresponding to the Clifford sequence appended to identity

    """
    circuit_for_the_random_sequence = generate_random_clifford_sequence(
        number_of_cliffords, rng, clifford_generator, interleaved_circuit
    )
    # Let's then find the final gate that will turn the total sequence into an identity operation
    idx_of_final_gate = clifford_generator.get_idx_of_inverting_clifford(circuit_for_the_random_sequence.get_unitary())
    inverted_circuit = circuit_for_the_random_sequence.compose(
        clifford_generator.get_circuit_from_idx(idx_of_final_gate)
    )
    return inverted_circuit


def verify_two_decompositions_equivalent(  # noqa: ANN201
    decomposition0: dict[int, CircuitOperationList], decomposition1: dict[int, CircuitOperationList]
):
    """Check if the two decompositions contain the same unitary in the same order."""
    hashes0 = [get_hash_string_from_clifford_unitary(decomposition0[i].get_unitary()) for i in range(24)]
    hashes1 = [get_hash_string_from_clifford_unitary(decomposition1[i].get_unitary()) for i in range(24)]

    return hashes0 == hashes1
