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

"""Parallel Randomized Benchmarking experiment."""

from __future__ import annotations

from collections.abc import Callable
from enum import IntEnum
from inspect import signature
import logging
from secrets import randbits
from typing import TYPE_CHECKING, Any

from exa.common.errors import ConflictError, NotFoundError
import exa.core as ec
from exa.core import Experiment
from exa.core.experiment.utils.gates_utils import (
    ConstantDelay,
    DoubleMOVE,
    MOVE_CZ_MOVE_Single,
    MOVE_NCZ_MOVE_Composite,
    cz_n_quantum_op,
    id_quantum_op,
)
from exa.core.experiment_definitions import CircuitGenerationFunction, Sweeps
from iqm.pulse.playlist.instructions import Wait
from iqm.pulse.playlist.schedule import Schedule
from iqm.pulse.quantum_ops import QuantumOp
from iqm.station_control.client.qon import locus_str_to_locus
import numpy as np

from .analysis import (
    BIT_FLIP,
    INTERLEAVED_SEQUENCE,
    INTERLEAVED_SEQUENCE_COUNT,
    NO_GATE,
    NUMBER_OF_CLIFFORDS,
    ROOT_SEED,
    SEQUENCE_INDEX,
    analyze_single_group,
)
from .clifford_decomposition_1qb import (
    Clifford1QbDecompositionOption,
    get_average_number_of_operations_1qb_clifford,
)
from .clifford_decomposition_2qb import CZBasicOption
from .clifford_generator import CliffordGenerator
from .default_interleaved_circuits import DEFAULT_INTERLEAVED_GATES

if TYPE_CHECKING:
    from exa.common.qcm_data import ChipTopology
    from iqm.pulse.builder import CircuitOperation
    from iqm.pulse.gate_implementation import GateImplementation
    from iqm.pulse.quantum_ops import QuantumOpTable
    from iqm.station_control.interface.models import RunDefinition


logger = logging.getLogger(__name__)

CUSTOM_SCHEDULING = ec.Parameter("custom_scheduling", "Use RB Custom Scheduling", data_type=ec.DataType.BOOLEAN)


class BitFlipOption(IntEnum):
    """Used for specifying whether the generated Clifford sequences are appended with a bit flip or not."""

    NO_FLIP = 0
    """ No bit flip (:math:`X_{180}`) applied at the end of the RB sequence.
    """
    FLIP = 1
    """ A bit flip (:math:`X_{180}`) applied at the end of the RB sequence.
    """
    BOTH = 2
    """ The RB measurement is first performed without a bit flip (:math:`X_{180}`) followed by
    a measurement with a bit flip at the end of the RB sequence.
    """

    def to_list(self) -> list[bool]:
        """Get the boolean values corresponding to this option.

        Returns: a list of 1-2 boolean values
        """
        if self == BitFlipOption.NO_FLIP:
            return [False]
        if self == BitFlipOption.FLIP:
            return [True]
        return [False, True]


def _get_parallel_group(num_qubits: int, cz_circuit: str) -> ec.ParallelGroup:
    """Find the correct parallel group from number of qubits and depending on whether direct CZ or indirect NNN CZ."""
    if num_qubits == 1:
        return ec.ParallelGroup.SINGLES
    if num_qubits == 2:
        if cz_circuit == CZBasicOption.CZ_DIRECT.name:
            return ec.ParallelGroup.CONNECTED_PAIRS
        if cz_circuit in {CZBasicOption.MOVE_CZ_MOVE.name, CZBasicOption.CQC.name}:
            return ec.ParallelGroup.NNN_PAIRS
    return ec.ParallelGroup.COLORED_GROUPS


def _validate_options_against_gate_definitions(gate_definitions: QuantumOpTable, options: ec.ExperimentOptions) -> None:
    gates_used = set(gate_definitions.keys())
    gates_needed = set()
    if options.clifford_decomposition_name in (  # type: ignore[attr-defined]
        Clifford1QbDecompositionOption.EPSTEIN_2014.name,
        Clifford1QbDecompositionOption.EPSTEIN_2014_WITH_I_X90_Y90.name,
    ):
        gates_needed.add("prx")
    elif options.clifford_decomposition_name in (  # type: ignore[attr-defined]
        Clifford1QbDecompositionOption.EFFICIENT_UNITARY_VIRTUAL_Z.name,
        Clifford1QbDecompositionOption.EFFICIENT_UNITARY_VIRTUAL_Z_90.name,
    ):
        gates_needed.add("u")
        gates_needed.add("rz")
    if options.cz_circuit in {CZBasicOption.CZ_DIRECT.name, CZBasicOption.CQC.name}:  # type: ignore[attr-defined]
        gates_needed.add("cz")
    elif options.cz_circuit == CZBasicOption.MOVE_CZ_MOVE.name:  # type: ignore[attr-defined]
        gates_needed.add("cz")
        gates_needed.add("move")

    diff = gates_needed - gates_used
    if diff:
        logger.warning(
            "The following operations: %s, are missing from the experiment's gate definitions, but are needed"
            " for it to execute correctly with the current options. Either change the options for clifford"
            " decomposition name and/or cz circuit, or add these gates, for example by including them in"
            " the 'gates_used' section of the configuration file.",
            diff,
        )


def _get_interleaved_sequence_counts(
    interleaved: bool,
    all_interleaved_sequences: list[str] | str,
    all_interleaved_sequence_counts: list[int] | int,
) -> tuple[list[int], list[str]]:
    """Decide what gates and how many times to interleave based on the options."""
    counts_type_error = "The option 'all_interleaved_sequence_counts' needs to be an int or a list of ints."
    sequence_counts = []
    sequences = []
    if interleaved:
        if isinstance(all_interleaved_sequences, str):
            if isinstance(all_interleaved_sequence_counts, int):
                sequence_counts = [all_interleaved_sequence_counts]
                sequences = [all_interleaved_sequences]
            elif isinstance(all_interleaved_sequence_counts, list):
                sequence_counts = all_interleaved_sequence_counts
                sequences = [all_interleaved_sequences] * len(all_interleaved_sequence_counts)
            else:
                raise TypeError(counts_type_error)
        elif isinstance(all_interleaved_sequences, list):
            if isinstance(all_interleaved_sequence_counts, int):
                sequence_counts = [all_interleaved_sequence_counts] * len(all_interleaved_sequences)
                sequences = all_interleaved_sequences
            elif isinstance(all_interleaved_sequence_counts, list):
                if len(all_interleaved_sequences) != len(all_interleaved_sequence_counts):
                    raise ValueError(
                        "If the arguments 'all_interleaved_sequences' and 'all_interleaved_sequence_counts' are"
                        " lists, they have to either both be empty, or have the same length."
                        f" Here the first has length {len(all_interleaved_sequences)}"
                        f" and the other {len(all_interleaved_sequence_counts)}."
                    )
                sequence_counts = all_interleaved_sequence_counts
                sequences = all_interleaved_sequences
            else:
                raise TypeError(counts_type_error)
        else:
            raise TypeError("The option 'all_interleaved_sequences' needs to be an string or a list of strings.")
    return sequence_counts, sequences


def get_default_sweeps_rb(  # noqa: PLR0913
    group: tuple[str, ...],
    chip_topology: ChipTopology,
    settings: ec.SettingNode,
    cliffords_max: int,
    cliffords_count: int,
    number_of_sequences: int,
    interleaved: bool,
    all_interleaved_sequences: list[str] | str,
    all_interleaved_sequence_counts: list[int] | int,
) -> Sweeps:
    """Defines the default sweeps for a parallel 2QB RB experiment (all are so-called "circuit sweeps").

    The default sweeps are as follows:

    1. The innermost sweep is the interleaved sweep. It consists of two sweeps, over interleaved_sequence and
       interleaved_sequence_count. They have to be the same length. The interleaved sequence is the name
       of the interleaved circuit or gate, and the count is how many times it is repeated. The first gate is "none",
       and the first count is 0, i.e. the baseline standard experiment.
    2. Sweep over :const:`.NUMBER_OF_CLIFFORDS`, corresponding to varying the number of random Clifford gates
       in the sequence.
    3. Sweep over :const:`.SEQUENCE_INDEX`, corresponding to different random RB sequences.
       The number of different sequences is dictated by :attr:`.options.number_of_sequences`.

    Args:
        group: Qubits for which to create sweeps, here they do nothing as the sweeps are qubit-independent.
        chip_topology: Topology of the chip, not needed here.
        settings: Full settings tree, not needed.
        cliffords_max: Maximum number of Cliffords in the longest experiment.
        cliffords_count: Number of points in the Clifford number sweep.
        number_of_sequences: Number of different random sequences of the same properties.
        interleaved: Whether to make the interleaved sweep at all.
        all_interleaved_sequences: string or list of strings, the names of all interleaved sequences used in this
            run. They come from experiment.clifford_generator.interleaved_circuits
        all_interleaved_sequence_counts: int or list of ints. Number of times each interleaved sequence is repeated

    Returns:
        A list of three default sweeps.

    """
    cliffords = np.unique(np.geomspace(1, cliffords_max, cliffords_count, dtype=int))

    sweeps: Sweeps = [
        ec.Sweep(parameter=NUMBER_OF_CLIFFORDS, data=list(cliffords)),
        ec.Sweep(parameter=SEQUENCE_INDEX, data=np.arange(number_of_sequences)),
    ]
    sequence_counts, sequences = _get_interleaved_sequence_counts(
        interleaved, all_interleaved_sequences, all_interleaved_sequence_counts
    )

    sequence_counts = [0] + sequence_counts
    sequences = [NO_GATE] + sequences
    count_sweep = ec.Sweep(parameter=INTERLEAVED_SEQUENCE_COUNT, data=sequence_counts)
    sequence_sweep = ec.Sweep(parameter=INTERLEAVED_SEQUENCE, data=sequences)
    sweeps.insert(0, (sequence_sweep, count_sweep))
    return sweeps


def add_central_component_to_double_move(chip_topology: ChipTopology, settings: ec.SettingNode) -> None:
    """Adds default value for the ``routing_locus`` parameter of the ``DoubleMOVE`` composite gate."""
    if "id" not in settings.gates.subtrees or "move_move" not in settings.gates.id.subtrees:
        return

    for locus_str, node in settings.gates.id.move_move.child_nodes:
        if node.routing_locus.value is None:
            neighbours = chip_topology.get_neighbor_locus_components([locus_str])

            if neighbours:
                if len(neighbours) > 1:
                    logger.warning(
                        "%s has %s neighbours; assigning an arbitrary routing locus.",
                        locus_str,
                        len(neighbours),
                    )
                node.routing_locus = next(iter(neighbours))


def add_routing_locus_for_move_cz_move(
    chip_topology: ChipTopology, settings: ec.SettingNode, gate_name: str = "cz_n"
) -> None:
    """Adds default value for the ``routing_locus`` parameter of the ``MOVE_NCZ_MOVE_Composite`` gate."""
    if gate_name not in settings.gates.subtrees or "move_cz_move" not in settings.gates[gate_name].subtrees:
        return

    for locus_str, node in settings.gates[gate_name].move_cz_move.child_nodes:
        if node.routing_locus.value is None:
            locus = locus_str_to_locus(locus_str)
            neighbors = [chip_topology.get_neighbor_locus_components([c]) for c in locus]
            common_neighbors = set.intersection(*neighbors)

            if common_neighbors:
                if len(common_neighbors) > 1:
                    logger.warning(
                        "%s has %s common neighbours; assigning an arbitrary routing locus.",
                        locus_str,
                        len(common_neighbors),
                    )
                node.routing_locus = next(iter(common_neighbors))


class RandomizedBenchmarkingOptions(ec.ExperimentOptions):
    """Options specific to a standard randomized benchmarking experiment."""

    number_of_qubits: int = 1
    """Size of the Clifford, number of qubits in parallel group. Only 1 or 2 are supported."""
    number_of_sequences: int = 50
    """Number of different Clifford sequences (for each sequence length)."""
    cliffords_max: int = 1500
    """Maximum number of Cliffords in a sequence."""
    cliffords_count: int = 15
    """Length of the number of Cliffords sweep. The sweep is a geometric progression of numbers
    starting from 1 and ending at ``cliffords_max`` (values rounded down to the nearest integer)."""
    seed: int | None = None
    """Seed for initializing the random number generator that is used to construct the random Clifford sequences.
    If set ``None``, a random value will be generated. Unless the seeds of some set of qubits are aligned with options
    ``same_seed_for`` or ``same_seed_for_other_qubits``, each qubit will reveive a different seed, but when a fixed
    value of this option is used, the generated seeds will always be the same between different runs."""
    same_seed_for: list[list[tuple[str, ...]]] = []
    """Allows one to set the same seed for a group of qubits. The received seed will be the group's contents (the qubit
    names concatenated) encoded as an integer added to the default seed value determined via the option ``seed``."""
    same_seed_for_other_qubits: bool = True
    """Utility option for easily toggling the same seed for all qubits. If False, new Clifford sequences will be
    computed for each qubit. This affects all qubit not specifically listed in ``same_seed_for``."""
    clifford_decomposition_name: str = Clifford1QbDecompositionOption.EPSTEIN_2014.name
    """Decomposition option indicating which clifford gate decomposition is used to express the Clifford
    gates in terms of native gates. By default, we use the efficient clifford decomposition provided in
    :cite:Epstein_2014, in which one Clifford gate contains on average 1.875 native microwave pulses."""
    cz_circuit: str = CZBasicOption.CZ_DIRECT.name
    """Which cz_circuit to use, if any. Irrelevant for single qubit gates."""
    interleaved: bool = True
    """Whether to run an interleaved experiment or standard RB. If set ``False``, the ``interleaved_gates`` option
    has no effect, and if set ``True`` the ``bit_flip_option`` has no effect."""
    bit_flip_option: BitFlipOption = BitFlipOption.NO_FLIP
    """Option specifying whether the generated Clifford sequences are appended with a bit flip or not."""
    gates_per_clifford: list[float] = [1.0, 0.0]
    """Average number of single qubit gates per single qubit Clifford. First number is microwave gates, PRX or U, second
    Z rotations. Used to calculate the PRX/U fidelity from Clifford fidelity, or throw a warning if the RZ contribution
    to the decomposition is not 0."""
    all_interleaved_sequence_counts: list[int] | int = []
    """Number of times each interleaved sequence is repeated. It needs to be a single number or the same length as
    :attr:`all_interleaved_sequences`. """
    all_interleaved_sequences: list[str] | str = []
    """Names of interleaved sequences to execute. It needs to be either a single string or the same length as option
    ``all_interleaved_sequence_counts``. The allowed sequence names are defined in
    :attr:`~exa.experiments.randomized_benchmarking.default_interleaved_circuits.DEFAULT_INTERLEAVED_GATES`.
    You can also define and use your own sequences as documented in :class:`RandomizedBenchmarking`."""
    custom_scheduling: bool = False
    """Whether to use faster RB-specific scheduling instead of the general scheduling algorithm. The Clifford sequence
    TimeBoxes are prescheduled with minimal RB-specific assumptions. However, the assumptions made will not hold for
    more complicated interleaved gates (e.g. those that include Flux/Drive pulses outside the locus)."""


class RandomizedBenchmarking(Experiment):
    r"""Randomized benchmarking (RB) experiment for single-qubit and two-qubit gates.

    The class can be used to execute both single-qubit standard RB and interleaved RB experiments.

    The standard RB experiment can be used to measure the average gate fidelity of a Clifford gate set.
    Each of the Clifford gates is decomposed into single qubit gates and some implementation of a CZ gate, using
    variable number of gates, which means that in general the Cliffords do not all have the same duration.
    In the RB experiment, a random sequence of a given number of Clifford gates is
    generated and additional Clifford gates are added to the end of the sequence in order to ensure that
    the total sequence mathematically corresponds to either an identity operation or a bit flip
    (:attr:`RandomizedBenchmarkingOptions.bit_flip_option` can be used to control this).
    According to theory, the excited state probability at the end of the
    RB sequence decays exponentially as a function of the number of Clifford gates since averaging over the different
    Clifford gates effectively depolarizes the noise of the gates. The decay rate of the exponential fit can be used to
    compute the average fidelity per Clifford gate, which in the single-qubit case can be further
    used to estimate the average fidelity per single-qubit gate used to implement the Cliffords.

    The interleaved RB experiment can be used to measure the fidelity of an individual Clifford gate.
    In the interleaved RB experiment, one first performs a standard RB experiment and determines the effective
    depolarization probability averaged across the whole Clifford group. Subsequently, one performs
    a modified RB experiment, in which one interleaves the Clifford gate of interest after each random Clifford gate and
    determines the effective depolarization probability corresponding to the modified sequence in a similar fashion.
    By comparing the two depolarization probabilities, one can then estimate the fidelity of the interleaved Clifford.

    For more information on RB, see, e.g., :cite:`Magesan_2011` or :cite:`Epstein_2014`.

    This class inherits from :class:`.Experiment`, but in addition introduces its own properties and
    methods. This is an exception and should not be done with other :class:`.Experiment` subclasses without
    a good reason. The purpose of these is to enable greatly increased flexibility with constructing Clifford
    sequences for manual usage. They enable setting any single qubit decomposition, cz circuit and interleaved gates.

    The first additional attribute is the :class:`.CliffordGenerator` object stored in :attr:`clifford_generator`.
    This object is a factory of Clifford identity sequences and stores everything that is needed to make one. Its
    attribute :attr:`CliffordGenerator.interleaved_circuits` is a dictionary of the circuits which are allowed to be
    interleaved as gates in this experiment.

    The :class:`.CliffordGenerator` is initialized using the contents of
    :attr:`RandomizedBenchmarkingOptions.number_of_qubits`,
    :attr:`RandomizedBenchmarkingOptions.clifford_decomposition_name`,
    :attr:`RandomizedBenchmarkingOptions.cz_circuit`
    and the static ``DEFAULT_INTERLEAVED_GATES`` dictionary.
    Every time one of those is changed, it needs to be refreshed. If using
    options to change, one needs to call :meth:`get_settings` to refresh the generator. This also happens
    automatically when running, so it only causes a problem when changing the number of qubits.

    Using experiment options, it is only possible to set one of the 4 standard single qubit Clifford decompositions
    and one of the 2 standard CZ circuits: direct CZ or MOVE-CZ-MOVE. To set a custom single qubit decomposition,
    use :meth:`set_single_qubit_decomposition`, and to set a CZ circuit, use :meth:`set_cz_circuit`. Using either of
    these options also refreshes the generator, but a corresponding option will be set to 'custom'.

    To add an interleaved circuit/gate, use one of three available methods:

    1. :meth:`add_interleaved_circuit`: Use this to add a circuit made of CircuitOperations as an interleaved
        sequence.
    2. :meth:`add_interleaved_gate`: Use this to add a gate, with specific name and implementation,
        as an interleaved sequence.
    3. :meth:`add_interleaved_circuit_generation_function`: Use this to create a new
        temporary gate, executing the given circuit generation function in MQE format, as an interleaved sequence.

    After adding them, the name will appear in :attr:`clifford_generator.interleaved_sequences`, and it can be used
    in the experiment by adding the name to the list in :attr:`RandomizedBenchmarkingOptions.all_interleaved_sequences`.
    """

    name = "randomized_benchmarking"
    default_label = "Randomized Benchmarking"

    default_options = RandomizedBenchmarkingOptions(readout_mode="counter")

    default_sweep_generation_function = staticmethod(get_default_sweeps_rb)

    default_analyze_function = staticmethod(analyze_single_group)

    def setup_additional_init_properties(self) -> None:
        """Construct the Clifford generator."""
        # register some additional gates
        if "move" in self.gate_definitions:
            self.register_gate_implementation(id_quantum_op.name, "move_move", DoubleMOVE, True, id_quantum_op)
            self.register_gate_implementation(id_quantum_op.name, "wait", ConstantDelay, False)
            if "cz" in self.gate_definitions:
                self.register_gate_implementation(
                    cz_n_quantum_op.name, "move_cz_move", MOVE_NCZ_MOVE_Composite, True, cz_n_quantum_op
                )
                self.register_gate_implementation("cz", "move_cz_move", MOVE_CZ_MOVE_Single)
        else:
            self.register_gate_implementation(id_quantum_op.name, "wait", ConstantDelay, True, id_quantum_op)

        self.parallel_group = _get_parallel_group(self.options.number_of_qubits, self.options.cz_circuit)  # type: ignore[attr-defined]

        self._number_of_qubits = self.options.number_of_qubits  # type: ignore[attr-defined]

        self._clifford_decomposition_name = self.options.clifford_decomposition_name  # type: ignore[attr-defined]

        self._cz_circuit = self.options.cz_circuit  # type: ignore[attr-defined]

        _validate_options_against_gate_definitions(self.gate_definitions, self.options)

        self.clifford_generator = CliffordGenerator(
            self.options.number_of_qubits,  # type: ignore[attr-defined]
            Clifford1QbDecompositionOption[self._clifford_decomposition_name],
            CZBasicOption[self._cz_circuit],
            DEFAULT_INTERLEAVED_GATES,  # type: ignore[arg-type]
            self.gate_definitions,
        )
        self.options.gates_per_clifford = list(  # type: ignore[attr-defined]
            get_average_number_of_operations_1qb_clifford(self.clifford_generator.single_qubit_gate_decomposition)
        )

    def _refresh_generator(self) -> bool:
        """Check if the Clifford generator should be modified or recreated.

        If the user modifies the options, they don't affect the generator directly. The generator stores the options
        in a different format, which is not serializable or meant to be saved. Check if the private attributes agree
        with the options and if yes, do nothing. If they disagree, either change the generator or recreate it.

        This only supports the basic options for single qubit decomposition and CZ circuit. If a custom decomposition
        has been set, the generator has already been refreshed and does not need to be refreshed again.

        Use :meth:`set_single_qubit_decomposition` to set the single qubit Clifford decomposition to a custom
        dictionary and :meth:`set_cz_circuit` to set a custom CZ circuit.
        """
        refreshed = False
        _validate_options_against_gate_definitions(self.gate_definitions, self.options)
        if self._clifford_decomposition_name != self.options.clifford_decomposition_name:  # type: ignore[attr-defined]
            self._clifford_decomposition_name = self.options.clifford_decomposition_name  # type: ignore[attr-defined]
            try:
                self.clifford_generator.single_qubit_gate_decomposition = Clifford1QbDecompositionOption[
                    self._clifford_decomposition_name
                ]
            except KeyError as exception:
                raise KeyError(
                    "Invalid options.clifford_decomposition_name. Set one of"
                    f" {[option.name for option in Clifford1QbDecompositionOption]} and call get_settings again."
                ) from exception
            self.options.gates_per_clifford = list(  # type: ignore[attr-defined]
                get_average_number_of_operations_1qb_clifford(self.clifford_generator.single_qubit_gate_decomposition)  # type: ignore[arg-type]
            )
            refreshed = True

        if self._cz_circuit != self.options.cz_circuit:  # type: ignore[attr-defined]
            self._cz_circuit = self.options.cz_circuit  # type: ignore[attr-defined]
            self.parallel_group = _get_parallel_group(self.options.number_of_qubits, self.options.cz_circuit)  # type: ignore[attr-defined]

            try:
                self.clifford_generator.cz_circuit = CZBasicOption[self._cz_circuit]
            except KeyError as exception:
                raise KeyError(
                    "Invalid options.cz_circuit. Set one of"
                    f" {[option.name for option in CZBasicOption]} and call get_settings again."
                ) from exception
            refreshed = True

        if self._number_of_qubits != self.options.number_of_qubits:  # type: ignore[attr-defined]
            self._number_of_qubits = self.options.number_of_qubits  # type: ignore[attr-defined]
            self.parallel_group = _get_parallel_group(self.options.number_of_qubits, self.options.cz_circuit)  # type: ignore[attr-defined]
            self.clifford_generator = CliffordGenerator(
                self.options.number_of_qubits,  # type: ignore[attr-defined]
                Clifford1QbDecompositionOption[self._clifford_decomposition_name],
                CZBasicOption[self._cz_circuit],
                self.clifford_generator.interleaved_circuits,
                self.gate_definitions,
            )
            refreshed = True
        return refreshed

    def update_settings(self, qubits: list[str], couplers: list[str], settings: ec.SettingNode) -> None:
        """Refresh the generator on setting creation.

        This maintains the abstraction that options can affect things until the settings are created, but afterward
        modifying them is allowed to do nothing.

        In addition, we set a default central element for the composite gate cz_n implemented as move-ncz-move.
        """
        self._refresh_generator()

    def get_default_circuit_settings(self) -> list[ec.Setting]:
        """Returns the default circuit settings for a Randomized Benchmarking experiment.

        The settings ``gate_sequence_index`` and ``number_of_cliffords`` define the random sequences of Cliffords
        in the circuit, and ``bit_flip`` determines whether these sequences add up to an identity or an X_180 gate.
        The interleaved gate used is defined by `interleaved_sequence``.

        If a non-empty value is assigned to
        :attr:`.options.seed`, this value will be used in generating the random seeds required for the Clifford
        sequences, Otherwise, a random value is generated (once per the call of :meth`get_settings`). In both cases,
        the seed value will be stored in the setting ``root_seed`` so that exact same experiment can be replicated.

        Returns:
             The circuit settings.

        """
        root_seed = self.options.seed or randbits(32)  # type: ignore[attr-defined]
        bit_flip = self.options.bit_flip_option == BitFlipOption.FLIP  # type: ignore[attr-defined]
        return [
            ec.Setting(SEQUENCE_INDEX, 0),
            ec.Setting(NUMBER_OF_CLIFFORDS, 1),
            ec.Setting(BIT_FLIP, bit_flip),
            ec.Setting(INTERLEAVED_SEQUENCE, NO_GATE),
            ec.Setting(INTERLEAVED_SEQUENCE_COUNT, 0),
            ec.Setting(ROOT_SEED, root_seed),
            ec.Setting(CUSTOM_SCHEDULING, self.options.custom_scheduling),  # type: ignore[attr-defined]
        ]

    def get_default_circuit_generation_function(self) -> CircuitGenerationFunction:  # noqa: PLR0915
        """Returns the Randomized Benchmarking circuit generation function.

        The function creates a schedule of a random sequence of Cliffords (the length of the sequence being
        ``number_of_cliffords``). The index of the sequence is given as the argument ``gate_sequence_index``. If the
        value of ``bit_flip`` is set as ``True``, the random Clifford sequences will add up to an X_180 gate to all
        qubits instead of identity. Interleaved randomized benchmarking is performed if ``interleaved_sequence`` is
        other than ``ref``. It can take values from the keys of the dictionary stored in the experiment attribute
        ``.interleaved_circuits``. To add more interleaved sequences, use one of the methods
        :meth:`add_interleaved_circuit`, :meth:`add_interleaved_gate` or
        :meth:`add_interleaved_circuit_generation_function`.

        The random seeds behave as explained in :class:`.RandomizedBenchmarkingOptions`.
        """
        options = self.options
        generator = self.clifford_generator

        def randomized_benchmarking_circuit(  # noqa: PLR0912, PLR0913, PLR0915
            group: tuple[str, ...],
            builder: ec.ScheduleBuilder,
            gate_sequence_index: int,
            number_of_cliffords: int,
            bit_flip: bool,
            interleaved_sequence: str,
            interleaved_sequence_count: int,
            root_seed: int,
            custom_scheduling: bool,
        ) -> ec.TimeBox:
            """Defines the circuit for Randomized Benchmarking using timeboxes."""
            # Figure out seed
            group_seed = next((str(g) for g in options.same_seed_for if group in g), None)  # type: ignore[attr-defined]
            if group_seed is not None:
                seed = int.from_bytes(group_seed.encode(), "little") + root_seed
            elif not options.same_seed_for_other_qubits:  # type: ignore[attr-defined]
                seed = int.from_bytes(str(group).encode(), "little") + root_seed
            else:
                seed = root_seed

            circuit = generator.get_clifford_seq(
                seed,
                int(gate_sequence_index),
                int(number_of_cliffords),
                int(interleaved_sequence_count),
                interleaved_sequence,
            )
            locus_mapping = dict(zip(circuit.qubits, group))

            if not custom_scheduling:
                # instead of calling circuit.map_loci(list(group)), the circuit is mapped directly in the builder
                boxes = [builder.circuit_to_timebox(circuit, locus_mapping=locus_mapping)]

                if bit_flip:
                    for qubit in group:
                        boxes.extend([builder.get_implementation("prx", [qubit])(np.pi, 0)])
                return ec.TimeBox.composite(boxes, scheduling=ec.SchedulingStrategy.ALAP)

            # pre-schedule the Clifford-sequences for faster compilation
            schedule = Schedule()
            control_channels = builder.get_control_channels(
                tuple(group) + tuple(builder.chip_topology.get_connecting_couplers(group))
            )
            schedule.add_channels(control_channels)
            durations = dict.fromkeys(control_channels, 0)
            implementations: dict[tuple, Any] = {}
            max_duration = 0
            needs_padding = False
            for op in circuit:
                if op.name != "barrier":
                    mapped_locus = (
                        tuple(locus_mapping.get(qubit, qubit) for qubit in op.locus) if locus_mapping else op.locus
                    )
                    if (op.name, mapped_locus) in implementations:
                        factory = implementations[(op.name, mapped_locus)]
                    else:
                        factory = builder.get_implementation(op.name, mapped_locus, op.implementation)
                        implementations[(op.name, mapped_locus)] = factory
                    box = factory(**op.args)

                    child_schedule = builder.resolve_timebox(box, neighborhood=0) if not box.atom else box.atom  # type: ignore[union-attr]
                    if len(mapped_locus) == 1:  # 1 QB drive operation
                        needs_padding = True
                        drive_name = f"{mapped_locus[0]}__drive.awg"
                        for inst in child_schedule[drive_name]:
                            schedule[drive_name]._instructions.append(inst)
                            durations[drive_name] += inst.duration
                        max_duration = max(durations[f"{q}__drive.awg"] for q in group)
                    elif len(mapped_locus) == 2:
                        for channel, seg in child_schedule.items():
                            if channel in schedule:
                                if needs_padding and durations[channel] <= max_duration:
                                    schedule[channel]._instructions.append(Wait(max_duration - durations[channel]))
                                    durations[channel] = max_duration
                                for inst in seg:
                                    schedule[channel]._instructions.append(inst)
                                    durations[channel] += inst.duration
                        needs_padding = False
                        max_duration = durations[f"{mapped_locus[0]}__drive.awg"]
                elif needs_padding:  # barrier => pad all channels when needed
                    for channel, seg in schedule.items():
                        if durations[channel] <= max_duration:
                            seg._instructions.append(Wait(max_duration - durations[channel]))
                            durations[channel] = max_duration
                    needs_padding = False

            max_duration = max(sum(inst.duration for inst in schedule[c]._instructions) for c in control_channels)

            for _, seg in schedule.items():  # noqa: PERF102
                seg._duration = max_duration
            seq_box = ec.TimeBox.atomic(schedule, locus_components=group, label=f"Clifford sequence on {group}")

            if not bit_flip:
                return seq_box
            boxes = [seq_box]
            for qubit in group:
                boxes.append(builder.get_implementation("prx", [qubit])(np.pi, 0))
            return ec.TimeBox.composite(boxes)

        return randomized_benchmarking_circuit

    def set_single_qubit_decomposition(self, single_qubit_decomposition: dict[int, ec.CircuitOperationList]) -> None:
        """Set a custom single qubit gate decomposition.

        Should only be used if the Clifford decomposition not one of the :class:`.Clifford1QbDecompositionOptions`. In
        case it's either of these, use experiment options instead of this method. It is still possible to set the
        single qubit gate decomposition to one of the defaults using this method, but it will not be documented in
        :class:`.ExperimentOptions`. The option 'clifford_decomposition_name' is set to ``'custom'`` if this method is
        used. Using this method refreshes the :class:`.CliffordGenerator` and removes all the stored identity sequences.

        Args:
            single_qubit_decomposition: Dictionary, with integer keys 0-23, and values corresponding to the exact

        """
        self._clifford_decomposition_name = "custom"
        self.options.clifford_decomposition_name = self._clifford_decomposition_name  # type: ignore[attr-defined]
        # the generator has a setter method which verifies and validates things
        self.clifford_generator.single_qubit_gate_decomposition = single_qubit_decomposition
        self.options.gates_per_clifford = list(  # type: ignore[attr-defined]
            get_average_number_of_operations_1qb_clifford(self.clifford_generator.single_qubit_gate_decomposition)
        )

    def set_cz_circuit(
        self,
        cz_circuit: CircuitOperation | ec.CircuitOperationList | list[CircuitOperation],
    ) -> None:
        """Set a custom cz_circuit.

        Should only be used if the cz circuit is somehow complicated, and is not one of the two basic options,
        which are: default CZ implementation, or MOVE-CZ-MOVE sandwich. In case its either of these two,
        use experiment options instead of this method. It is still possible to set the cz_circuit to one of the
        defaults using this method, but it will not be documented in :class:`.ExperimentOptions`. The option
        'cz_circuit' is set to 'custom' if this method is used. Using this method refreshes the
        :class:`.CliffordGenerator` and removes all the stored identity sequences.

        Args:
            cz_circuit: a circuit implementing a CZ gate

        """
        self._cz_circuit = "custom"
        self.options.cz_circuit = self._cz_circuit  # type: ignore[attr-defined]
        # the generator has a setter method which verifies and validates things
        self.clifford_generator.cz_circuit = cz_circuit

    def add_interleaved_circuit(self, name: str, circuit: ec.CircuitOperationList | Callable) -> None:
        """Add a new interleaved circuit.

        The interleaved circuit must either be a list of :class:`.CircuitOperation` s, :class:`.CircuitOperationList`,
        or a Callable which takes a number of times the circuit is to be executed and returns one of the above types.

        Adding a new circuit in this way preserves the memory of circuits and identity sequences.

        Args:
            name: The name of the interleaved circuit.
            circuit: The circuit to be added.

        """
        self.clifford_generator.add_interleaved_circuit(name, circuit)

    def add_interleaved_gate(self, name: str, implementation: str | None, *args) -> None:
        """Construct an interleaved circuit from a known gate and implementation.

        Makes a circuit from the provided gate name and implementation name, as long as it already is
        in :attr:`gate_definitions`. Then adds this as an interleaved option to the Clifford generator, under the name
        `name.implementation`.
        The locus will be set to QB1, QB2, ... in order, based on the gate's arity. If you need something more fancy,
        make it yourself and use :meth:`add_interleaved_circuit` directly.

        Args:
            name: Name of the gate.
            implementation: Name of the implementation. If None the default implementation is used.
            args: Any arguments the gate needs.

        """
        arity = self.gate_definitions[name].arity

        circuit = ec.CircuitOperationList(num_qubits=arity, table=self.gate_definitions)
        circuit.add_op(name, list(np.arange(arity)), *args, impl_name=implementation)
        interleaved_name = name + "." + implementation if implementation else name
        self.clifford_generator.add_interleaved_circuit(interleaved_name, circuit)

    def add_interleaved_gate_implementation(
        self,
        name: str,
        unitary: np.ndarray,
        implementation: type[GateImplementation],
    ) -> None:
        """Construct an interleaved circuit from a custom GateImplementation.

        This method should only be used as a last resort! Before you use it, try:

        1. Making the circuit you want to interleave from standard gates using :class:`.CircuitOperationList`,
           and adding it to the interleaved circuits using :meth:`add_interleaved_circuit`.

        2. Registering your gate more permanently via global or local gate definitions.

        The gate arity is calculated from the provided unitary, as log2(dimension of the unitary). This ensures the
        unitary can actually be benchmarked with this experiment.

        The locus mapping for this temporary gate are all permutations of computational elements on the chip of the size
        corresponding to the gate arity. This will include computational resonators and all elements with drive.
        You should not however try using computational resonator as a part of the locus for randomized benchmarking,
        as it is not possible to perform single qubit gates on it.

        ``implementation._call`` can have one parameter in addition to ``self``, and it must be ``n``.
        The unitary matrix corresponding to
        calling the function with :math:`n > 1` must be consistent with :math:`U(n) = U^n`, in other words it must
        correspond to executing some gate n times somehow.

        The created gate and implementation is temporary, which means the analysis will not remember what it actually
        was. It will only know the name. This should be used for research purposes, with clear lab book describing
        what was done.

        Args:
            name: Name of the temporary new gate.
            unitary: Unitary matrix of the new gate.
            implementation: Implementation of the new gate.

        """
        sig = list(signature(implementation._call).parameters.items())
        params = {k: v.annotation for k, v in sig[1:]}  # remove "self"
        # assuming the gate operates on qubits
        arity = round(np.log2(unitary.shape[0]))

        if not params:

            def _unitary_function() -> np.ndarray:
                return unitary
        elif sig[1][0] == "n":

            def _unitary_function(n: int) -> np.ndarray:  # type: ignore[misc]
                return np.linalg.matrix_power(unitary, n)
        else:
            raise ValueError("Bad signature for _call.")

        op = QuantumOp(
            name,
            arity=arity,
            params=params,
            unitary=_unitary_function,
            symmetric=implementation.symmetric,  # FIXME op can be symmetric even if impl is not
        )
        impl_name = name + "_impl"

        self.register_gate_implementation(name, impl_name, implementation, set_as_default=True, quantum_op=op)

        # Here we rely on mutability of self.gate_definitions, it was passed to be self.clifford_generator.table,
        # and from there will be used to construct circuits and calculate unitaries, so it must include the above,
        # but because it is mutable, it already should.

        def _interleaved_circuit(n: int) -> ec.CircuitOperationList:
            circuit = ec.CircuitOperationList(num_qubits=arity, table=self.gate_definitions)
            if params:
                circuit.add_op(name, list(np.arange(arity)), n, impl_name=impl_name)
                return circuit
            circuit.add_op(name, list(np.arange(arity)), impl_name=impl_name)
            return circuit * n

        self.clifford_generator.add_interleaved_circuit(name, _interleaved_circuit)

    def make_final_mutations(self, run: RunDefinition) -> None:
        """Serialize the used interleaved circuits to use in analysis.

        Goes through the interleaved circuit sweep, and for each element which is not NO_GATE, saves the content of
        the interleaved circuit inside the run definition to be accessible later.

        Args:
            run: Run definition in which the circuits are stored.

        """
        # find the sweep over sequence names
        res_key = list(run.hard_sweeps.keys())[0]
        for sweep in run.hard_sweeps[res_key]:
            if sweep[0].parameter.name == "interleaved_sequence":
                break
        else:
            raise NotFoundError("Could not find the sweep over interleaved sequences.")
        sequences = sweep[0].data
        sequence_counts = sweep[1].data
        interleaved_sequences = {}
        for sequence, count in zip(sequences, sequence_counts):
            if sequence == NO_GATE:
                continue
            seq_circ = self.clifford_generator.interleaved_circuits[sequence]
            interleaved_sequences[f"{sequence}__{count}"] = [
                [operation.name, list(operation.locus), operation.args, operation.implementation]
                for operation in seq_circ(count)
            ]
        run.options["interleaved_sequences"] = interleaved_sequences

        if self._refresh_generator():
            raise ConflictError(
                "Experiment options do not correspond to the state of the Clifford Generator."
                " Aborting the run. To avoid this, call .get_settings() just before running or do not pass"
                " custom settings to the run."
            )
