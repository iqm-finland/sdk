# Copyright 2022 IQM Quantum Computers Oyj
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

"""Tests for pulse-level global folding used by ZNE."""

import cmath
from collections import Counter
import math
import warnings

from iqm.error_reduction_tools.twirling.twirling_api import rot_string_for
from iqm.error_reduction_tools.utils.circuit_utils import TwirledCircuit
from iqm.error_reduction_tools.zne.zne_modifiers import (
    ACHIEVED_SCALE_FACTOR_KEY,
    fold_global_pulse,
    invert_pulse_operation,
    invert_pulse_operations,
)
import numpy as np
import pytest

from iqm.pulse import Circuit as PulseCircuit
from iqm.pulse import CircuitOperation

from .helpers import PARTIAL_FOLD_WARNING, chain, chain_operations, fold


def prx(qubit, angle, phase=0.0):
    return CircuitOperation(name="prx", locus=(qubit,), args={"angle": angle, "phase": phase})


def cz(qubit_a, qubit_b):
    return CircuitOperation(name="cz", locus=(qubit_a, qubit_b), args={})


def measure(qubit, key):
    return CircuitOperation(name="measure", locus=(qubit,), args={"key": key})


def bell_operations():
    """A small circuit with 4 prx, 2 cz and 2 terminal measurements."""
    return [
        prx("QB1", math.pi / 2, math.pi / 2),
        prx("QB2", math.pi, 0.0),
        cz("QB1", "QB2"),
        prx("QB1", math.pi / 4, 0.3),
        cz("QB1", "QB2"),
        prx("QB2", math.pi / 2, 0.7),
        measure("QB1", "m_0"),
        measure("QB2", "m_1"),
    ]


def bell_circuit():
    return PulseCircuit(name="bell", instructions=tuple(bell_operations()))


CHAIN_QUBITS = ("QB1", "QB2", "QB3", "QB4")


def circuit_of(operations):
    return PulseCircuit(name="u", instructions=tuple(operations))


def ops_of(circuit):
    return circuit.operations if isinstance(circuit, TwirledCircuit) else list(circuit.instructions)


def op_counts(circuit):
    return Counter(operation.name for operation in ops_of(circuit))


def cz_loci(circuit):
    return Counter(operation.locus for operation in ops_of(circuit) if operation.name == "cz")


def _prx_matrix(angle, phase):
    """The native prx: a rotation by ``angle`` about an equatorial axis at ``phase``."""
    cos, sin = math.cos(angle / 2), math.sin(angle / 2)
    return np.array(
        [
            [cos, -1j * cmath.exp(-1j * phase) * sin],
            [-1j * cmath.exp(1j * phase) * sin, cos],
        ]
    )


def unitary_of(circuit, qubits):
    """Dense unitary of a native pulse circuit, with ``qubits[0]`` the most significant bit.

    Barriers and measurements carry no unitary and are skipped. Skipping measurements is safe
    because ``fold_global_pulse`` refuses a circuit whose measurements are not terminal, which
    ``test_mid_circuit_measurement_raises`` pins.
    """
    position = {qubit: index for index, qubit in enumerate(qubits)}
    size = len(qubits)
    unitary = np.eye(2**size, dtype=complex)
    for operation in ops_of(circuit):
        if operation.name in ("barrier", "measure"):
            continue
        if operation.name == "prx":
            index = position[operation.locus[0]]
            full = np.kron(
                np.kron(np.eye(2**index), _prx_matrix(operation.args["angle"], operation.args["phase"])),
                np.eye(2 ** (size - index - 1)),
            )
        elif operation.name == "cz":
            first, second = (position[qubit] for qubit in operation.locus)
            full = np.diag(
                [
                    -1.0 + 0j if (state >> (size - 1 - first)) & 1 and (state >> (size - 1 - second)) & 1 else 1.0 + 0j
                    for state in range(2**size)
                ]
            )
        else:
            raise AssertionError(f"unitary_of does not handle {operation.name!r}")
        unitary = full @ unitary
    return unitary


def signature(operation):
    """A hashable, comparable summary of an operation: name, locus and rounded prx args."""
    angle = operation.args.get("angle")
    phase = operation.args.get("phase")
    return (
        operation.name,
        operation.locus,
        None if angle is None else round(angle, 12),
        None if phase is None else round(phase, 12),
    )


def signatures(operations):
    return [signature(operation) for operation in operations]


def test_invert_prx_negates_angle_and_keeps_phase():
    """Test that inverting a prx gate negates its angle and keeps its phase."""
    inverted = invert_pulse_operation(prx("QB1", 0.4, 1.2))

    assert inverted.name == "prx"
    assert inverted.locus == ("QB1",)
    assert inverted.args["angle"] == pytest.approx(-0.4)
    assert inverted.args["phase"] == pytest.approx(1.2)


def test_invert_cz_is_self_inverse():
    """Test that a cz gate is its own inverse."""
    original = cz("QB1", "QB2")
    inverted = invert_pulse_operation(original)

    assert inverted.name == "cz"
    assert inverted.locus == original.locus


def test_invert_does_not_mutate_input():
    """Test that inverting an operation does not change the input."""
    original = prx("QB1", 0.4, 1.2)
    invert_pulse_operation(original)

    assert original.args["angle"] == pytest.approx(0.4)


def test_invert_measure_raises():
    """Test that inverting a measurement raises."""
    with pytest.raises(ValueError, match="no well-defined inverse"):
        invert_pulse_operation(measure("QB1", "m_0"))


def test_invert_sequence_reverses_and_inverts():
    """Test that inverting a sequence reverses it and inverts every operation."""
    operations = [prx("QB1", 0.4), cz("QB1", "QB2"), prx("QB2", 0.9)]

    inverted = invert_pulse_operations(operations)

    assert [operation.name for operation in inverted] == ["prx", "cz", "prx"]
    assert inverted[0].locus == ("QB2",)
    assert inverted[0].args["angle"] == pytest.approx(-0.9)
    assert inverted[2].locus == ("QB1",)
    assert inverted[2].args["angle"] == pytest.approx(-0.4)


def test_scale_factor_one_is_a_copy():
    """Test that the scale factor 1 returns the same operations."""
    circuit = bell_circuit()

    folded = fold_global_pulse(circuit, 1)

    assert op_counts(folded) == op_counts(circuit)
    assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == 1


@pytest.mark.parametrize("scale_factor", [1, 3, 5, 7])
def test_an_odd_integer_scale_factor_is_exact(scale_factor):
    """Test that an odd integer scale factor repeats every gate that many times, keeping the measurements."""
    circuit = bell_circuit()
    base = op_counts(circuit)

    folded = fold_global_pulse(circuit, scale_factor)
    counts = op_counts(folded)

    assert counts["cz"] == scale_factor * base["cz"]
    assert counts["prx"] == scale_factor * base["prx"]
    # Measurements are never folded.
    assert counts["measure"] == base["measure"]
    assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == scale_factor


def test_scale_factor_three_produces_the_exact_U_Udag_U_sequence():
    """Test that the scale factor 3 gives U U^dagger U followed by the measurements."""
    body = bell_operations()[:-2]  # drop the two terminal measurements
    measurements = bell_operations()[-2:]
    expected = body + invert_pulse_operations(body) + body + measurements

    folded = fold_global_pulse(bell_circuit(), 3)

    assert signatures(ops_of(folded)) == signatures(expected)


@pytest.mark.parametrize("scale_factor", [1, 3, 5])
def test_an_odd_integer_scale_factor_amplifies_every_gate_equally(scale_factor):
    """Test that an odd integer scale factor repeats every cz gate the same number of times."""
    loci = (("QB1", "QB2"), ("QB2", "QB3"), ("QB3", "QB4"))

    counts = dict(cz_loci(fold_global_pulse(chain(), scale_factor)))

    assert counts == dict.fromkeys(loci, scale_factor)


@pytest.mark.parametrize("scale_factor", [1, 2, 7 / 3, 2.5, 3, 5])
def test_folding_leaves_the_unitary_unchanged(scale_factor):
    """Test that folding does not change the unitary of the circuit, partial folds included."""
    circuit = chain()

    folded = fold(circuit, scale_factor)

    assert np.allclose(unitary_of(folded, CHAIN_QUBITS), unitary_of(circuit, CHAIN_QUBITS), atol=1e-10)


def test_the_unitary_check_has_teeth():
    """Test that the unitary check detects an inverse that also negates the phase."""
    original = prx("QB1", 0.7, 1.3)
    identity = np.eye(2, dtype=complex)

    correct = circuit_of([original, invert_pulse_operation(original)])
    wrong = circuit_of([original, prx("QB1", -0.7, -1.3)])

    assert np.allclose(unitary_of(correct, ("QB1",)), identity, atol=1e-10)
    assert not np.allclose(unitary_of(wrong, ("QB1",)), identity, atol=1e-10)


def test_accepts_twirled_circuit_and_keeps_that_representation():
    """Test that folding a TwirledCircuit returns a TwirledCircuit."""
    folded = fold_global_pulse(TwirledCircuit(bell_operations()), 3)

    assert isinstance(folded, TwirledCircuit)
    assert op_counts(folded)["cz"] == 6
    assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == 3


def test_folding_a_randomized_circuit_preserves_the_readout_twirling_basis():
    """Test that folding a randomized circuit keeps its readout twirling basis."""
    circuit = TwirledCircuit(bell_operations())
    circuit.rot_dict = {"QB1": "X", "QB2": "I"}

    folded = fold_global_pulse(circuit, 7)

    assert folded.rot_dict == {"QB1": "X", "QB2": "I"}
    assert folded.measured_qubits == circuit.measured_qubits
    assert rot_string_for(folded) == rot_string_for(circuit)


def test_folding_a_randomized_circuit_does_not_mutate_the_original():
    """Test that folding a randomized circuit does not change the original."""
    circuit = TwirledCircuit(bell_operations())
    circuit.rot_dict = {"QB1": "X", "QB2": "I"}
    original_operations = len(circuit.operations)

    folded = fold_global_pulse(circuit, 7)
    folded.rot_dict["QB1"] = "I"

    assert len(circuit.operations) == original_operations
    assert circuit.rot_dict == {"QB1": "X", "QB2": "I"}


def test_folding_keeps_metadata_the_input_already_carried():
    """Test that folding keeps the metadata of the input and adds the achieved scale factor."""
    circuit = PulseCircuit(name="bell", instructions=tuple(bell_operations()), metadata={"origin": "test"})

    folded = fold_global_pulse(circuit, 7)

    assert folded.metadata["origin"] == "test"
    assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == 7


def test_barriers_are_folded_with_the_body():
    """Test that barriers are folded together with the gates."""
    operations = [
        prx("QB1", 0.4),
        cz("QB1", "QB2"),
        CircuitOperation(name="barrier", locus=("QB1", "QB2"), args={}),
        cz("QB1", "QB2"),
        measure("QB1", "m_0"),
    ]

    folded = fold_global_pulse(PulseCircuit(name="c", instructions=tuple(operations)), 3)

    assert op_counts(folded)["cz"] == 6
    assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == 3


def test_a_circuit_of_single_qubit_gates_still_folds():
    """Test that a circuit with only single-qubit gates is folded."""
    operations = [prx("QB1", 0.4), prx("QB1", 0.8), measure("QB1", "m_0")]

    folded = fold_global_pulse(PulseCircuit(name="c", instructions=tuple(operations)), 3)

    assert op_counts(folded)["prx"] == 6


def test_original_circuit_is_not_modified():
    """Test that folding does not change the original circuit."""
    circuit = bell_circuit()
    original_angles = [operation.args.get("angle") for operation in circuit.instructions]

    fold_global_pulse(circuit, 7)

    assert [operation.args.get("angle") for operation in circuit.instructions] == original_angles


def test_gates_after_measuring_another_qubit_are_folded_and_measurements_moved_last():
    """Test that gates following the measurement of another qubit are folded, with the measurements last."""
    operations = [prx("QB1", 0.4), measure("QB1", "m_0"), prx("QB2", 0.9), measure("QB2", "m_1")]
    folded = fold_global_pulse(PulseCircuit(name="c", instructions=tuple(operations)), 3)
    assert [op.name for op in folded.instructions] == ["prx"] * 6 + ["measure"] * 2


def test_mid_circuit_measurement_raises():
    """Test that a gate after a measurement raises."""
    operations = [prx("QB1", 0.4), measure("QB1", "m_0"), cz("QB1", "QB2")]

    with pytest.raises(ValueError, match="terminal"):
        fold_global_pulse(PulseCircuit(name="c", instructions=tuple(operations)), 3)


def test_circuit_without_gates_raises():
    """Test that a circuit without gates raises."""
    operations = [measure("QB1", "m_0")]

    with pytest.raises(ValueError, match="no foldable gates"):
        fold_global_pulse(PulseCircuit(name="c", instructions=tuple(operations)), 3)


def test_invalid_circuit_type_raises():
    """Test that an input that is not a circuit raises."""
    with pytest.raises(TypeError, match="iqm.pulse.Circuit"):
        fold_global_pulse("not a circuit", 3)


class TestScaleFactorValidation:
    """A scale factor is a finite number of at least 1, and nothing else gets through."""

    @pytest.mark.parametrize("scale_factor", [0, 0.5, -1, -2.0, 0.999])
    def test_a_factor_below_one_is_refused(self, scale_factor):
        """Test that a scale factor below 1 is rejected."""
        with pytest.raises(ValueError, match="finite number of at least 1"):
            fold_global_pulse(chain(), scale_factor)

    @pytest.mark.parametrize("scale_factor", [float("inf"), float("-inf"), float("nan")])
    def test_a_non_finite_factor_is_refused(self, scale_factor):
        """Test that a non-finite scale factor is rejected rather than reaching the arithmetic."""
        with pytest.raises(ValueError, match="finite number of at least 1"):
            fold_global_pulse(chain(), scale_factor)

    @pytest.mark.parametrize("scale_factor", ["3", None, [3], True, False])
    def test_something_that_is_not_a_number_is_refused(self, scale_factor):
        """Test that a scale factor that is not a number is rejected, bool included."""
        with pytest.raises(ValueError, match="finite number of at least 1"):
            fold_global_pulse(chain(), scale_factor)

    @pytest.mark.parametrize("scale_factor", [np.int64(3), np.float64(3.0)])
    def test_a_numpy_scalar_is_accepted(self, scale_factor):
        """Test that a numpy scalar is a valid scale factor."""
        assert op_counts(fold_global_pulse(bell_circuit(), scale_factor))["cz"] == 6

    def test_an_unknown_weighting_is_refused(self):
        """Test that an unknown weight_by is rejected."""
        with pytest.raises(ValueError, match="weight_by must be"):
            fold_global_pulse(bell_circuit(), 2, weight_by="three_qubit_gates")


class TestPartialFold:
    """A scale factor that is not an odd integer folds a trailing portion of the circuit."""

    def test_an_even_factor_doubles_the_weighted_gates(self):
        """Test that the scale factor 2 repeats the cz gates twice and reports that factor."""
        base = op_counts(bell_circuit())

        folded = fold(bell_circuit(), 2)

        # bell has 2 cz, so half the weighted gates is one: the tail from the last cz is folded.
        assert op_counts(folded)["cz"] == 2 * base["cz"]
        assert op_counts(folded)["prx"] == base["prx"] + 2
        assert op_counts(folded)["measure"] == base["measure"]
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(2.0)

    def test_weighting_all_gates_matches_the_fraction_on_every_gate(self):
        """Test that weight_by='all_gates' doubles every gate rather than only the cz gates."""
        base = op_counts(bell_circuit())

        folded = fold(bell_circuit(), 2, weight_by="all_gates")

        assert op_counts(folded)["cz"] == 2 * base["cz"]
        assert op_counts(folded)["prx"] == 2 * base["prx"]
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(2.0)

    def test_the_partial_fold_is_the_trailing_portion_of_the_body(self):
        """Test that the scale factor 2 appends V V^dagger over the tail from the last cz gate."""
        body = bell_operations()[:-2]
        measurements = bell_operations()[-2:]
        tail = body[4:]  # from the second cz gate onwards
        expected = body + tail + invert_pulse_operations(tail) + measurements

        folded = fold(bell_circuit(), 2)

        assert signatures(ops_of(folded)) == signatures(expected)

    def test_the_partial_fold_only_reaches_the_gates_it_covers(self):
        """Test that a partial fold repeats the trailing cz gates and leaves the earlier ones alone."""
        folded = fold(chain(), 1 + 2 / 3)

        assert dict(cz_loci(folded)) == {("QB1", "QB2"): 1, ("QB2", "QB3"): 1, ("QB3", "QB4"): 3}
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(1 + 2 / 3)

    def test_a_partial_fold_stacks_on_top_of_the_whole_folds(self):
        """Test that a factor above 3 folds the whole circuit once and then a trailing portion."""
        folded = fold(chain(), 3 + 2 / 3)

        assert dict(cz_loci(folded)) == {("QB1", "QB2"): 3, ("QB2", "QB3"): 3, ("QB3", "QB4"): 5}
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(3 + 2 / 3)

    def test_an_exact_half_rounds_the_partial_fold_up(self):
        """Test that a fraction landing exactly on half a gate folds that gate instead of dropping it."""
        # bell has 2 cz gates, so 1.5 asks for exactly half of one: round() would round to even and fold none.
        folded = fold(bell_circuit(), 1.5)

        assert op_counts(folded)["cz"] == 4
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(2.0)

    def test_a_fraction_rounding_onto_the_whole_body_becomes_a_whole_fold(self):
        """Test that a partial fold covering every weighted gate is done as a whole fold instead."""
        base = op_counts(bell_circuit())

        folded = fold(bell_circuit(), 2.5)

        # The tail would cover both cz gates, so the whole body is folded: every gate is repeated 3 times.
        assert op_counts(folded)["cz"] == 3 * base["cz"]
        assert op_counts(folded)["prx"] == 3 * base["prx"]
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(3.0)

    def test_a_circuit_without_two_qubit_gates_weighs_every_gate(self):
        """Test that a circuit with no cz gates matches the fraction on all gates instead."""
        operations = [prx("QB1", 0.4), prx("QB1", 0.8), measure("QB1", "m_0")]

        folded = fold(PulseCircuit(name="c", instructions=tuple(operations)), 2)

        assert op_counts(folded)["prx"] == 4
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(2.0)

    def test_a_partial_fold_keeps_the_measurements_terminal(self):
        """Test that a partial fold leaves the measurements at the end, unfolded."""
        folded = fold(bell_circuit(), 2)

        names = [operation.name for operation in folded.instructions]
        assert names[-2:] == ["measure", "measure"]
        assert names.count("measure") == 2


class TestPartialFoldWarning:
    """A partial fold amplifies the noise unevenly, so it has to say so."""

    @pytest.mark.parametrize("scale_factor", [2, 1.5, 2.5, 4, 1 + 2 / 3])
    def test_a_factor_that_is_not_an_odd_integer_warns(self, scale_factor):
        """Test that any scale factor needing a partial fold warns."""
        with pytest.warns(UserWarning, match=PARTIAL_FOLD_WARNING):
            fold_global_pulse(bell_circuit(), scale_factor)

    def test_the_warning_reports_the_achieved_factor_and_its_metadata_key(self):
        """Test that the warning names the realized factor and where to read it."""
        with pytest.warns(UserWarning, match=r"Realized scale factor: 2") as caught:
            folded = fold_global_pulse(bell_circuit(), 2)

        assert ACHIEVED_SCALE_FACTOR_KEY in str(caught[0].message)
        assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(2.0)

    @pytest.mark.parametrize("scale_factor", [1, 3, 5, 7])
    def test_an_odd_integer_factor_does_not_warn(self, scale_factor):
        """Test that an exactly realized scale factor folds silently."""
        circuit = bell_circuit()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fold_global_pulse(circuit, scale_factor)

        assert [str(warning.message) for warning in caught] == []


# Body indices of chain(): 0 prx QB1, 1 cz QB1-QB2, 2 prx QB2, 3 cz QB2-QB3, 4 prx QB3, 5 cz QB3-QB4, 6 prx QB4.
WHOLE_BODY = (0, 1, 2, 3, 4, 5, 6)
TAIL_FROM_3 = (3, 4, 5, 6)
TAIL_FROM_5 = (5, 6)

FOLD_PLANS = [
    # Scale factor, weighting, the factor it realizes, and the segments it folds as (body indices, inverted).
    (1, "two_qubit_gates", 1, [(WHOLE_BODY, False)]),
    (3, "two_qubit_gates", 3, [(WHOLE_BODY, False), (WHOLE_BODY, True), (WHOLE_BODY, False)]),
    (
        5,
        "two_qubit_gates",
        5,
        [
            (WHOLE_BODY, False),
            (WHOLE_BODY, True),
            (WHOLE_BODY, False),
            (WHOLE_BODY, True),
            (WHOLE_BODY, False),
        ],
    ),
    # Two of the three cz gates fall in the tail, so the fold reaches back to the second one.
    (2, "two_qubit_gates", 1 + 4 / 3, [(WHOLE_BODY, False), (TAIL_FROM_3, False), (TAIL_FROM_3, True)]),
    # One of the three, so only the last cz gate and what follows it.
    (1 + 2 / 3, "two_qubit_gates", 1 + 2 / 3, [(WHOLE_BODY, False), (TAIL_FROM_5, False), (TAIL_FROM_5, True)]),
    # A partial fold stacked on one whole fold, and it comes after the whole fold, not between.
    (
        4,
        "two_qubit_gates",
        3 + 4 / 3,
        [
            (WHOLE_BODY, False),
            (WHOLE_BODY, True),
            (WHOLE_BODY, False),
            (TAIL_FROM_3, False),
            (TAIL_FROM_3, True),
        ],
    ),
    # The tail rounds up to every weighted gate, so it is done as one more whole fold instead.
    (2.7, "two_qubit_gates", 3, [(WHOLE_BODY, False), (WHOLE_BODY, True), (WHOLE_BODY, False)]),
    # Weighing all seven gates cuts in the same place as weighing the three cz gates did, but reports
    # a different factor, because the factor counts repetitions of whatever is weighted.
    (2, "all_gates", 1 + 8 / 7, [(WHOLE_BODY, False), (TAIL_FROM_3, False), (TAIL_FROM_3, True)]),
    (1.5, "all_gates", 1 + 4 / 7, [(WHOLE_BODY, False), (TAIL_FROM_5, False), (TAIL_FROM_5, True)]),
]
"""What chain() folds to at each scale factor: a fixed circuit in, a known circuit out, gate by gate."""

FOLD_PLAN_IDS = ["1", "3", "5", "2", "1+2/3", "4", "2.7", "2-all-gates", "1.5-all-gates"]


@pytest.mark.parametrize(("scale_factor", "weight_by", "realized", "segments"), FOLD_PLANS, ids=FOLD_PLAN_IDS)
def test_the_folded_circuit_is_the_one_the_plan_describes(scale_factor, weight_by, realized, segments):
    """Test that each scale factor folds the chain circuit into exactly the operations expected of it."""
    body = chain_operations()[:-1]
    measurements = chain_operations()[-1:]
    expected = []
    for indices, inverted in segments:
        covered = [body[index] for index in indices]
        # Only the elementwise inversion is reused, and its own tests pin it. Which gates a segment
        # covers, and in what order the segments run, is the hand-written plan this test exists to check.
        expected.extend(invert_pulse_operations(covered) if inverted else covered)
    expected.extend(measurements)

    folded = fold(chain(), scale_factor, weight_by=weight_by)

    assert signatures(ops_of(folded)) == signatures(expected)
    assert folded.metadata[ACHIEVED_SCALE_FACTOR_KEY] == pytest.approx(realized)
