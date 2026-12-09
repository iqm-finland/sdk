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

"""Tests for CDR Clifford / native prx(theta, phi) gate utilities."""

import warnings

from iqm.error_reduction_tools.cdr.cdr_clifford_utils import (
    _build_stim_single_qubit_clifford_table,
    _clifford_angles,
    _normalize_angle_2pi,
    _warn_if_identity_delay_unused,
    append_stim_sequence,
    get_clifford_r_library,
    is_logically_single_qubit_clifford_r,
    stim_sequence_for_r_gate,
)
import numpy as np
import pytest
import stim

ATOL = 1e-10


class TestNormalizeAngle2Pi:
    """Test the _normalize_angle_2pi function."""

    @pytest.mark.parametrize(
        "angle,expected",
        [
            (0.0, 0.0),
            (2.0 * np.pi, 0.0),
            (-np.pi / 2, 3 * np.pi / 2),
            (np.pi, np.pi),
            (5 * np.pi, np.pi),
        ],
    )
    def test_normalize(self, angle, expected):
        """Test that _normalize_angle_2pi maps angles into [0, 2*pi)."""
        assert np.isclose(_normalize_angle_2pi(angle), expected, atol=ATOL)


class TestCliffordRLibrary:
    """Tests for the restricted single-R-gate Clifford library."""

    def test_default_library_size_and_keys(self):
        """Test that the default Clifford R library has 7 entries with the expected keys."""
        library = get_clifford_r_library()
        assert len(library) == 7
        for entry in library:
            assert set(entry.keys()) == {"label", "theta", "phi", "is_delay"}

    def test_delay_flag_toggles(self):
        """Test that identity_as_delay toggles only the identity entry's is_delay flag."""
        with_delay = get_clifford_r_library(identity_as_delay=True)
        without_delay = get_clifford_r_library(identity_as_delay=False)
        assert with_delay[0]["is_delay"] is True
        assert without_delay[0]["is_delay"] is False
        assert with_delay[1:] == without_delay[1:]


class TestWarnIfIdentityDelayUnused:
    """Tests for :func:`_warn_if_identity_delay_unused`."""

    def test_warns_when_identity_as_delay_false_and_delay_is_non_default(self):
        """Test that a non-default identity_delay warns when identity_as_delay is False."""
        with pytest.warns(UserWarning, match="identity_delay has no effect"):
            _warn_if_identity_delay_unused(identity_as_delay=False, identity_delay=50e-9)

    def test_no_warning_when_identity_as_delay_is_true(self):
        """Test that no warning fires when identity_as_delay is True, regardless of identity_delay."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _warn_if_identity_delay_unused(identity_as_delay=True, identity_delay=50e-9)

    def test_no_warning_when_identity_delay_is_left_at_default(self):
        """Test that no warning fires when identity_delay is left at its default value."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _warn_if_identity_delay_unused(identity_as_delay=False, identity_delay=20e-9)


class TestIsLogicallyCliffordR:
    """Tests for the SO(3)-based Clifford verification."""

    @pytest.mark.parametrize(
        "theta,phi",
        [
            (0.0, 0.0),
            (np.pi, 0.0),
            (np.pi / 2, 0.0),
            (np.pi / 2, np.pi / 2),
        ],
    )
    def test_clifford_r_gates(self, theta, phi):
        """Test that known Clifford prx(theta, phi) gates are recognized as Clifford."""
        assert is_logically_single_qubit_clifford_r(theta, phi)

    @pytest.mark.parametrize(
        "theta,phi",
        [
            (0.3, 0.0),
            (np.pi / 3, np.pi / 5),
        ],
    )
    def test_non_clifford_r_gates(self, theta, phi):
        """Test that known non-Clifford prx(theta, phi) gates are rejected as non-Clifford."""
        assert not is_logically_single_qubit_clifford_r(theta, phi)

    @pytest.mark.parametrize(
        "theta,phi",
        [
            (np.pi, np.pi / 4),  # half turn around a diagonal axis, Hadamard-like
            (np.pi, 3 * np.pi / 4),
            (-np.pi / 2, -np.pi / 2),  # negative angles wrap around
            (2 * np.pi, 1.234),  # a full turn is the identity for any phase
            (np.pi / 2 + 1e-12, 1e-12),  # within tolerance
        ],
    )
    def test_clifford_r_gates_outside_the_library(self, theta, phi):
        """Test that Clifford prx gates outside the 7-gate library are recognized as Clifford."""
        assert is_logically_single_qubit_clifford_r(theta, phi)

    @pytest.mark.parametrize(
        "theta,phi",
        [
            (np.pi / 2, np.pi / 4),  # a quarter turn around a diagonal axis is not Clifford
            (np.pi, np.pi / 8),
            (np.pi / 2 + 1e-6, 0.0),  # outside tolerance
        ],
    )
    def test_non_clifford_r_gates_near_clifford_angles(self, theta, phi):
        """Test that prx gates close to, but not at, Clifford angles are rejected."""
        assert not is_logically_single_qubit_clifford_r(theta, phi)


class TestCliffordAngles:
    """Tests for snapping prx angles to a Clifford gate."""

    @pytest.mark.parametrize(
        "theta,phi,expected",
        [
            (0.0, 0.7, (0, 0)),
            (np.pi / 2, 0.0, (1, 0)),
            (np.pi, np.pi / 4, (2, 1)),
            (3 * np.pi / 2, np.pi / 2, (3, 2)),
            (-np.pi / 2, -np.pi / 2, (3, 6)),
        ],
    )
    def test_snaps_to_multiples_of_pi_over_2_and_pi_over_4(self, theta, phi, expected):
        """Test that Clifford angles snap to (k, m) with theta = k * pi/2 and phi = m * pi/4."""
        assert _clifford_angles(theta, phi) == expected

    def test_returns_none_for_non_clifford(self):
        """Test that a non-Clifford prx gate has no Clifford angles."""
        assert _clifford_angles(0.3, 0.0) is None


class TestStimTable:
    """Test the translation of single-qubit Clifford prx gates into Stim H/S sequences."""

    def test_table_has_24_cliffords(self):
        """Test that the built Stim Clifford table has all 24 distinct single-qubit Cliffords."""
        table = _build_stim_single_qubit_clifford_table()
        assert len(table) == 24
        tableaus = {str(stim.Circuit("\n".join(f"{g} 0" for g in seq)).to_tableau()) for seq in table.values()}
        assert len(tableaus) == 24

    def test_table_values_are_lists_of_stim_gate_names(self):
        """Test that every table entry is a list of "H"/"S" Stim gate names."""
        table = _build_stim_single_qubit_clifford_table()
        for sequence in table.values():
            assert isinstance(sequence, list)
            assert all(isinstance(gate, str) and gate in {"H", "S"} for gate in sequence)

    def test_stim_sequence_for_identity_is_empty(self):
        """Test that the Stim gate sequence for the identity R gate is empty."""
        assert stim_sequence_for_r_gate(0.0, 0.0) == []

    def test_stim_sequence_for_non_clifford_raises(self):
        """Test that requesting a Stim sequence for a non-Clifford R gate raises a ValueError."""
        with pytest.raises(ValueError):
            stim_sequence_for_r_gate(0.3, 0.0)

    @pytest.mark.parametrize(
        "theta,phi",
        [
            (np.pi / 2, 0.0),  # RX(pi/2)
            (np.pi, np.pi / 2),  # RY(pi)
            (np.pi / 2, np.pi / 2),  # RY(pi/2)
            (3 * np.pi / 2, 0.0),  # RX(3pi/2)
            (np.pi, np.pi / 4),  # half turn around a diagonal axis
            (np.pi, 3 * np.pi / 4),
            (np.pi / 2, np.pi),  # RX(-pi/2)
        ],
    )
    @pytest.mark.parametrize(
        "prep,psi0",
        [
            ([], np.array([1, 0])),  # |0>
            (["H"], np.array([1, 1]) / np.sqrt(2)),  # |+>
            (["H", "S"], np.array([1, 1j]) / np.sqrt(2)),  # |+i>
        ],
    )
    def test_stim_sequence_reproduces_the_r_gate_bloch_rotation(self, theta, phi, prep, psi0):
        """Test that the Stim gate sequence for a Clifford prx gate reproduces its Bloch-vector action.

        Checking |0>, |+> and |+i> fixes the whole rotation, so half turns around different axes are told apart.
        """
        sequence = stim_sequence_for_r_gate(theta, phi)

        pauli_x = np.array([[0, 1], [1, 0]], dtype=complex)
        pauli_y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        pauli_z = np.array([[1, 0], [0, -1]], dtype=complex)
        prx = np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * (np.cos(phi) * pauli_x + np.sin(phi) * pauli_y)
        psi = prx @ psi0
        expected = [float(np.real(psi.conj() @ pauli @ psi)) for pauli in (pauli_x, pauli_y, pauli_z)]

        circuit = stim.Circuit()
        append_stim_sequence(circuit, prep + sequence, 0)
        sim = stim.TableauSimulator()
        sim.do_circuit(circuit)
        actual = [sim.peek_observable_expectation(stim.PauliString(p)) for p in "XYZ"]

        assert np.allclose(actual, expected, atol=ATOL)


class TestAppendStimSequence:
    """Test appending a Stim gate sequence to a circuit."""

    def test_appends_each_gate_in_order_to_the_target_qubit(self):
        """Test that append_stim_sequence appends each gate in order to the given qubit."""
        circuit = stim.Circuit()
        append_stim_sequence(circuit, ["H", "S", "H"], 2)
        assert [instruction.name for instruction in circuit] == ["H", "S", "H"]
        assert all(instruction.targets_copy()[0].value == 2 for instruction in circuit)

    def test_empty_sequence_appends_nothing(self):
        """Test that an empty sequence appends no instructions."""
        circuit = stim.Circuit()
        append_stim_sequence(circuit, [], 0)
        assert len(circuit) == 0
