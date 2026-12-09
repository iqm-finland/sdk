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

"""Clifford properties of prx gates, and their conversion to Stim gates."""

from __future__ import annotations

from functools import cache
from typing import Any
import warnings

import numpy as np
import stim


def _normalize_angle_2pi(angle: float, atol: float = 1e-12) -> float:
    """Map an angle to the interval [0, 2*pi).

    Args:
        angle: Angle in radians.
        atol: Values within this tolerance of 0 or 2*pi map to 0.

    Returns:
        Equivalent angle in [0, 2*pi).

    """
    x = float(angle) % (2.0 * np.pi)

    if np.isclose(x, 0.0, atol=atol) or np.isclose(x, 2.0 * np.pi, atol=atol):
        return 0.0

    return x


def _nearest_multiple(angle: float, step: float, atol: float) -> int | None:
    """Return k if ``angle`` is within ``atol`` of ``k * step``, else None."""
    k = round(angle / step)
    return k if abs(angle - k * step) <= atol else None


def _clifford_angles(theta: float, phi: float, atol: float = 1e-9) -> tuple[int, int] | None:
    """Snap prx(theta, phi) to a Clifford gate prx(k * pi/2, m * pi/4), if it is one.

    prx(theta, phi) is a rotation by theta around an axis in the xy plane at angle phi. It is a Clifford gate iff
    theta is a multiple of 2*pi (the identity), or theta is pi/2 or 3*pi/2 and phi is a multiple of pi/2, or
    theta is pi and phi is a multiple of pi/4.

    Args:
        theta: Rotation angle in radians.
        phi: Phase angle in radians.
        atol: Tolerance on the angles, in radians.

    Returns:
        ``(k, m)`` with k in 0..3 and m in 0..7 if prx(theta, phi) is Clifford, else None. For the identity,
        ``(0, 0)``.

    """
    k = _nearest_multiple(_normalize_angle_2pi(theta), np.pi / 2, atol)
    if k is None:
        return None
    k %= 4
    if k == 0:
        return 0, 0

    # A quarter turn needs the axis on X or Y, a half turn also allows the diagonals.
    phi_step = np.pi / 4 if k == 2 else np.pi / 2  # noqa: PLR2004
    m = _nearest_multiple(_normalize_angle_2pi(phi), phi_step, atol)
    if m is None:
        return None
    return k, round(m * phi_step / (np.pi / 4)) % 8


def is_logically_single_qubit_clifford_r(
    theta: float,
    phi: float,
    atol: float = 1e-9,
) -> bool:
    """Check whether prx(theta, phi) is a Clifford gate.

    Args:
        theta: Rotation angle in radians.
        phi: Phase angle in radians.
        atol: Tolerance on the angles, in radians.

    Returns:
        True if prx(theta, phi) is Clifford up to global phase.

    """
    return _clifford_angles(theta, phi, atol=atol) is not None


def get_clifford_r_library(identity_as_delay: bool = True) -> list:
    """Return the single-qubit Cliffords that a single prx gate implements.

    Args:
        identity_as_delay: If True, the identity operation is represented as a
            delay. If False, it is represented as prx(0, 0).

    Returns:
        A list of dictionaries, each with "label", "theta", "phi", "is_delay".

    """
    library = []

    if identity_as_delay:
        library.append(
            {
                "label": "DelayIdentity",
                "theta": 0.0,
                "phi": 0.0,
                "is_delay": True,
            }
        )
    else:
        library.append(
            {
                "label": "prx(0,0)",
                "theta": 0.0,
                "phi": 0.0,
                "is_delay": False,
            }
        )

    library.extend(
        [
            {
                "label": "RX(pi/2)",
                "theta": np.pi / 2.0,
                "phi": 0.0,
                "is_delay": False,
            },
            {
                "label": "RX(pi)",
                "theta": np.pi,
                "phi": 0.0,
                "is_delay": False,
            },
            {
                "label": "RX(3pi/2)",
                "theta": 3.0 * np.pi / 2.0,
                "phi": 0.0,
                "is_delay": False,
            },
            {
                "label": "RY(pi/2)",
                "theta": np.pi / 2.0,
                "phi": np.pi / 2.0,
                "is_delay": False,
            },
            {
                "label": "RY(pi)",
                "theta": np.pi,
                "phi": np.pi / 2.0,
                "is_delay": False,
            },
            {
                "label": "RY(3pi/2)",
                "theta": 3.0 * np.pi / 2.0,
                "phi": np.pi / 2.0,
                "is_delay": False,
            },
        ]
    )

    return library


def _warn_if_identity_delay_unused(identity_as_delay: bool, identity_delay: float, default: float = 20e-9) -> None:
    """Warn if identity_delay has no effect because identity_as_delay is False.

    Args:
        identity_as_delay: Whether the identity in the library is a delay.
        identity_delay: The requested delay duration, in seconds.
        default: The default of ``identity_delay``. Only a different value triggers the warning.

    """
    if not identity_as_delay and identity_delay != default:
        warnings.warn(
            "identity_delay has no effect when identity_as_delay=False: the identity candidate "
            "is a prx(0, 0) gate, not a delay.",
            UserWarning,
            stacklevel=3,
        )


@cache
def _build_stim_single_qubit_clifford_table() -> dict[str, list[str]]:
    """Build a lookup table from each single-qubit Clifford to a sequence of Stim H and S gates.

    Generates the 24 single-qubit Cliffords by a breadth-first search over products of H and S, and stores the
    shortest H/S sequence of each.

    Returns:
        Dictionary mapping the text of a Stim tableau to a list of Stim gate names, e.g. ["H", "S", "H"].

    """
    NUM_SINGLE_QUBIT_CLIFFORDS = 24
    generators = [(name, stim.Tableau.from_named_gate(name)) for name in ("H", "S")]

    identity = stim.Tableau(1)
    table: dict[str, list[str]] = {str(identity): []}
    queue: list[tuple[stim.Tableau, list[str]]] = [(identity, [])]

    while queue and len(table) < NUM_SINGLE_QUBIT_CLIFFORDS:
        current, sequence = queue.pop(0)
        for gate_name, gate in generators:
            new = current.then(gate)
            key = str(new)
            if key not in table:
                table[key] = sequence + [gate_name]
                queue.append((new, sequence + [gate_name]))

    if len(table) != NUM_SINGLE_QUBIT_CLIFFORDS:
        raise RuntimeError(
            f"Failed to generate {NUM_SINGLE_QUBIT_CLIFFORDS} single-qubit Cliffords. Generated {len(table)}."
        )

    return table


@cache
def _stim_sequence_for_clifford_angles(k: int, m: int) -> list[str]:
    """Return the Stim H/S sequence of the Clifford gate prx(k * pi/2, m * pi/4)."""
    theta = k * np.pi / 2
    phi = m * np.pi / 4
    unitary = np.cos(theta / 2) * np.eye(2) - 1j * np.sin(theta / 2) * np.array(
        [[0, np.exp(-1j * phi)], [np.exp(1j * phi), 0]]
    )
    tableau = stim.Tableau.from_unitary_matrix(unitary, endian="little")
    return _build_stim_single_qubit_clifford_table()[str(tableau)]


def stim_sequence_for_r_gate(theta: float, phi: float, atol: float = 1e-9) -> list:
    """Convert a Clifford prx(theta, phi) gate into Stim gates.

    Args:
        theta: Rotation angle in radians.
        phi: Phase angle in radians.
        atol: Tolerance on the angles, in radians.

    Returns:
        List of Stim gate names.

    Raises:
        ValueError: If prx(theta, phi) is not a Clifford gate.

    """
    angles = _clifford_angles(theta, phi, atol=atol)
    if angles is None:
        raise ValueError(f"prx(theta={theta}, phi={phi}) is not a Clifford gate.")

    return list(_stim_sequence_for_clifford_angles(*angles))


def append_stim_sequence(stim_circuit: Any, sequence: list, qubit: int) -> None:
    """Append a single-qubit Stim gate sequence to a Stim circuit.

    Args:
        stim_circuit: The Stim circuit to append to.
        sequence: List of Stim gate names.
        qubit: Stim index of the qubit.

    """
    for gate_name in sequence:
        stim_circuit.append(gate_name, [qubit])


try:
    from tqdm.auto import tqdm as _tqdm
except Exception:  # tqdm is optional

    def _tqdm(iterable: Any = None, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        return iterable


def _progress(iterable: Any, desc: str, show: bool) -> Any:
    """Wrap an iterable in a tqdm progress bar if ``show`` is True and tqdm is installed."""
    if not show:
        return iterable
    wrapped = _tqdm(iterable, desc=desc)
    return wrapped if wrapped is not None else iterable
