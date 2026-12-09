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

"""Pulse-level circuit surgery for noise amplification: global folding and operation inversion."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import replace
from typing import Literal
import warnings

from iqm.error_reduction_tools.utils.circuit_utils import TwirledCircuit
import numpy as np

from iqm.pulse import Circuit as PulseCircuit
from iqm.pulse import CircuitOperation

_SELF_INVERSE_PULSE_OPS = frozenset({"cz", "barrier"})
"""Native IQM Pulse operations that are their own inverse."""

ACHIEVED_SCALE_FACTOR_KEY = "achieved_scale_factor"
"""Metadata key under which :func:`fold_global_pulse` records the scale factor it realized.
"""

_TERMINAL_PULSE_OPS = frozenset({"measure"})
"""Native IQM Pulse operations that must stay at the end of a circuit and are never folded."""


def invert_pulse_operation(operation: CircuitOperation) -> CircuitOperation:
    """Invert a single native IQM Pulse operation.

    The IQM native gate set inverts elementwise without any recompilation: ``cz`` is its own
    inverse, and ``prx`` is inverted by negating its rotation angle while keeping its phase.

    Args:
        operation: The native operation to invert.

    Returns:
        The inverted operation. The input operation is not modified.

    Raises:
        ValueError: If the operation has no well-defined inverse (e.g. ``measure``).

    """
    if operation.name == "prx":
        args = dict(operation.args)
        args["angle"] = -args["angle"]
        return replace(operation, args=args)

    if operation.name in _SELF_INVERSE_PULSE_OPS:
        return deepcopy(operation)

    raise ValueError(
        f"Cannot invert native operation '{operation.name}': it has no well-defined inverse. "
        f"Invertible operations are 'prx' and {sorted(_SELF_INVERSE_PULSE_OPS)}."
    )


def invert_pulse_operations(operations: Sequence[CircuitOperation]) -> list[CircuitOperation]:
    """Invert a sequence of native IQM Pulse operations.

    Args:
        operations: The native operations to invert, in circuit order.

    Returns:
        The inverted sequence. The input operations are not modified.

    Raises:
        ValueError: If any operation has no well-defined inverse.

    """
    return [invert_pulse_operation(operation) for operation in reversed(operations)]


def fold_global_pulse(
    target_circuit: PulseCircuit | TwirledCircuit,
    scale_factor: float,
    *,
    weight_by: Literal["two_qubit_gates", "all_gates"] = "two_qubit_gates",
    name: str | None = None,
) -> PulseCircuit | TwirledCircuit:
    """Amplify the noise of an IQM Pulse circuit by a scale factor, leaving its unitary unchanged.

    Gates are repeated by folding the circuit onto itself. Whole folds, i.e.  ``U -> U (U^dagger U)^s``, give the odd
    integer scale factors ``1 + 2s``, and they amplify the noise uniformly: every gate is repeated equally
    often. Any factor between them needs a partial fold, ``V V^dagger`` over a trailing portion ``V`` of the
    circuit, which repeats only the gates ``V`` covers. The extra noise is then concentrated in that portion
    rather than spread over the whole circuit.

    The circuit must already be in the IQM native gate set, with every qubit measured after its last gate. The
    measurements are excluded from the folded body and appended unchanged at the end.

    Args:
        target_circuit: The circuit to amplify, in the representation it is returned in.
        scale_factor: How much to amplify the noise by, at least 1.
        weight_by: Which gates a partial fold matches its fraction on: the ``cz`` gates, which dominate the
            error budget, or all of them. A circuit with no ``cz`` gates always weighs all gates.
        name: Name for the returned circuit, by default the input's suffixed with the scale factor.

    Returns:
        The amplified circuit, with the scale factor it realized in its metadata under
        :data:`ACHIEVED_SCALE_FACTOR_KEY`. A
        :class:`~iqm.error_reduction_tools.utils.circuit_utils.TwirledCircuit` keeps its ``rot_dict``, so a
        folded randomized circuit can still be untwirled. The input circuit is not modified.

    Raises:
        ValueError: If ``scale_factor`` is not a finite number of at least 1, if ``weight_by`` is unknown, if
            the circuit has a gate on a qubit after its measurement, if it has no foldable gates, or if it
            contains an operation with no well-defined inverse.

    """
    if (
        isinstance(scale_factor, bool)
        or not isinstance(scale_factor, (int, float, np.integer, np.floating))
        or not np.isfinite(scale_factor)
        or scale_factor < 1
    ):
        raise ValueError(f"A scale factor must be a finite number of at least 1, got {scale_factor!r}.")
    if weight_by not in ("two_qubit_gates", "all_gates"):
        raise ValueError(f"weight_by must be 'two_qubit_gates' or 'all_gates', got {weight_by!r}.")

    operations, circuit_name = _pulse_operations(target_circuit)
    body, measurements = _split_measurements(operations)

    gates = [index for index, operation in enumerate(body) if operation.name != "barrier"]
    if not gates:
        raise ValueError("The target circuit contains no foldable gates.")

    # A circuit without two-qubit gates has no cz error budget to match, so weigh every gate equally instead.
    two_qubit_gates = [index for index in gates if len(body[index].locus) > 1]
    weighted = gates if weight_by == "all_gates" or not two_qubit_gates else two_qubit_gates

    # Whole folds of the body, plus a partial fold covering that many more of the weighted gates.
    whole_folds = int((scale_factor - 1) // 2)
    # round() resolves an exact half to even, which would drop the partial fold. Round half up instead.
    fraction = len(weighted) * ((scale_factor - 1) % 2) / 2
    partial_gates = int(np.floor(fraction + 0.5))
    if partial_gates == len(weighted):
        # Rounding landed on the whole body, which is just one more whole fold.
        whole_folds, partial_gates = whole_folds + 1, 0

    # U (U^dagger U)^whole_folds: whole circuits only, so every gate is repeated 1 + 2 * whole_folds times.
    folded = list(deepcopy(body))
    for _ in range(whole_folds):
        folded.extend(invert_pulse_operations(body))
        folded.extend(deepcopy(body))

    if partial_gates:
        # V V^dagger over the trailing portion of the body holding exactly `partial_gates` weighted gates.
        tail = body[weighted[-partial_gates] :]
        folded.extend(deepcopy(tail))
        folded.extend(invert_pulse_operations(tail))

    achieved = 1 + 2 * whole_folds + 2 * partial_gates / len(weighted)
    if scale_factor % 2 != 1:
        warnings.warn(
            f"Scale factor {scale_factor} is not an odd integer, so the noise is amplified unevenly, which could "
            f"worsen the extrapolation quality. Realized scale factor: {achieved:.4g}, see the circuit "
            f"metadata under {ACHIEVED_SCALE_FACTOR_KEY!r}.",
            stacklevel=2,
        )

    # Folding must not change what the circuit measures, nor in what order.
    folded.extend(deepcopy(measurements))

    if name is None:
        name = f"{circuit_name or 'circuit'}_folded_{scale_factor}"

    metadata = {
        # Keep the metadata of the input.
        **(getattr(target_circuit, "metadata", None) or {}),
        ACHIEVED_SCALE_FACTOR_KEY: achieved,
    }

    if isinstance(target_circuit, TwirledCircuit):
        folded_circuit = TwirledCircuit(folded)
        folded_circuit.rot_dict = None if target_circuit.rot_dict is None else dict(target_circuit.rot_dict)
        folded_circuit.metadata = metadata
        return folded_circuit

    return PulseCircuit(name=name, instructions=tuple(folded), metadata=metadata)


def _pulse_operations(target_circuit: PulseCircuit | TwirledCircuit) -> tuple[list[CircuitOperation], str | None]:
    """Extract the native operations and the name of a pulse-level circuit."""
    if isinstance(target_circuit, PulseCircuit):
        return list(target_circuit.instructions), target_circuit.name
    if isinstance(target_circuit, TwirledCircuit):
        return list(target_circuit.operations), None
    raise TypeError(
        f"target_circuit must be an iqm.pulse.Circuit or a TwirledCircuit, got {type(target_circuit).__name__}."
    )


def _split_measurements(
    operations: Sequence[CircuitOperation],
) -> tuple[list[CircuitOperation], list[CircuitOperation]]:
    """Split operations into the foldable body and the measurements, which are moved to the end.

    A measurement may be followed by operations on other qubits, since it commutes with them.
    """
    body: list[CircuitOperation] = []
    measurements: list[CircuitOperation] = []
    measured: set[str] = set()
    for operation in operations:
        if operation.name in _TERMINAL_PULSE_OPS:
            measurements.append(operation)
            measured.update(operation.locus)
        elif measured.intersection(operation.locus) and operation.name != "barrier":
            raise ValueError(
                "Global folding requires all measurements to be terminal, but the circuit applies "
                f"{operation.name!r} to {sorted(measured.intersection(operation.locus))} after measuring them."
            )
        else:
            body.append(operation)
    return body, measurements
