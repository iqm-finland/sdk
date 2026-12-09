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

"""Physics conversions from calibration metrics to error rates."""

from __future__ import annotations

import numpy as np
from qiskit.circuit.library import CZGate, RGate
from qiskit.quantum_info import SuperOp, average_gate_fidelity
from qiskit.quantum_info.operators import Operator
from qiskit.quantum_info.operators.channel import PTM
from qiskit_aer.noise import QuantumError, thermal_relaxation_error
from scipy.constants import h, k


def depolarization_probability_from_infidelity(infidelity: float, num_qubits: int) -> float:
    """Calculate depolarization error explaining the given gate infidelity."""
    return infidelity / (1 - 1 / 2**num_qubits)


def get_population_from_temperature(frequency: float, temperature: float) -> float:
    """Convert qubit temperature into its population, assuming a two-level system and Maxwell-Boltzmann distribution.

    Args:
        frequency: The qubit frequency (in Hertz).
        temperature: The qubit temperature (in Kelvin).

    Returns:
        The qubit population.

    """
    if temperature <= 0:
        return 0
    return np.exp(-h * frequency / k / temperature) / (1 + np.exp(-h * frequency / k / temperature))


def get_relaxation_rate(t1_time: float) -> float:
    r"""Relaxation rate of a qubit, :math:`\Gamma_1 = 1 / T_1`.

    Args:
        t1_time: T1 relaxation time of the qubit or computational resonator.

    Returns:
        ``1 / t1_time``, or ``0.0`` for a non-positive time.

    """
    return 1 / t1_time if t1_time > 0 else 0.0


def get_dephasing_rate(t1_time: float, t2_time: float) -> float:
    r"""Pure dephasing rate of a qubit, :math:`\Gamma_\phi = 1 / T_2 - 1 / (2 T_1)`.

    The rate left over once relaxation's share of the dephasing is taken out of
    :math:`1 / T_2 = 1 / (2 T_1) + \Gamma_\phi`. A qubit at ``t2 == 2 * t1`` dephases only through relaxation, and
    its pure dephasing rate is zero.

    Computed as a rate rather than inverted from :func:`get_t_phi`, so the zero case needs no
    division. A ``t2_time`` past twice ``t1_time`` makes the expression negative, which no qubit
    realizes; it is reported as zero rather than as a negative rate.

    Args:
        t1_time: T1 relaxation time of the qubit.
        t2_time: T2 dephasing time of the qubit.

    Returns:
        ``1 / t2 - 1 / (2 * t1)``, floored at ``0.0``, and ``0.0`` when either time is non-positive.

    """
    if t1_time <= 0 or t2_time <= 0:
        return 0.0
    return max(0.0, 1 / t2_time - 1 / (2 * t1_time))


def get_t_phi(t1_time: float, t2_time: float) -> float:
    r"""Pure dephasing time of a qubit, :math:`T_\phi = 1 / \Gamma_\phi`.

    Inverts :func:`get_dephasing_rate`. A qubit with no pure dephasing has an infinite ``t_phi``,
    which is what ``t2 >= 2 * t1`` returns: ``inf`` is the honest value there, and taking ``1 / inf``
    gets the zero rate back. A component whose calibration carries no ``t2_time`` lands exactly
    there, since :meth:`~iqm.qecs.error_model.noise_channels.IdlingNoiseChannel.get_rate_table`
    defaults ``t2`` to ``2 * t1``.

    Args:
        t1_time: T1 relaxation time of the qubit.
        t2_time: T2 dephasing time of the qubit.

    Returns:
        ``1 / (1 / t2 - 1 / (2 * t1))``, or ``inf`` when the dephasing rate is zero.

    """
    rate = get_dephasing_rate(t1_time, t2_time)
    return np.inf if rate == 0.0 else 1 / rate


def get_idling_error(pulse_length: float, t1_time: float, t2_time: float) -> tuple[float, float, float]:
    """Calculate error probabilities of idling qubits in the ADC model for amplitude damping and dephasing.
    For more details see Ghosh et al. :cite:`Ghosh2012`.

    Args:
        pulse_length: Duration of the gate.
        t1_time: T1 time of the qubit.
        t2_time: T2 time of the qubit.

    Returns:
        A tuple of x, y and z error.

    """
    x_error = (1 - np.exp(-pulse_length / t1_time)) / 4
    z_error = (1 - np.exp(-pulse_length / t2_time)) / 2 - (1 - np.exp(-pulse_length / t1_time)) / 4
    return x_error, x_error, z_error


def idling_times_from_rates(relaxation_rate: float, dephasing_rate: float) -> tuple[float, float]:
    r"""Return the relaxation times carrying the given rates.

    Inverts :func:`get_relaxation_rate` and :func:`get_dephasing_rate`.

    .. math::

        T_1 = \frac{1}{\Gamma_1}, \qquad T_2 = \frac{1}{\Gamma_\phi + \Gamma_1 / 2}

    Args:
        relaxation_rate: Relaxation rate :math:`\Gamma_1`.
        dephasing_rate: Pure dephasing rate :math:`\Gamma_\phi`.

    Returns:
        ``(t1, t2)`` computed from :math:`\Gamma_1`, :math:`\Gamma_\phi`.

    """
    t1 = np.inf if relaxation_rate <= 0 else 1 / relaxation_rate
    total_dephasing = max(0.0, dephasing_rate) + max(0.0, relaxation_rate) / 2
    t2 = np.inf if total_dephasing <= 0 else 1 / total_dephasing
    return t1, t2


def _depolarizing_error_beyond_thermal(
    target_gate: Operator, thermal_error: QuantumError, num_qubits: int, target_fidelity: float
) -> float:
    """Depolarizing error rate that, on top of thermal relaxation, brings the gate down to ``target_fidelity``.

    Returns 0 if thermal relaxation alone already explains the infidelity.
    """
    target_ptm = PTM(target_gate)
    noisy_gate_thermal = target_ptm & PTM(SuperOp(thermal_error))
    fidelity_thermal = average_gate_fidelity(noisy_gate_thermal, target_ptm)

    if fidelity_thermal <= target_fidelity:
        return 0.0

    raw_error = depolarization_probability_from_infidelity(1 - target_fidelity, num_qubits)
    thermal_to_depolarization = depolarization_probability_from_infidelity(1 - fidelity_thermal, num_qubits)

    return raw_error - thermal_to_depolarization


def get_depolarizing_error_parameters_prx(
    t1_time: float, t2_time: float, gate_duration: float, target_fidelity: float
) -> float:
    """Get the depolarizing error rate matching the target fidelity of a single-qubit gate.

    Args:
        t1_time: T1 time of the qubit.
        t2_time: T2 time of the qubit.
        gate_duration: Duration of the gate.
        target_fidelity: Target fidelity of the gate.

    Returns:
        The depolarizing error rate on top of thermal relaxation.

    """
    return _depolarizing_error_beyond_thermal(
        Operator(RGate(np.pi / 2, 0.0).to_matrix()),
        thermal_relaxation_error(t1_time, t2_time, gate_duration),
        1,
        target_fidelity,
    )


def get_depolarizing_error_parameters_cz(
    t1_time_one: float,
    t2_time_one: float,
    t1_time_two: float,
    t2_time_two: float,
    gate_duration: float,
    target_fidelity: float,
) -> float:
    """Get the depolarizing error rate matching the target fidelity of a two-qubit gate.

    Args:
        t1_time_one: T1 time of the first qubit.
        t2_time_one: T2 time of the first qubit.
        t1_time_two: T1 time of the second qubit.
        t2_time_two: T2 time of the second qubit.
        gate_duration: Duration of the two qubit gate.
        target_fidelity: Target fidelity of the two qubit gate.

    Returns:
        The depolarizing error rate on top of thermal relaxation.

    """
    thermal_one = thermal_relaxation_error(t1_time_one, t2_time_one, gate_duration)
    thermal_two = thermal_relaxation_error(t1_time_two, t2_time_two, gate_duration)
    return _depolarizing_error_beyond_thermal(
        Operator(CZGate().to_matrix()), thermal_one.tensor(thermal_two), 2, target_fidelity
    )
