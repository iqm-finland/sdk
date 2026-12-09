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

"""Analyze helper function for single qubit and two qubit RB"""

import numpy as np
import xarray as xr


def compute_fidelity(
    depolarization_probability: xr.DataArray,
    depolarization_probability_stddev: xr.DataArray,
    qubit_count: int,
    gates_per_clifford: float | None = None,
) -> tuple[xr.DataArray, ...]:
    """Compute CLifford and gate fidelities and uncertainties from RB experiment.

    Args:
        depolarization_probability: Array of depolarization probabilities.
        depolarization_probability_stddev: Array of the standard deviation of the depolarization probabilities.
        qubit_count: Number of qubits.
        gates_per_clifford: Number of gates constituting a clifford gate.

    Returns:
        * Array of average Clifford fidelities, calculated from the baseline.
        * Array of the standard deviation of the average Clifford fidelities.
        * Array of fidelities of the interleaved gates. Returned only if ``gates_per_clifford`` is given.
        * Array of the standard deviation of the fidelities of interleaved gates. Returned only
          if ``gates_per_clifford`` is given.

    """
    probability = 1 - depolarization_probability
    fidelity_per_clifford = probability + (1 - probability) / (2**qubit_count)
    fidelity_per_clifford_stddev = (1 - 1 / (2**qubit_count)) * depolarization_probability_stddev

    if gates_per_clifford is None:
        return fidelity_per_clifford, fidelity_per_clifford_stddev

    fidelity_per_gate = 1 - (1 - fidelity_per_clifford) / gates_per_clifford
    fidelity_per_gate_stddev = depolarization_probability_stddev / (2 * gates_per_clifford)

    return fidelity_per_clifford, fidelity_per_clifford_stddev, fidelity_per_gate, fidelity_per_gate_stddev


def compute_interleaved_fidelities(
    depol_p: xr.DataArray,
    depol_p_stddev: xr.DataArray,
    gate_dimension_name: str,
    name_for_no_gate: str,
    qubit_count: int,
    interleaved_gate_counts: dict[str, int],
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray, xr.DataArray]:
    """Compute interleaved fidelities and uncertainties from RB experiment.

    Args:
        depol_p: Array of depolarization probabilities.
        depol_p_stddev: Array of the standard deviation of the depolarization probabilities.
        gate_dimension_name: Name of the dimension in `depol_p` which specifies the interleaved gate.
        name_for_no_gate: Key in `gate_dimension_name` which corresponds to having no interleaved gate (the baseline).
        qubit_count: Number of qubits.
        interleaved_gate_counts: Dict indicating how many times each interleaved gate is repeated.

    Returns:
        fidelity_per_clifford: Array of average Clifford fidelities, calculated from the baseline.
        fidelity_per_clifford_stddev: Standard deviation of `fidelity_per_clifford`.
        fidelity_per_interleaved_gate: Array of fidelities of the interleaved gates.
        fidelity_per_interleaved_gate_stddev: Standard deviation of `fidelity_per_interleaved_gate`.

    """
    standard_rb_slice = {gate_dimension_name: name_for_no_gate}
    fidelity_per_clifford, fidelity_per_clifford_stddev = compute_fidelity(
        depolarization_probability=depol_p.sel(standard_rb_slice),
        depolarization_probability_stddev=depol_p_stddev.sel(standard_rb_slice),
        qubit_count=qubit_count,
    )
    p_rb = 1 - depol_p.sel(standard_rb_slice)
    p_irb = 1 - depol_p
    fidelity = p_irb / p_rb + (1 - p_irb / p_rb) / (2**qubit_count)
    fidelity_factor = xr.ones_like(fidelity)
    if interleaved_gate_counts:
        for gate in fidelity_factor.coords[gate_dimension_name]:
            if not (count := interleaved_gate_counts[gate.item()]):
                count = 1
            fidelity_factor.loc[{gate_dimension_name: gate.item()}] = 1 / count
    fidelity_per_interleaved_gate = fidelity**fidelity_factor

    stddev_depol_rb = depol_p_stddev.sel(standard_rb_slice)
    stddev_depol_irb = depol_p_stddev
    stddev_fidelity = (
        (1 - 1 / 2**qubit_count) / p_rb * np.sqrt(stddev_depol_irb**2 + (p_irb**2) * (stddev_depol_rb**2) / (p_rb**2))
    )
    fidelity_per_interleaved_gate_stddev = np.abs(
        fidelity_per_interleaved_gate * fidelity_factor * stddev_fidelity / fidelity
    )
    # Above, the "no gate" slice is calculated wrong, as it compares the baseline to the baseline.
    # So, we replace it manually with the baseline here.
    fidelity_per_interleaved_gate.loc[{gate_dimension_name: name_for_no_gate}] = fidelity_per_clifford
    fidelity_per_interleaved_gate_stddev.loc[{gate_dimension_name: name_for_no_gate}] = fidelity_per_clifford_stddev
    return (
        fidelity_per_clifford,
        fidelity_per_clifford_stddev,
        fidelity_per_interleaved_gate,
        fidelity_per_interleaved_gate_stddev,
    )
