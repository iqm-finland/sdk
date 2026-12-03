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

"""Surface code framework utils."""

from enum import StrEnum
from typing import overload

import lmfit
from lmfit.model import ModelResult
import numpy as np
import stim

from iqm.cpc.compiler.dd import generate_phases_of_urn_sequence  # noqa: F401
from iqm.qecs.enums import SurfaceStabilizerType  # noqa: F401
from iqm.qecs.experiments.analysis_helpers.detectors import compute_detection_probabilities


class SurfaceExperimentType(StrEnum):
    """Allowed values for :attr:`SurfaceFramework.experiment`."""

    MEMORY = "memory"
    """Standard X or Z basis memory experiment."""
    STABILITY_X = "stability_x"
    """Full stability experiment with X boundary."""
    STABILITY_Z = "stability_z"
    """Full stability experiment with Z boundary."""
    HALF_STABILITY_X = "half_stability_x"
    """Half stability experiment with X boundary."""
    HALF_STABILITY_Z = "half_stability_z"
    """Half stability experiment with Z boundary."""


def surface_measurements(ancilla_results: np.ndarray, data_results: np.ndarray) -> np.ndarray:
    """Put the surface code results into the measurement order of the surface code circuits.

    Every cycle all ancillas by index, followed by all data qubits at the end.

    Args:
        ancilla_results: Array of ancilla results of the shape ``(num_ancilla, cycle_count, repetitions)``.
        data_results: Array of data qubit results of the shape ``(num_data, repetitions)``.

    Returns:
        Boolean measurements of the shape ``(repetitions, num_measurements)``.

    """
    repetitions = ancilla_results.shape[-1]
    ancilla_measurements = ancilla_results.transpose(1, 0, 2).reshape(-1, repetitions)
    return np.concatenate([ancilla_measurements, data_results]).T.astype(bool)


def split_surface_measurements(
    measurements: np.ndarray, num_ancilla: int, num_data: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split the measurements of a surface code circuit into ancilla and data qubit results.

    The inverse of :func:`surface_measurements`.

    Args:
        measurements: Measurements of the shape ``(repetitions, num_measurements)``, as sampled from the circuit.
        num_ancilla: Number of ancilla qubits.
        num_data: Number of data qubits.

    Returns:
        Ancilla results of the shape ``(num_ancilla, cycle_count, repetitions)``, and data qubit results of the
        shape ``(num_data, repetitions)``.

    """
    repetitions = measurements.shape[0]
    ancilla_results = measurements[:, :-num_data].T.reshape(-1, num_ancilla, repetitions).transpose(1, 0, 2)
    return ancilla_results, measurements[:, -num_data:].T


def ancilla_detection_probability(
    circuit: stim.Circuit, detection_events: np.ndarray, num_ancilla: int, cycle_count: int
) -> np.ndarray:
    """Get the detection probability per ancilla and cycle.

    The surface code circuits index ancilla ``i`` as Stim qubit ``i``, so the detection probability of a detector is
    placed by its qubit and time. Where an ancilla has no detector, e.g. in the first and last cycle of the ancillas
    not in the basis of the initial state, the detection probability is NaN.

    Args:
        circuit: Stim circuit of the experiment, defining the detectors.
        detection_events: Boolean detection events of the shape ``(repetitions, num_detectors)``.
        num_ancilla: Number of ancillas.
        cycle_count: Number of cycles.

    Returns:
        Detection probability of the shape ``(num_ancilla, cycle_count + 1)``.

    """
    detection_probability = compute_detection_probabilities(circuit, detection_events)
    return detection_probability.reindex(
        qubit=[str(i) for i in range(num_ancilla)], time=np.arange(cycle_count + 1)
    ).values


@overload
def logical_error_rate(n: np.ndarray, a: float, b: float, c: float) -> np.ndarray: ...


@overload
def logical_error_rate(n: int, a: float, b: float, c: float) -> float: ...


def logical_error_rate(n: int | np.ndarray, a: float, b: float, c: float) -> float | np.ndarray:
    """Calculate the logical error rate of QEC cycle ``n`` using the Gompertz model ``a * exp(-b * exp(-c * n))``.

    For more details about the model see arXiv:2211.04728.

    Args:
        n: QEC cycle index, or an array of them.
        a: Asymptotic logical error rate per QEC cycle.
        b: Gompertz displacement constant.
        c: Gompertz growth constant.

    Returns:
        Logical error rate of QEC cycle ``n``, of the same shape as ``n``.

    """
    return a * np.exp(-b * np.exp(-c * n))


def logical_error_probability_func(cycles: list[int], const_a: float, const_b: float, const_c: float) -> list[float]:
    """Return logical error probabilities for given model.

    Args:
        cycles: List of cycle count.
        const_a: Model constant.
        const_b: Model constant.
        const_c: Model constant.

    Returns:
        Logical error probability after each cycle count in ``cycles``.

    """
    output_list: list[float] = []
    for cycle in cycles:
        product = 1.0
        for idx in range(1, int(cycle) + 1):
            product *= 1 - 2 * logical_error_rate(idx, const_a, const_b, const_c)
        output_list.append(0.5 * (1 - product))
    return output_list


def logical_memory_fit(logical_error: list[float], logical_error_stderr: list[float], cycles: list[int]) -> ModelResult:
    """Fit the logical error probability with the Gompertz model of the per-cycle logical error rate.

    The model is :func:`logical_error_probability_func`, with :func:`logical_error_rate` as the per-cycle rate.

    Args:
        logical_error: Logical error experimental results.
        logical_error_stderr: Logical error standard error experimental results.
        cycles: List of cycle index.

    Returns:
        Fitting results.

    """
    regressor = lmfit.Model(logical_error_probability_func)
    params = lmfit.create_params(
        const_a={"value": 0.10, "min": 0, "max": 1},
        const_b={"value": 0.04, "min": 0},
        const_c={"value": 0.04, "min": 0},
    )
    weights = np.nan_to_num(1.0 / np.array(logical_error_stderr), nan=0.0, posinf=0.0, neginf=0.0)
    results = regressor.fit(np.array(logical_error), cycles=cycles, params=params, weights=weights)

    return results


def simple_logical_memory_fit(
    logical_error: list[float], logical_error_stderr: list[float], cycles: list[int]
) -> tuple[float, float, ModelResult]:
    """Fit the logical fidelity as an exponential function of the QEC cycle count.

    Args:
        logical_error: Logical error experimental results.
        logical_error_stderr: Logical error standard error experimental results.
        cycles: List of cycle index.

    Returns:
        Logical error rate per cycle, uncertainty and fitting results.

    """

    def linear_func(x: np.ndarray, slope: float, offset: float) -> np.ndarray:
        return slope * x + offset

    regressor = lmfit.Model(linear_func)
    params = lmfit.create_params(slope=0.10, offset=0.04)

    log_logical_fidelity = np.array([np.log(1 - 2 * error) for error in logical_error])
    log_logical_fidelity_stderr = np.array(
        [2 * stderr / np.float64(1 - 2 * error) for stderr, error in zip(logical_error_stderr, logical_error)]
    )
    weights = np.nan_to_num(1.0 / log_logical_fidelity_stderr, nan=0.0, posinf=0.0, neginf=0.0)

    # Mask data for nan and infinite values
    cycles = np.array(cycles)  # type: ignore[assignment]
    masked_log_logical_fidelity = log_logical_fidelity[np.isfinite(log_logical_fidelity)]
    masked_cycle = cycles[np.isfinite(log_logical_fidelity)]
    masked_weights = weights[np.isfinite(log_logical_fidelity)]

    results = regressor.fit(masked_log_logical_fidelity, x=masked_cycle, params=params, weights=masked_weights)

    return (
        0.5 * (1 - np.exp(results.best_values["slope"])),
        0.5 * np.exp(results.best_values["slope"]) * results.params["slope"].stderr,
        results,
    )


def get_ler_from_experiment(
    error_probability: list[float], error_probability_stderr: list[float]
) -> tuple[list[float], list[float]]:
    """Calculate logical error rate and standard rate from the experimental logical error probability.

    Args:
        error_probability: Logical error probability experimental results.
        error_probability_stderr: Standard error of experimental logical error probability results.

    Returns:
        list of logical error rate and standard error.

    """
    fidelity = [1.0] + [1 - 2 * error for error in error_probability]
    error_probability_stderr = [0.0] + error_probability_stderr
    output_ler: list[float] = []
    output_ler_stderr: list[float] = []
    for idx in range(1, len(fidelity)):
        output_ler.append(0.5 - 0.5 * fidelity[idx] / fidelity[idx - 1] if fidelity[idx - 1] > 0 else output_ler[-1])
        nominator = (
            fidelity[idx - 1] * error_probability_stderr[idx] - fidelity[idx] * error_probability_stderr[idx - 1]
        )
        output_ler_stderr.append(abs(nominator) / fidelity[idx - 1] ** 2 if fidelity[idx - 1] > 0 else 0)

    return output_ler, output_ler_stderr
