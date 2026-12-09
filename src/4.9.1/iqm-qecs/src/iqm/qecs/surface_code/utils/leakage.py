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

"""Leakage helpers for surface code results with F-state detection."""

import numpy as np


def leakage_masked_arrays(ancilla_results: np.ndarray, data_results: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove repetitions where any qubit has leaked from the results.

    Args:
        ancilla_results: Integer array of ancilla results of the shape ``(num_ancilla, cycle_count, repetitions)``.
        data_results: Integer array of data qubit results of the shape ``(num_data, repetitions)``.

    Returns:
        Ancilla results without leakage shots.
        Data results without leakage shots.

    """
    ancilla_mask = np.bitwise_or.reduce(ancilla_results == 2, axis=(0, 1))
    data_mask = np.bitwise_or.reduce(data_results == 2, axis=0)
    keep = ~ancilla_mask & ~data_mask
    return ancilla_results[:, :, keep].astype(bool), data_results[:, keep].astype(bool)


def leakage_survival_rate_per_cycle(
    ancilla_results: np.ndarray,
    data_results: np.ndarray,
) -> np.ndarray:
    """Calculate the survival rate per cycle against leakage.

    The first array needs to have shape ``(num_ancilla, cycle_count, repetitions)``.
    The second array needs to have shape ``(num_data, repetitions)``.

    The arrays contain all shots, leakage and no leakage included.

    Check first where the leakages are. Add all the leakage detections to a single array of shape
    ``(cycle_count + 1, repetitions)``, where the last row is data qubit leakage. Then, via cumulative sum,
    find the point over cycle_count up to which no leakage has occurred. Return the mean of that number.

    Args:
        ancilla_results: Integer state readout (0, 1 or 2) of the ancillas, of the shape
            ``(num_ancilla, cycle_count, repetitions)``. Boolean results contain no leakage, giving a survival rate
            of 1.
        data_results: Integer state readout (0, 1 or 2) of the data qubits, of the shape ``(num_data, repetitions)``.

    Returns:
        Array of survival probability per cycle, shape ``(cycle_count + 1,)``

    """
    leakage_per_cycle_ancilla = np.sum(ancilla_results == 2, axis=0)
    leakage_per_cycle_data = np.sum(data_results == 2, axis=0)[None]
    all_leakage_per_cycle = np.concatenate([leakage_per_cycle_ancilla, leakage_per_cycle_data], axis=0)
    survived = np.cumsum(all_leakage_per_cycle, axis=0) == 0
    return np.mean(survived, axis=1)
