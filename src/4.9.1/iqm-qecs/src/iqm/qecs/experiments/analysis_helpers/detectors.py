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

"""Collection of experiment utilities."""

from collections.abc import Callable
import functools
import inspect
import logging
from typing import Any, TypeVar, cast

import numpy as np
from pandas import MultiIndex
import stim
import xarray as xr

logger = logging.getLogger(__name__)


_R = TypeVar("_R")

TIME_COORD_INDEX = 2
"""Index of the time entry in detector coordinates ``(x, y, t, *extra_coords)``."""


def _with_components(fn: Callable[..., _R]) -> Callable[..., _R]:
    """Wrap a circuit function to satisfy the EXA circuit-generation interface.

    The EXA framework requires circuit-generation functions to accept ``components``
    as their first argument. This wrapper prepends that parameter to *fn*'s
    signature (so framework introspection works correctly) while keeping the
    underlying function free of the EXA dependency.

    Args:
        fn: A circuit-generation function whose first parameter is NOT ``components``.

    Returns:
        A new callable with ``components`` prepended as the first parameter.

    """

    @functools.wraps(fn)
    def wrapper(components: Any, *args: Any, **kwargs: Any) -> _R:
        return fn(*args, **kwargs)

    orig_sig = inspect.signature(fn)
    components_param = inspect.Parameter("components", inspect.Parameter.POSITIONAL_OR_KEYWORD)
    cast(Any, wrapper).__signature__ = orig_sig.replace(parameters=[components_param, *orig_sig.parameters.values()])
    return wrapper


def compute_detector_correlations(detection_samples: np.ndarray) -> np.ndarray:
    """Compute the detector correlation matrix :math:`p_{ij}`.

    Uses equation (S11) from :cite:`Chen2021Repetition`, based on the detection event fractions.

    Args:
        detection_samples: Measured detection events, numpy array of shape ``(shots, n_detectors)``,
            as returned by stim's detector sampler.

    Returns:
        A numpy array of shape ``(n_detectors, n_detectors)``, corresponding to the correlation
        matrix :math:`p_{ij}`, where e.g. in a memory experiment ``n_detectors = n_ancillas x cycles``.

    """
    # Transpose to (n_detectors, shots); np.float32 to ensure BLAS
    det_events = detection_samples.T.astype(np.float32)
    repetitions = det_events.shape[1]

    single_def = np.mean(det_events, axis=1)
    joint_def = np.matmul(det_events, det_events.T) / repetitions  # Removes the shots dimension
    numerator = 4 * (joint_def - np.outer(single_def, single_def))
    denominator = 1 - 2 * single_def[:, None] - 2 * single_def[None, :] + 4 * joint_def
    ratio = np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=np.float32), where=denominator != 0)
    if np.any(ratio > 1):
        logger.warning(
            "Detected non-physical (negative) edge probabilities while computing correlation matrix."
            " Setting them to NaN. Data might be too noisy for accurate estimation."
        )
    with np.errstate(invalid="ignore"):  # Already warned above; sqrt of the negatives yields the NaNs
        corr_mat = 0.5 - 0.5 * np.sqrt(1 - ratio)

    np.fill_diagonal(corr_mat, 0)

    return corr_mat


def compute_space_averaged_detector_autocorrelations(
    detection_samples: np.ndarray,
    dem: stim.DetectorErrorModel,
    cycle_gaps: list[int],
    start_cycle: int = 0,
    end_cycle: int | None = None,
) -> dict[int, np.float32]:
    """Compute the space-averaged detector autocorrelation as a function of the gap between QEC rounds.

    For each cycle gap ``tau``, average the covariance between the detection events of the same detector position at
    cycles ``t`` and ``t + tau`` over all positions and all ``t`` in the selected cycle range. Uses equation (10) from
    :cite:`Hefei2025Leakage` paper supplementary material.

    Assumptions:
        - Detector coordinates follow the layout expected by ``get_detector_index_to_position_time_map``.
        - Assumes that all detectors have coordinates with the same dimensionality.

    Args:
        detection_samples: Measured detection events, numpy array of shape ``(shots, n_detectors)``,
            as returned by stim's detector sampler.
        dem: Detector error model (``stim.DetectorErrorModel``) corresponding to the circuit which was sampled to
            produce `detection_samples`.
        cycle_gaps: List of QEC cycle gaps to calculate the autocorrelation over.
        start_cycle: The first QEC cycle to consider when calculating autocorrelation. Set higher than 0 if for example
            you want to skip initialization cycles.
        end_cycle: The final QEC cycle to consider when calculating autocorrelation. Defaults to the final time value in
            the experiment.

    Returns:
        A dictionary of (int, np.float32) pairs whose keys are the cycle gaps given as input, and whose values
        are the averaged autocorrelations (covariances) for that cycle gap over the provided detection_samples.

    """
    # Compute covariance matrix
    det_events = detection_samples.T.astype(np.float32)
    repetitions = det_events.shape[1]
    single_def = np.mean(det_events, axis=1)
    joint_def = np.matmul(det_events, det_events.T) / repetitions  # Removes the shots dimension
    cov_mat_flat = joint_def - np.outer(single_def, single_def)

    # mapping to coordinates directly
    index_to_coords = get_detector_index_to_position_time_map(dem)
    all_det_coords = np.array([index_to_coords[ind] for ind in range(cov_mat_flat.shape[1])], dtype=int)
    num_dimensions = 2  # this is always 2 after applying the index_to_coords mapping
    max_dims = tuple(int(coord) for coord in all_det_coords.max(axis=0) + 1)
    final_shape = max_dims + max_dims  # this might fail in higher dimensions

    # Any nan elements which persist after the broadcast represent spatial coordinates at which there is no detector.
    cov_mat = np.full(final_shape, np.nan, dtype=np.float32)

    indices = [
        *(all_det_coords[:, d][:, np.newaxis] for d in range(num_dimensions)),
        *(all_det_coords[:, d][np.newaxis, :] for d in range(num_dimensions)),
    ]

    cov_mat[tuple(indices)] = cov_mat_flat  # numpy broadcasting

    if start_cycle < 0:
        logger.warning(
            "Detector autocorrelations: provided start cycle was negative. Negative cycles are not allowed, so"
            " defaulting to 0."
        )
        start_cycle = 0

    if start_cycle >= cov_mat.shape[1]:
        logger.warning(
            f"Detector autocorrelations: provided start cycle ({start_cycle}) was past the total number of cycles in"
            f" the experiment ({cov_mat.shape[1] - 1}). Defaulting to 0."
        )
        start_cycle = 0

    if end_cycle is None:
        end_cycle = cov_mat.shape[1] - 1
    if end_cycle >= cov_mat.shape[1]:
        logger.warning(
            f"Detector autocorrelations: provided end cycle ({end_cycle}) went over the total number of cycles"
            f" ({cov_mat.shape[1] - 1}) in the experiment. Defaulting to the max number of cycles in the experiment."
        )
        end_cycle = cov_mat.shape[1] - 1

    taus = [tau for tau in cycle_gaps if start_cycle + tau <= end_cycle]
    if len(set(taus)) != len(set(cycle_gaps)):
        logger.warning(
            "Detector autocorrelations: some cycle gaps go beyond the end of the selected slice of the circuit and are"
            " excluded from the analysis."
            f" Excluded cycle gaps: {set(cycle_gaps) - set(taus)}"
        )

    # Slice after recovering time axis for convenience. Could save time by slicing first.
    cov_mat = cov_mat[:, start_cycle : end_cycle + 1, :, start_cycle : end_cycle + 1]
    autocorr_mat = np.diagonal(cov_mat, axis1=0, axis2=2)

    # np.nanmean ignores non-existent detectors
    averaged_autocorrelations = {
        tau: np.nanmean(np.diagonal(autocorr_mat, offset=tau, axis1=0, axis2=1)) for tau in taus
    }

    return averaged_autocorrelations


def get_detector_index_to_position_time_map(dem: stim.DetectorErrorModel) -> dict[int, tuple[int, int]]:
    """Return a map which sends a detector index to a 1d (position_index, time) pair.

    Useful for when one wants only the time coordinate of a detector without the added complexity of (possibly
    non-integer) space coordinates over a possibly unknown number of dimensions.

    Assumptions:

    - Assumes detector indices are continuous over [0, dem.num_detectors).
    - Assumes the time coordinate is integer-valued and is the third coordinate (index ``TIME_COORD_INDEX``) or, in the
      case that there are fewer than three coordinates, that it is the final coordinate.

    Args:
        dem: Stim DetectorErrorModel defining the detectors in a circuit with annotated detector coordinates.

    Returns:
        A dictionary over the detector indices whose values are tuples of the form (position_index, time)
        where position_index is an int which is guaranteed to be unique to the space coordinates of the detector, and
        time is the time coordinate of the detector.

    """
    coordinate_map = dem.get_detector_coordinates()
    all_coordinates = np.array([coordinate_map[x] for x in range(dem.num_detectors)])
    # Coordinates with fewer than three entries have no extra tags, so time is simply the last entry.
    time_index = min(TIME_COORD_INDEX, all_coordinates.shape[1] - 1)
    space_coordinates = np.delete(all_coordinates, time_index, axis=1)
    unique_space_coords = np.unique(space_coordinates, axis=0)
    coord_to_pos_idx = {tuple(coord): pos_idx for pos_idx, coord in enumerate(unique_space_coords)}

    # We cast the time dimension to integers explicitly, so breaking that assumption would immediately break things.
    position_time_map = {
        det_idx: (coord_to_pos_idx[tuple(space_coordinates[det_idx])], int(all_coordinates[det_idx, time_index]))
        for det_idx in range(dem.num_detectors)
    }

    return position_time_map


def get_detector_index_to_qubit_time_map(circuit: stim.Circuit) -> MultiIndex:
    """Map each detector index in a stim circuit to its ``(qubit, time)`` coordinate label.

    Uses ``QUBIT_COORDS`` and ``DETECTOR`` annotations to determine, for each detector index
    from 0 to ``circuit.num_detectors - 1``, which physical qubit (by stim index) it measures
    and at which QEC cycle.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` and ``DETECTOR`` annotations.

    Returns:
        A :class:`pandas.MultiIndex` over ``detector_index`` with levels ``"qubit"`` (str) and
        ``"time"`` (float).

    """
    det_coords_map = circuit.get_detector_coordinates()
    qubit_coords = circuit.get_final_qubit_coordinates()

    xy_to_qidx: dict[tuple[float, float], int] = {}
    for qidx, coords in qubit_coords.items():
        xy_to_qidx[(coords[0], coords[1])] = qidx

    qubit_time_pairs: list[tuple[str, float]] = []
    seen: set[tuple[str, float]] = set()

    for det_idx in range(circuit.num_detectors):
        coords = det_coords_map.get(det_idx, [0.0, 0.0, 0.0])
        x, y = coords[0], coords[1]
        t = coords[2] if len(coords) > 2 else 0.0
        qidx = xy_to_qidx.get((x, y))
        qubit_label = str(qidx) if qidx is not None else f"({x}, {y})"

        while (qubit_label, t) in seen:
            t += 1
        seen.add((qubit_label, t))
        qubit_time_pairs.append((qubit_label, t))

    return MultiIndex.from_tuples(qubit_time_pairs, names=["qubit", "time"])


def remap_detectors_to_qubit_time(values: np.ndarray, circuit: stim.Circuit) -> xr.DataArray:
    """Reshape a per-detector array into a ``(qubit, time)`` DataArray using circuit coordinates.

    Args:
        values: Array of length ``circuit.num_detectors``, one value per detector index.
        circuit: Stim circuit whose ``DETECTOR``/``QUBIT_COORDS`` define the qubit/time mapping.

    Returns:
        DataArray with dimensions ``qubit`` (str) and ``time`` (float).

    """
    qubit_time_index = get_detector_index_to_qubit_time_map(circuit)
    unstacked = xr.DataArray(values, dims=["detector_index"], coords={"detector_index": qubit_time_index}).unstack()
    unstacked["qubit"] = unstacked.qubit.astype(str)
    return unstacked


def get_detector_bulk_average(det_prob: xr.DataArray) -> dict[str, float]:
    """Compute per-qubit bulk-average detection-event fractions.

    Excludes the first and last time steps when computing the average,
    falling back to all time steps when the circuit has two or fewer rounds.

    Args:
        det_prob: Detection event fractions with ``qubit`` and ``time`` dimensions.

    Returns:
        Dictionary mapping qubit name to its bulk-average detection event fraction.

    """
    time_vals = sorted(det_prob.coords["time"].values)
    bulk_times = time_vals[1:-1] if len(time_vals) > 2 else time_vals
    return {
        str(qubit): (
            float(det_prob.sel(qubit=qubit, time=bulk_times).mean())
            if bulk_times
            else float(det_prob.sel(qubit=qubit).mean())
        )
        for qubit in det_prob.qubit.values
    }


def compute_detection_probabilities(
    circuit: stim.Circuit,
    detection_samples: np.ndarray,
) -> xr.DataArray:
    """Compute per-detector detection-event fractions organized by qubit and time.

    Uses detector coordinates from the stim circuit to organize boolean
    detection samples into a ``(qubit, time)`` DataArray of detection event
    fractions.

    Args:
        circuit: Stim circuit with ``QUBIT_COORDS`` and ``DETECTOR`` annotations.
        detection_samples: Boolean array of shape ``(shots, n_detectors)``.

    Returns:
        DataArray with dimensions ``qubit`` (str) and ``time`` (float).

    """
    det_probs = detection_samples.astype(float).mean(axis=0)
    return remap_detectors_to_qubit_time(det_probs, circuit)
