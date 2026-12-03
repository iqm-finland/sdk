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

"""Fitting utilities for QEC memory experiments."""

from collections.abc import Mapping
import logging
from typing import SupportsFloat

import lmfit
from lmfit.model import ModelResult
import numpy as np
from numpy.polynomial import Polynomial

from exa.common.data import Parameter
from exa.core.model_selection_fitter.models import DoubleExponentialDecay, ExponentialDecayWithOffset

logger = logging.getLogger(__name__)

LOGICAL_ERROR_RATE_FIT = Parameter("logical_error_rate_fit", "Logical Error Rate (LER) Fit")
LOGICAL_ERROR_RATE_FIT_STDERR = Parameter("logical_error_rate_fit_stderr", "Logical Error Rate Fit Stderr")
LOGICAL_ERROR_RATE_FIT_OFFSET = Parameter("logical_error_rate_fit_offset", "Logical Error Rate Fit Offset (SPAM)")

CYCLE_COUNT_DIM = "observable_cycle_count"
"""Dimension name for cycle count in the unstacked logical-error-probability array."""


def simple_logical_memory_fit(
    logical_error: np.ndarray, logical_error_stderr: np.ndarray, cycles: np.ndarray
) -> tuple[float, float, float]:
    r"""Model the logical fidelity as an exponential function of QEC cycle count and fit to data.

    Fits :math:`\log(1 - 2p_L)` as a linear function of cycle count (slope + offset) and
    extracts the per-cycle logical error rate from the fitted slope.

    Args:
        logical_error: Logical error probability at each cycle count.
        logical_error_stderr: Standard error of the logical error probability at each cycle count.
        cycles: Cycle counts corresponding to each entry in ``logical_error``. Accepts lists or arrays.

    Returns:
        Tuple of (logical_error_rate, logical_error_rate_stderr, offset).
        Entries with non-finite log-fidelity are masked before fitting. If exactly one finite point
        remains the fit is underdetermined, and the closed-form single-point estimate from
        :func:`point_logical_memory_estimate` is returned instead, with a zero offset.
        Returns (nan, nan, nan) if no finite point exists or the fit fails.

    """

    def linear_func(x: np.ndarray, slope: float, offset: float) -> np.ndarray:
        return slope * x + offset

    regressor = lmfit.Model(linear_func)
    params = lmfit.create_params(slope=-0.1, offset=0.0)

    cycles = np.asarray(cycles)
    log_fidelity = np.array([np.log(1 - 2 * p) for p in logical_error])
    log_fidelity_stderr = np.array(
        [2 * se / np.float64(1 - 2 * p) for se, p in zip(logical_error_stderr, logical_error)]
    )
    weights = np.nan_to_num(1.0 / log_fidelity_stderr, nan=0.0, posinf=0.0, neginf=0.0)
    finite_mask = np.isfinite(log_fidelity)
    n_finite = int(finite_mask.sum())
    if n_finite == 0:
        logger.warning("LER fit skipped: no finite data points.")
        return float("nan"), float("nan"), float("nan")
    if n_finite == 1:
        return point_logical_memory_estimate(
            np.asarray(logical_error)[finite_mask],
            np.asarray(logical_error_stderr)[finite_mask],
            cycles[finite_mask],
        )

    try:
        # scale_covar=True multiplies the covariance by redchi, correcting for the fact that
        # the input se is the average Beta CI half-width rather than sigma itself.
        result = regressor.fit(
            log_fidelity[finite_mask],
            x=cycles[finite_mask],
            params=params,
            weights=weights[finite_mask],
            scale_covar=True,
        )
    except Exception:
        logger.warning("LER fit failed.", exc_info=True)
        return float("nan"), float("nan"), float("nan")

    slope = result.best_values["slope"]
    slope_stderr = result.params["slope"].stderr
    ler_stderr = 0.5 * np.exp(slope) * slope_stderr if slope_stderr is not None else float("nan")
    return 0.5 * (1 - np.exp(slope)), ler_stderr, result.best_values.get("offset", float("nan"))


def point_logical_memory_estimate(
    logical_error: np.ndarray, logical_error_stderr: np.ndarray, cycles: np.ndarray
) -> tuple[float, float, float]:
    r"""Estimate the per-cycle logical error rate from a single (cycle count, logical error) point.

    Treating each QEC cycle as an independent binomial trial with per-cycle logical error rate
    :math:`\epsilon`, the cumulative logical error probability after :math:`t` cycles is the
    probability of an odd number of logical errors, :math:`p_L = \frac{1}{2}(1 - (1 - 2\epsilon)^t)`.
    Solving for :math:`\epsilon` gives :math:`\epsilon = \frac{1}{2}(1 - (1 - 2 p_L)^{1/t})`, and the
    standard error is propagated through that expression. See :cite:`Google2024Surface` Section VI. B.
    for details.

    This is the same model as :func:`simple_logical_memory_fit` with the SPAM offset forced to zero,
    so any state-preparation and measurement error is absorbed into the returned rate.

    Args:
        logical_error: Logical error probability, single element.
        logical_error_stderr: Standard error of the logical error probability, single element.
        cycles: Cycle count, single element.

    Returns:
        Tuple of (logical_error_rate, logical_error_rate_stderr, offset), where offset is always 0.
        Returns (nan, nan, nan) if the cycle count is not positive or the logical fidelity
        :math:`1 - 2 p_L` is not positive.

    """
    logical_error_probability = float(np.asarray(logical_error).reshape(-1)[0])
    stderr = float(np.asarray(logical_error_stderr).reshape(-1)[0])
    cycle_count = float(np.asarray(cycles).reshape(-1)[0])

    fidelity = 1 - 2 * logical_error_probability
    if cycle_count <= 0 or not np.isfinite(fidelity) or fidelity <= 0:
        logger.warning("Point LER estimate skipped: cycle count %s, logical fidelity %s.", cycle_count, fidelity)
        return float("nan"), float("nan"), float("nan")

    logical_error_rate = 0.5 * (1 - fidelity ** (1 / cycle_count))
    logical_error_rate_stderr = stderr * fidelity ** (1 / cycle_count - 1) / cycle_count
    return logical_error_rate, logical_error_rate_stderr, 0.0


def lambda_fit(
    logical_error_rate: np.ndarray, logical_error_rate_stderr: np.ndarray, distances: np.ndarray
) -> tuple[float, float, float]:
    r"""Fit the error suppression factor of a code family.

    Models the logical error rate as :math:`\varepsilon_d = C \Lambda^{-(d+1)/2}`, which is a
    linear fit of :math:`\log \varepsilon_d` against :math:`(d+1)/2` with slope
    :math:`-\log \Lambda`. See :cite:`Google2024Surface` Section VI. A. for details.

    Args:
        logical_error_rate: Logical error rate at each code distance.
        logical_error_rate_stderr: Standard error of the logical error rate at each distance.
        distances: Code distances corresponding to each entry in ``logical_error_rate``.

    Returns:
        Tuple of (lambda, lambda_stderr, prefactor).
        Returns (nan, nan, nan) if fewer than 2 finite points exist or the fit fails.

    """

    def linear_func(x: np.ndarray, slope: float, offset: float) -> np.ndarray:
        return slope * x + offset

    distances = np.asarray(distances, dtype=float)
    logical_error_rate = np.asarray(logical_error_rate, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_error = np.log(logical_error_rate)
        log_error_stderr = np.asarray(logical_error_rate_stderr, dtype=float) / logical_error_rate
        weights = np.nan_to_num(1.0 / log_error_stderr, nan=0.0, posinf=0.0, neginf=0.0)
    finite_mask = np.isfinite(log_error)
    if finite_mask.sum() < 2:
        logger.warning("Lambda fit skipped: fewer than two finite data points.")
        return float("nan"), float("nan"), float("nan")

    regressor = lmfit.Model(linear_func)
    params = lmfit.create_params(slope=-1.0, offset=0.0)
    try:
        result = regressor.fit(
            log_error[finite_mask],
            x=(distances[finite_mask] + 1) / 2,
            params=params,
            weights=weights[finite_mask],
            scale_covar=True,
        )
    except Exception:
        logger.warning("Lambda fit failed.", exc_info=True)
        return float("nan"), float("nan"), float("nan")

    slope = result.best_values["slope"]
    slope_stderr = result.params["slope"].stderr
    suppression = float(np.exp(-slope))
    suppression_stderr = suppression * slope_stderr if slope_stderr is not None else float("nan")
    return suppression, float(suppression_stderr), float(np.exp(result.best_values["offset"]))


def loglinear_regression(data: Mapping[int, SupportsFloat]) -> tuple[np.ndarray, float, float]:
    """Fits an exponential decay function to the provided data via log-linear regression.

    Args:
        data: A dictionary of (int, float) pairs whose keys are the x-axis and whose values are the
            y-axis of some experimental dataset.

    Returns:
        A list of values for each point on the x-axis in the provided experimental data, corresponding to
        the value of the fitted exponential decay function at that x-value.
        The second return value is the fitted amplitude ``a`` of the exponential decay function ``a * b**x``.
        The third return value is the fitted per-step decay factor ``b`` of the exponential decay function.

    """
    keys = np.array(list(data.keys()))
    values = np.array(list(data.values()))

    if keys.shape[0] < 2:
        logger.warning("Log-linear regression: too few values provided to accurately fit. Returning nans.")
        return np.array([np.nan] * len(keys)), np.nan, np.nan

    if np.any(values <= 0) or np.any(values > 1):
        logger.warning(
            "Log-linear regression: data is outside of the expected range. Values not between 0 and 1 will not fit"
            " well. Returning nans."
        )
        return np.array([np.nan] * len(keys)), np.nan, np.nan

    p = Polynomial.fit(keys, np.log(values), deg=1)
    fitted_vals = np.exp([float(p(key)) for key in keys])
    return fitted_vals, np.exp(p.convert().coef[0]), np.exp(p.convert().coef[1])


def stability_fit(
    error_probability: list[float], error_probability_stderr: list[float], cycles: list[int]
) -> ModelResult:
    """Model the stability as a double exponential function of the QEC cycle count and fit it to the data.

    Args:
        error_probability: Logical error experimental results.
        error_probability_stderr: Logical error standard error experimental results.
        cycles: List of cycle index.

    Returns:
        Fit result of the double exponential model.

    """
    cyc = np.array(cycles)
    prop = np.array(error_probability)
    stderr = np.array(error_probability_stderr)

    double_exp = DoubleExponentialDecay()
    double_exp.set_param_hint("a1", value=1, vary=False)
    double_exp.set_param_hint("a2", value=0.2, min=0, max=1)
    double_exp.set_param_hint("rate1", value=2.5, min=-5, max=5)
    double_exp.set_param_hint("rate2", value=1.05, min=-1.2, max=1.2)
    double_exp_out = double_exp.fit(prop, weights=1 / stderr**2, x=cyc)
    return double_exp_out


def fit_leakage_probability(
    leakage_probability: np.ndarray, cycles: np.ndarray
) -> tuple[float, float, float, float, float, float, float, float, np.ndarray]:
    """Fit leakage probability with function ``a * (1 - exp(-x * b)) + offset``.

    Calculate the initial leakage rate as ``a * b``.

    Args:
        leakage_probability: Leakage probability at each cycle count.
        cycles: List of cycle index.

    Returns:
        a, a_stderr, b, b_stderr, offset, offset_stderr, initial_leakage, initial_leakage_stderr and the fitted curve
        evaluated at ``cycles``.

    """
    # fit with A.exp(-x/tau) + y_0
    exp_decay = ExponentialDecayWithOffset()
    exp_decay.set_param_hint("A", value=0.01, min=-1, max=1)
    exp_decay.set_param_hint("tau", value=5, min=1, max=1000)
    exp_decay.set_param_hint("y_0", value=0.0, min=-1, max=1)
    results = exp_decay.fit(leakage_probability, x=cycles)

    # identify to a*(1 - np.exp(-x * b)) + offset
    a = -results.best_values["A"]
    b = 1 / results.best_values["tau"]
    offset = results.best_values["y_0"] - a
    initial_leakage_rate = a * b

    a_stderr = results.params["A"].stderr
    b_stderr = results.params["tau"].stderr / (results.best_values["tau"] ** 2)
    offset_stderr = (results.params["y_0"].stderr ** 2 + a_stderr**2) ** 0.5
    initial_leakage_rate_stderr = ((a * b_stderr) ** 2 + (b * a_stderr) ** 2) ** 0.5

    return (
        a,
        a_stderr,
        b,
        b_stderr,
        offset,
        offset_stderr,
        initial_leakage_rate,
        initial_leakage_rate_stderr,
        results.eval(x=cycles),
    )
