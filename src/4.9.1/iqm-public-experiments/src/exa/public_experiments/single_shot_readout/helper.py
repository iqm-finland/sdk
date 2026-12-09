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

"""Helper functions for the analysis of single shot readout experiment.

Contains functions to format the single shot readout data, calculate readout
errors, histograms analysis, error budget analysis, etc.
"""

from collections.abc import Callable, Sequence
import logging
from typing import Any, Literal

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import scipy
from scipy.constants import Boltzmann as K_B
from scipy.constants import h as H_P
from scipy.stats import beta, binom
import sklearn
from uncertainties import ufloat, umath
from uncertainties.core import Variable
import xarray as xr

logger = logging.getLogger(__name__)


def model_for_qubit_population(freq_ge: float, g_error: float | Variable) -> float | Variable:
    r"""Two level approximation using Maxwell-Boltzmann distribution.

    The model extracts qubit temperature from the readout error on ground state.

    Args:
        freq_ge: transition frequency in [Hz] between :math:`|g\rangle` and :math:`|e\rangle` states of a qubit.
        g_error: probability of finding a qubit in :math:`|e\rangle` state when it is prepared in :math:`|g\rangle`.

    Returns:
        A qubit temperature in [K].

    """
    try:
        t_qb = H_P * freq_ge / (K_B * umath.log((1 - g_error) / g_error))
    except (ValueError, ZeroDivisionError):  # (negative log failed; g_error=0): impossible to estimate t_qb
        t_qb = np.nan
    return t_qb


def process_histogram(
    g_data: xr.DataArray | np.ndarray,
    e_data: xr.DataArray | np.ndarray,
    rotated_center: float,
    fit_hist: bool = True,
    scale_binwidth_factor: float = 1,
    reference_binning: dict[str, Any] | None = None,
) -> tuple[
    dict[str, Any],
    dict[Any, Any] | None,
    dict[str, float | Variable] | None,
    dict[Any, Any] | None,
]:
    """Computes histograms and optionally fit double Gaussian model.

    Function that processes an xarray dataArray from a single shot readout
    experiment. The raw IQ plane data is aligned and centerd in the IQ plane,
    with the contrast along the I axis and then scaled to a standard deviation
    of 1 assuming that the g and e states are Gaussian along the Q axis. The
    data can be fitted to double Gaussian model. If fitted the error budget
    is also calculated.

    Args:
        g_data: Ground state signal, array of complex numbers.
        e_data: Excited state signal, array of complex numbers.
        rotated_center: Parameter to center and rotate the
            data in the IQ plane.
        fit_hist: If True the double Gaussian is fitted to the histogram.
        scale_binwidth_factor: Float that scales binwidth after automatic sizing
            if needed for better fit. By default, equals unity.
        reference_binning: Optional bin edges and standard deviation, as
            returned by :func:`compute_histogram_binning`, to reuse instead of
            computing new ones from `g_data`/`e_data`.

    Returns:
        A tuple of the scaled histogram dictionary,
        the fit dictionary or None,
        the error budget dictionary or None,
        and the error squared averages or None.

    """
    if fit_hist:
        return process_and_fit_histogram(g_data, e_data, rotated_center, scale_binwidth_factor, reference_binning)
    histograms = _bin_iq_values(g_data, e_data, scale_binwidth_factor, reference_binning)
    scaled_histograms = _scale_histogram_dict(histograms)
    return scaled_histograms, None, None, None


def process_and_fit_histogram(
    g_data: xr.DataArray | np.ndarray,
    e_data: xr.DataArray | np.ndarray,
    rotated_center: float,
    scale_binwidth_factor: float = 1,
    reference_binning: dict[str, Any] | None = None,
) -> tuple[
    dict[str, Any],
    dict[Any, Any] | None,
    dict[str, float | Variable],
    dict[Any, Any] | None,
]:
    """Computes histograms and optionally fit double Gaussian model.

    Function that processes an xarray dataArray from a single shot readout
    experiment. The raw IQ plane data is aligned and centerd in the IQ plane,
    with the contrast along the I axis and then scaled to a standard deviation
    of 1 assuming that the g and e states are Gaussian along the Q axis. The
    data can be fitted to double Gaussian model. If fitted the error budget
    is also calculated.

    Args:
        g_data: Ground state signal, array of complex numbers.
        e_data: Excited state signal, array of complex numbers.
        rotated_center: Parameter to center and rotate the
            data in the IQ plane.
        scale_binwidth_factor: Float that scales binwidth after automatic sizing
            if needed for better fit. By default, equals unity.
        reference_binning: Optional bin edges and standard deviation, as
            returned by :func:`compute_histogram_binning`, to reuse instead of
            computing new ones from `g_data`/`e_data`. Pass the same reference
            when processing two datasets to plot them on a shared x-axis.

    Returns:
        A tuple of the scaled histogram dictionary,
        the fit dictionary
        the error budget dictionary,
        and the error squared averages.

    """
    histograms = _bin_iq_values(g_data, e_data, scale_binwidth_factor, reference_binning)
    scaled_histograms = _scale_histogram_dict(histograms)

    fit_dict = None
    fit_error_square_avg_dict = None

    try:
        fit_dict = _fit_histograms(scaled_histograms, fit_in_log=True)
    except RuntimeError:
        error_budget_dict = {
            "mu_e": np.nan,
            "mu_g": np.nan,
            "overlap_error": np.nan,
            "mixing_error": np.nan,
            "qubit_decay_error": np.nan,
            "gaussian_snr": np.nan,
            "fidelity_histogram_fit": np.nan,
        }
    else:
        std_fit_error = 0.5 * (
            np.sqrt(np.diag(fit_dict["pcov_exp_Q_g"]))[1] + np.sqrt(np.diag(fit_dict["pcov_exp_Q_e"]))[1]
        )
        fit_result = {
            "mu_g": ufloat(fit_dict["mu1_sigma1_mu2_sigma2"][0], np.sqrt(np.diag(fit_dict["pcov_exp_I_interm_g"]))[0]),
            "mu_e": ufloat(fit_dict["mu1_sigma1_mu2_sigma2"][2], np.sqrt(np.diag(fit_dict["pcov_exp_I_interm_e"]))[1]),
            "std": ufloat(fit_dict["mu1_sigma1_mu2_sigma2"][1], std_fit_error),
            "p_g": ufloat(fit_dict["popt_exp_I_g"][0], np.sqrt(np.diag(fit_dict["pcov_exp_I_g"]))[0]),
            "p_e": ufloat(1 - fit_dict["popt_exp_I_e"][0], np.sqrt(np.diag(fit_dict["pcov_exp_I_e"]))[0]),
        }
        fit_error_square_avg_dict = _fit_error_square_avg(scaled_histograms, fit_dict, fit_in_log=False)
        error_budget_dict = _error_budget(
            fit_result["mu_g"],
            fit_result["mu_e"],
            fit_result["p_g"],
            fit_result["p_e"],
            std=fit_result["std"],
        )
        error_budget_dict["mu_g"] = fit_result["mu_g"] * histograms["std"] + rotated_center
        error_budget_dict["mu_e"] = fit_result["mu_e"] * histograms["std"] + rotated_center
    return scaled_histograms, fit_dict, error_budget_dict, fit_error_square_avg_dict


def build_axisdata_y(axis_x, cent_rot_params, scaling_factor):  # noqa: ANN001, ANN201
    """Return IQ-plane classifier-line coordinates for the given x values.

    Args:
        axis_x: x-axis values at which to evaluate the classifier line.
        cent_rot_params: Tuple of center and rotation angle defining the line.
        scaling_factor: Factor used to scale the IQ data before plotting.

    Returns:
        Array of y-axis values of the classifier line at `axis_x`.

    """
    return (
        scaling_factor * np.imag(cent_rot_params[0])
        - scaling_factor * np.real(cent_rot_params[0]) * np.tan(cent_rot_params[1])
        + axis_x * np.tan(cent_rot_params[1])
    )


def create_iq_clouds_plot(
    *,
    data_g: np.ndarray | None = None,
    data_e: np.ndarray | None = None,
    dataset: xr.DataArray | None = None,
    threshold: float | None = None,
    summary_str: str | None = None,
    title: str | None = None,
    cent_rot_params: tuple[complex, float] | None = None,
    classifier: str | None = None,
) -> mpl.figure.Figure:
    """Creates an IQ plot based on the data sent as parameters.

    Args:
        data_g: Ground state signal, array of complex numbers.
        data_e: Excited state signal, array of complex numbers.
        dataset: np.array of complex values in 'readout.result'.
        threshold: Threshold separating ground and excited states.
        summary_str: String that is printed next to the figure.
        title: Plot title.
        cent_rot_params: Parameters to center and rotate the data in the
            IQ plane, if None the values are calculated from the mean and
            using principal component analysis.
        classifier: Name of the classifier used, shown in the plot legend.

    Returns:
        Matplotlib figure object.

    """
    if data_g is not None and data_e is not None:
        data_g = data_g[~np.isnan(data_g)].astype(complex)
        data_e = data_e[~np.isnan(data_e)].astype(complex)
    fig, axis = plt.subplots(figsize=(9, 6))
    # Scales data by a constant factor.
    scaling_factor = 1e3

    if dataset is not None and cent_rot_params is not None:
        labels = ["g", "e"]
        arrs: list[Any] | np.ndarray
        arrs = []
        for it_labels in [0, 1]:
            axis.plot(
                np.real(dataset[it_labels, :]) * scaling_factor,
                np.imag(dataset[it_labels, :]) * scaling_factor,
                ".",
                mew=0,
                alpha=0.4,
                label=labels[it_labels],
            )
            arrs.append(np.real(dataset[it_labels, :]) * scaling_factor)
            arrs.append(np.imag(dataset[it_labels, :]) * scaling_factor)
        arrs = np.array(arrs)
        axis_x = np.linspace(np.min(arrs), np.max(arrs), 1000)

        axis.plot(
            axis_x,
            build_axisdata_y(axis_x, cent_rot_params, scaling_factor),
            "--",
            label=f"{classifier} along",
        )
        axis.plot(
            axis_x,
            build_axisdata_y(
                axis_x,
                (cent_rot_params[0], cent_rot_params[1] + np.pi / 2),
                scaling_factor,
            ),
            "--",
            label=f"{classifier} norm",
        )

    elif data_g is not None and data_e is not None:
        axis.plot(
            np.real(data_g) * scaling_factor,
            np.imag(data_g) * scaling_factor,
            ".",
            mew=0,
            label="g",
            alpha=0.4,
        )
        axis.plot(
            np.real(data_e) * scaling_factor,
            np.imag(data_e) * scaling_factor,
            ".",
            mew=0,
            label="e",
            alpha=0.4,
        )
        arrs = np.concatenate(
            (
                np.real(data_g) * scaling_factor,
                np.real(data_e) * scaling_factor,
                np.imag(data_g) * scaling_factor,
                np.imag(data_e) * scaling_factor,
            )
        )
    axis.set_xlabel("I (mV)")
    axis.set_ylabel("Q (mV)")
    axis.set_xlim(np.nanmin(arrs), np.nanmax(arrs))
    axis.set_ylim(np.nanmin(arrs), np.nanmax(arrs))
    if threshold is not None:
        axis.axvline(
            x=threshold * scaling_factor,
            ymin=np.nanmin(arrs),
            ymax=np.nanmax(arrs),
            color="g",
            label="threshold",
        )
    if summary_str is not None:
        axis.text(0.78, 0.5, summary_str, fontsize=9, transform=plt.gcf().transFigure)
    plt.subplots_adjust(right=0.95)
    plt.title(title or "", fontsize=10)
    axis.legend(prop={"size": 9})
    axis.grid()
    axis.set_aspect("equal")
    plt.tight_layout()
    return fig


def filter_initial_excited_states(
    data_g: np.ndarray,
    data_e: np.ndarray,
    data_g_herald: np.ndarray,
    data_e_herald: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Corrects for false initialization of the qubit based on the heralding
    readout pulse.

    Args:
        data_g: Ground state signal, array of complex numbers.
        data_e: Excited state signal, array of complex numbers.
        data_g_herald: Ground state signal according to herald readout pulse,
            array of complex numbers.
        data_e_herald: Excited state signal according to herald readout pulse,
            array of complex numbers.
        threshold: Threshold separating ground and excited states based on the
            readout pulse.

    Returns:
        - Readout ground state signal (complex array) when qubit
            was initialized in ground state.
        - Readout excited state signal (complex array) when qubit
            was initialized in ground state.

    """
    g_discard = np.real(data_g_herald) <= threshold
    e_discard = np.real(data_e_herald) <= threshold

    # If most of the data is under the threshold, discard above the threshold instead.
    if np.count_nonzero(g_discard) > np.count_nonzero(~g_discard):
        g_discard = ~g_discard
    if np.count_nonzero(e_discard) > np.count_nonzero(~e_discard):
        e_discard = ~e_discard

    data_g_clean = data_g.copy()
    data_e_clean = data_e.copy()
    data_g_clean[g_discard] = np.nan
    data_e_clean[e_discard] = np.nan
    return data_g_clean, data_e_clean


def bootstrapping_error_estimation(data: np.ndarray, iter_num: int = 5000) -> float:
    """Calculates error estimation of the population based on bootstrapping statistical method.

    Args:
        data: array of data (binomial distribution) for which standard deviation of the error needs to be estimated
        iter_num: number of bootstrapping iterations

    Returns: standard deviation of the error of binomial distribution

    """
    num_of_shots = len(data)
    rng = np.random.default_rng(seed=1)
    bootstrap_errors = np.array([np.mean(rng.choice(data, size=num_of_shots, replace=True)) for _ in range(iter_num)])
    return float(np.std(bootstrap_errors))


def calculate_error(
    data_g: np.ndarray,
    data_e: np.ndarray,
    threshold: float = 0.0,
    calculate_uncertainty: bool = True,
    confidence: float = 0.68,
) -> tuple[dict[str, float], str]:
    r"""Calculates fidelity based on single shots distribution on IQ plane.

    The fidelity is defined as an estimate for overall success probability of the readout assignment process. Because
    each readout output bit is either correct or incorrect, we model the statistics of this process as binomial
    distributions for the cases where the ground or excited state has been prepared separately.

    Given the data, the success probability parameter for a binomial distribution is a random variable distributed
    with a Beta distribution. Here, a Bayesian Laplace prior Beta(1, 1) is assumed, leading to a posterior distribution
    Beta(num_failures_g + 1, num_successes_g + 1) for the probability of error when preparing the G state,
    and analogously for the E state. The total fidelity is defined as 1 - g_error / 2 - e_error / 2. The reported
    uncertainties correspond to a standard deviation of each random variable, calculated from the analytic expression
    for the variance known for the Beta distribution:

    .. math:
        \sigma = \frac{\alpha \beta}{\left(\alpha + \beta \right)^2 (\alpha + \beta + 1)}

    Where the distribution is :math:`Beta(\alpha, \beta)`.

    Args:
        data_g: ground state signal, array of complex numbers.
        data_e: excited state signal, array of complex numbers.
        threshold: threshold separating ground and excited state.
        calculate_uncertainty: if False, skip the Beta calculations and do not output any uncertainty.
        confidence: Size of the confidence interval for the uncertainty in readout fidelities.

    Returns: tuple of dictionary containing the results of thresholding process and
        string summarizing the result.

    """
    i_g = np.real(data_g)
    i_e = np.real(data_e)
    g_plus = len(i_g[i_g > threshold])
    g_minus = len(i_g[i_g <= threshold])
    e_plus = len(i_e[i_e > threshold])
    e_minus = len(i_e[i_e <= threshold])
    e_error_shots = min(e_plus, e_minus)
    g_error_shots = min(g_plus, g_minus)

    total_shots = data_g.shape[0] + data_e.shape[0]

    g_error = g_error_shots / data_g.shape[0]
    e_error = e_error_shots / data_e.shape[0]

    if calculate_uncertainty:
        g_low, g_high = beta.interval(confidence, g_error_shots + 1, data_g.shape[0] - g_error_shots + 1)
        e_low, e_high = beta.interval(confidence, e_error_shots + 1, data_e.shape[0] - e_error_shots + 1)

        g_error = ufloat(g_error, g_high / 2 - g_low / 2)
        e_error = ufloat(e_error, e_high / 2 - e_low / 2)

    total_error = 0.5 * (g_error + e_error)
    fidelity = 1 - total_error

    if calculate_uncertainty:
        fidelity_binomial_std = binom.std(n=total_shots, p=fidelity.n) / total_shots
        summary_data = {
            "total_shots": total_shots,
            "total_error": total_error.n,
            "total_error_std": total_error.s,
            "g_error": g_error.n,
            "e_error": e_error.n,
            "g_error_std": g_error.s,
            "e_error_std": e_error.s,
            "fidelity": fidelity.n,
            "fidelity_std": fidelity.s,
            "fidelity_binomial_std": fidelity_binomial_std,
        }
    else:
        fidelity_binomial_std = binom.std(n=total_shots, p=fidelity) / total_shots
        summary_data = {
            "total_shots": total_shots,
            "total_error": total_error,
            "g_error": g_error,
            "e_error": e_error,
            "fidelity": fidelity,
            "fidelity_binomial_std": fidelity_binomial_std,
        }
    summary_str = f"""Total number of shots: {total_shots}\n
total error: {total_error * 100:.2f} %\n
g error: {g_error * 100:.2f} %\n
e error: {e_error * 100:.2f} %\n
fidelity: {fidelity * 100:.2f} %."""
    return summary_data, summary_str


def find_threshold(data_g: np.ndarray, data_e: np.ndarray) -> float:
    """Finds the threshold that maximizes the readout fidelity.

    Args:
        data_g: ground state signal, array of complex numbers
        data_e: excited state signal, array of complex numbers

    Returns: threshold that maximizes the readout fidelity

    """
    g_mean = np.mean(np.real(data_g))
    e_mean = np.mean(np.real(data_e))
    thresholds = np.linspace(g_mean, e_mean, 1000)
    fidelities = []
    for thres in thresholds:
        summary_data, _ = calculate_error(data_g, data_e, threshold=thres, calculate_uncertainty=False)
        fidelities.append(summary_data["fidelity"])
    thresholds_avg, fidelities_avg = _avg_traces(thresholds, fidelities, num=25)
    return thresholds_avg[np.argmax(fidelities_avg)]


def find_threshold_cdf(data: np.ndarray) -> float:
    """Finds the threshold that maximizes the readout fidelity based on difference of
    cumulative distribution functions of g and e data.

    Args:
        data: ground and excited state signal, array of complex numbers

    Returns:
        threshold that maximizes the readout fidelity

    """
    no_of_bins = 1000
    data_g = data[0]
    data_e = data[1]
    g_mean = np.mean(data_g.real)
    e_mean = np.mean(data_e.real)
    minval = np.min([data_g.real.min(), data_e.real.min()])
    maxval = np.max([data_g.real.max(), data_e.real.max()])

    thresholds = np.linspace(g_mean, e_mean, no_of_bins)
    h_g, _ = np.histogram(data_g.real, range=(minval, maxval), bins=no_of_bins)
    h_e, _ = np.histogram(data_e.real, range=(minval, maxval), bins=no_of_bins)
    h_g = h_g / sum(h_g)
    h_e = h_e / sum(h_e)
    cum_g = np.cumsum(h_g)
    cum_e = np.cumsum(h_e)
    return thresholds[np.argmax(cum_g - cum_e)]


def format_g_and_e_data(
    data_array: xr.DataArray,
    classifier: str = "LDA",
    center_and_rotate_params: tuple[complex, float] | None = None,
    force_g_left_of_e: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[complex, float]]:
    """Takes an xarray DataArray and extracts the IQ data corresponding to ground (g) and
    excited (e) states as two separate numpy arrays.
    Applies rotation and centering to the data using `center_and_rotate_params` if provided,
    or using `classifier` otherwise.

    Args:
        data_array: Dataset from single shot readout experiment.
        classifier: Technique to process the data, either "PCA" or "LDA" are supported.
        center_and_rotate_params:
            Parameters to center and rotate the data in the IQ plane.
            If None parameters are calculated using technique given in `classifier`.
        force_g_left_of_e:
            Makes sure that g state IQ data is always to the left of e state data (applies 180 deg rotation if needed).
            This is necessary for thresholding to work correctly, but only makes sense to do
            if the prepared state is known and determined solely by the `is_pi_pulse_on` coordinate of the data array.
            Ignored if `center_and_rotate_params` is given, since a caller-supplied frame is already calibrated
            and must not be re-decided based on the current (possibly noisy) sample means.

    Returns:
        tuple of IQ plane values for g state, IQ plane values for e state,
        and tuple containing centering and rotation parameters.

    """
    data_array = data_array.where(np.invert(data_array.isin(None)), drop=True)
    data_array.values = data_array.values.astype(complex)
    data_array = data_array[:, ~np.isnan(data_array).any(axis=0)]
    if center_and_rotate_params is None:
        centered_values = data_array.values - data_array.values.mean()
        if classifier == "PCA":
            contrast, phase = _principal_component_analysis(centered_values, return_complex=True)
        elif classifier == "LDA":
            contrast, phase = _lda_classifier(centered_values)
        else:
            logger.error("Incorrect classifier string was given. It should be either 'PCA' or 'LDA'.")
        cent_rot_params = data_array.values.mean(), phase
    else:
        contrast = data_array.values - center_and_rotate_params[0]
        contrast = contrast * np.exp(-1j * center_and_rotate_params[1])
        cent_rot_params = center_and_rotate_params
    g_idx = np.where(np.logical_not(data_array.coords["is_pi_pulse_on"].values))[0][0]
    e_idx = np.where(data_array.coords["is_pi_pulse_on"].values)[0][0]

    g_mean = np.mean(np.real(contrast[g_idx, :]))
    e_mean = np.mean(np.real(contrast[e_idx, :]))
    if center_and_rotate_params is None and force_g_left_of_e and (e_mean - g_mean < 0):
        cent_rot_params = cent_rot_params[0], cent_rot_params[1] + np.pi
        contrast = contrast * np.exp(-1j * np.pi)
    return contrast[g_idx, :], contrast[e_idx, :], cent_rot_params


def _avg_traces(
    x_array: np.ndarray | list[float],
    y_array: np.ndarray | list[float],
    num: int = 100,
    mode: Literal["valid", "same", "full"] = "valid",
) -> tuple[np.ndarray, np.ndarray]:
    """Box-car averages 1d data array with a box car width of N samples.

    Args:
        x_array: 1D array of numeric data
        y_array: 1D array of numeric data
        num: convolution kernel length, that is used for averaging
        mode: convolution padding mode according to numpy semantics

    Returns: tuple of averaged x_array and averaged y_array.

    """
    x_array_avg = np.convolve(x_array, np.ones((num,)) / num, mode=mode)
    y_array_avg = np.convolve(y_array, np.ones((num,)) / num, mode=mode)
    return x_array_avg, y_array_avg


def _principal_component_analysis(
    complex_amplitudes: np.ndarray, return_complex: bool = False
) -> tuple[np.ndarray, float]:
    """PCA implementation.

    Use Principal Component Analysis (PCA) to compute contrast and the angle
    of the first principle component. IQ values are projected onto the first
    principal component - Heinsoo2019.

    Args:
        complex_amplitudes: Array of complex number representing readout values
            in the IQ plane.
        return_complex: If false, contrast is an array of real numbers,
            i.e. the projection onto the first principal component. If true,
            then the projection onto the second (perpendicular) component is
            added as the imaginary part of the contrast.

    Returns:
        tuple of the contrast, which is numpy array of either real or complex numbers
        (depending on return_complex), and the angle of the first principal
        component in IQ plane.

    """
    n_d = complex_amplitudes.ndim
    if n_d > 1:
        original_shape = complex_amplitudes.shape
        complex_amplitudes = complex_amplitudes.flatten()
    scatter = np.array([np.real(complex_amplitudes), np.imag(complex_amplitudes)])
    cov = np.cov(scatter)
    _, eivec = np.linalg.eigh(cov)
    contrast = np.array([np.dot((eivec[:, 1]), row) for row in np.transpose(scatter)])
    if (contrast < 0).all():
        contrast *= -1
    if return_complex:
        non_contrast = np.array([np.dot((eivec[:, 0]), row) for row in np.transpose(scatter)])
        contrast = contrast + 1j * non_contrast
    phase_optimal_quad = np.angle(eivec[0, 1] + 1j * eivec[1, 1])
    if n_d > 1:
        contrast = contrast.reshape(original_shape)
    return contrast, phase_optimal_quad


def _lda_classifier(data: np.ndarray) -> tuple[np.ndarray, float]:
    """Classify g and e state IQ data using linear discriminant analysis.

    Args:
        data: Two-element array of complex IQ values for the g and e states.

    Returns:
        Tuple of the rotated contrast array for g and e states, and the
        rotation angle used to align the contrast along the I axis.

    """
    lda = sklearn.discriminant_analysis.LinearDiscriminantAnalysis()
    vals_i = np.r_[data[0].real, data[1].real]
    vals_q = np.r_[data[0].imag, data[1].imag]
    y_vals = np.r_[np.zeros(len(data[0])), np.ones(len(data[1]))]
    x_vals = np.column_stack((vals_i, vals_q))
    lda.fit(x_vals, y_vals)
    weights = lda.coef_[0]
    phase = np.arctan2(weights[1], weights[0])  # removed the minus
    grot = data[0] * np.exp(-1j * phase)
    erot = data[1] * np.exp(-1j * phase)
    contrast = np.array([grot, erot])
    return contrast, phase


def _make_bins(real_data_array: np.ndarray, binwidth: float) -> tuple[np.ndarray, np.ndarray]:
    """Helper function for binning data for histograms.

    Args:
        real_data_array: Array of real values to be binned.
        binwidth: Width of the bins.

    Returns:
        Bin edges, bin centers.

    """
    bins = np.arange(real_data_array.min(), real_data_array.max() + binwidth, binwidth)
    bin_centers = (bins[1:] + bins[:-1]) / 2
    return bins, bin_centers


def _scale_histogram_dict(histogram_dict: dict[str, Any]) -> dict[str, Any]:
    """Scales histograms.

    Helper function that scales the bin widths and bin centers such that the
    imaginary histogram has standard deviation of 1, and it scales the
    histogram counts to create probability density.

    Args:
        histogram_dict: Histogram dictionary returned from _bin_iq_values().

    Returns:
        Scaled histogram dictionary.

    """
    std = histogram_dict["std"]
    # number of points is the same for g_I, g_Q, e_I and e_Q
    n_pt = histogram_dict["g_imag_counts"].sum()
    new_binwidth = histogram_dict["binwidth"] / std
    return {
        **histogram_dict,
        "imag_bins_center": histogram_dict["imag_bins_center"] / std,
        "real_bins_center": histogram_dict["real_bins_center"] / std,
        "g_imag_prob_dens": histogram_dict["g_imag_counts"] / (n_pt * new_binwidth),
        "e_imag_prob_dens": histogram_dict["e_imag_counts"] / (n_pt * new_binwidth),
        "g_real_prob_dens": histogram_dict["g_real_counts"] / (n_pt * new_binwidth),
        "e_real_prob_dens": histogram_dict["e_real_counts"] / (n_pt * new_binwidth),
        "std": 1,
        "binwidth": new_binwidth,
    }


def compute_histogram_binning(
    g_data: xr.DataArray | np.ndarray,
    e_data: xr.DataArray | np.ndarray,
    scale_binwidth_factor: float = 1,
) -> dict[str, Any]:
    """Compute shared bin edges and standard deviation for overlaying two histograms.

    Args:
        g_data: Ground state signal, array of complex numbers.
        e_data: Excited state signal, array of complex numbers.
        scale_binwidth_factor: Float that scales binwidth after automatic sizing
            if needed for better fit. By default, equals unity.

    Returns:
        Dictionary with `imag_bins`, `real_bins`, and `std`. Pass this as
        `reference_binning` to :func:`process_and_fit_histogram` for two
        datasets so they share the same bin edges and std-based x-axis scale.

    """
    return _bin_iq_values(g_data, e_data, scale_binwidth_factor)


def _bin_iq_values(
    g_cplx_arr: xr.DataArray | np.ndarray,
    e_cplx_arr: xr.DataArray | np.ndarray,
    scale_binwidth_factor: float = 1,
    reference_binning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bins IQ values.

    Takes I, Q measurement from the ground and excited states where the g-e
    contrast is along the I (real) quadrature, bin them along I and Q and
    return cound and bin center values.

    Args:
        g_cplx_arr: Array of complex numbers corresponding to IQ measurement
            when the qubit has been prepared in the ground state.
        e_cplx_arr: Array of complex numbers corresponding to IQ measurement
            when the qubit has been prepared in the excited state.
        scale_binwidth_factor: Float that scales binwidth after automatic sizing
            if needed for better fit. By default, equals unity.
        reference_binning: Optional bin edges and standard deviation, as
            returned by :func:`compute_histogram_binning`, to reuse instead of
            computing new ones. Pass the same reference for two datasets to
            plot them on a shared, comparable x-axis.

    Returns:
        Dictionary with bin edges, bin centers, g and e state counts along the
        I and Q quadratures, and an estimate of the Gaussian part of the spread.

    """
    combined_data = np.concatenate([g_cplx_arr, e_cplx_arr])
    if reference_binning is not None:
        imag_bins = reference_binning["imag_bins"]
        real_bins = reference_binning["real_bins"]
        imag_std = reference_binning["std"]
    else:
        num = len(g_cplx_arr)
        # Freedman–Diaconis rule
        binwidth = 2 * scipy.stats.iqr(np.imag(g_cplx_arr)) / num ** (1 / 3)
        binwidth = binwidth * scale_binwidth_factor
        imag_bins, _ = _make_bins(np.imag(combined_data), binwidth)
        real_bins, _ = _make_bins(np.real(combined_data), binwidth)
        # standard deviation of cloud with no qubit induced effects
        imag_std = (np.imag(g_cplx_arr)).std()
    imag_bins_center = (imag_bins[1:] + imag_bins[:-1]) / 2
    real_bins_center = (real_bins[1:] + real_bins[:-1]) / 2
    g_imag_counts = np.histogram(g_cplx_arr.imag, bins=imag_bins)[0]
    e_imag_counts = np.histogram(e_cplx_arr.imag, bins=imag_bins)[0]
    g_real_counts = np.histogram(g_cplx_arr.real, bins=real_bins)[0]
    e_real_counts = np.histogram(e_cplx_arr.real, bins=real_bins)[0]
    return {
        "imag_bins": imag_bins,
        "real_bins": real_bins,
        "imag_bins_center": imag_bins_center,
        "real_bins_center": real_bins_center,
        "g_imag_counts": g_imag_counts,
        "e_imag_counts": e_imag_counts,
        "g_real_counts": g_real_counts,
        "e_real_counts": e_real_counts,
        "std": imag_std,
        "binwidth": real_bins[1] - real_bins[0],
    }


def _single_gaussian(x_array: np.ndarray, mu_distr: float, sigma: float) -> np.ndarray:
    """A Gaussian probability distribution function.

    Args:
        x_array: Function argument.
        mu_distr: Distribution mean.
        sigma: Distribution standard deviation.

    Returns:
        Array with the function values.

    """
    return np.exp(-0.5 * ((x_array - mu_distr) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


def _double_gaussian(
    x_array: np.ndarray,
    mu1: float,
    sigma1: float,
    mu2: float,
    sigma2: float,
    prop: float,
    in_log: bool = False,
) -> np.ndarray:
    """Linear combination of two Gaussians: G1*p + G2*(1-p).

    Args:
        x_array: Function argument.
        mu1: G1 distribution mean.
        sigma1: G1 distribution standard deviation.
        mu2: G2 distribution mean.
        sigma2: G2 distribution standard deviation.
        prop: proportion of G1; must have value in [0, 1].
        in_log: If True, log10 of the double Gaussian is returned.

    Returns:
        Array with the function values.

    """
    result = _single_gaussian(x_array, mu1, sigma1) * prop + _single_gaussian(x_array, mu2, sigma2) * (1 - prop)

    if in_log:
        return np.log10(result)

    return result


def _fit_single_gaussian(
    x_array: np.ndarray,
    y_array: np.ndarray,
    initial_guess: tuple[float, float] = (0, 1),
) -> tuple[np.ndarray, np.ndarray]:
    """Helper function to fit a single Gaussian to data.

    Args:
        x_array: Data x values.
        y_array: Data y values.
        initial_guess: Initial guesses for [mu, sigma].

    Returns:
        Fitted values, covariace matrix.

    """
    popt_exp, pcov_exp = scipy.optimize.curve_fit(_single_gaussian, x_array, y_array, p0=initial_guess)
    return popt_exp, pcov_exp


def _fit_double_gaussian(
    x_array: np.ndarray,
    y_array: np.ndarray,
    std: float,
    mu_list: list[float],
    p_guess: float = 0.95,
    fit_mu: bool = True,
    fit_in_log: bool = False,
) -> tuple[Any, Any]:
    """Helper function to fit double Gaussian to data with std fixed and the
    option to fix the Gaussian centers too.

    Args:
        x_array: Data x values.
        y_array: Data y values.
        std: Fixed standard variation of the Gaussian components.
        mu_list: Initial guesses or fixed values for the Gaussian
            centers mu1 and mu2.
        p_guess: Initial guess of the portion of G1.
        fit_mu: If True, Gaussian centers mu1 and mu2 are fitted,
            if False they are fixed.
        fit_in_log: If True the log10 of the data is fitted.

    Returns:
        Fitted values, covariace matrix.

    """
    if fit_in_log:
        # remove all non-positive values
        positive_mask = y_array > 0.0
        x_array = x_array[positive_mask]
        y_array = np.log10(y_array[positive_mask])
        if x_array.size == 0:
            raise RuntimeError("No positive y values available for log-scale Gaussian fitting.")

    # aligning p guess with the height of G1
    if y_array[np.abs(x_array - mu_list[0]).argmin()] < y_array[np.abs(x_array - mu_list[1]).argmin()]:
        p_guess = 1 - p_guess

    bounds: tuple[int, int] | tuple[tuple[float, float, int], tuple[float, float, int]]
    fitfunc: Callable[[Any, Any], np.ndarray] | Callable[[Any, Any, Any, Any], np.ndarray]
    if fit_mu:
        initial_guess = [*mu_list, p_guess]
        if mu_list[0] * mu_list[1] < 0:
            if mu_list[0] > 0:
                bounds = ((0, -np.inf, 0), (np.inf, 0, 1))
            elif mu_list[0] < 0:
                bounds = ((-np.inf, 0, 0), (0, np.inf, 1))
        else:
            bounds = ((-np.inf, -np.inf, 0), (np.inf, np.inf, 1))

        fitfunc = lambda x, mu1, mu2, p: _double_gaussian(x, mu1, std, mu2, std, p, in_log=fit_in_log)  # noqa: E731
    else:
        initial_guess = [p_guess]
        bounds = (0, 1)

        fitfunc = lambda x, p: _double_gaussian(x, mu_list[0], std, mu_list[1], std, p, in_log=fit_in_log)  # noqa: E731

    popt_exp, pcov_exp = scipy.optimize.curve_fit(fitfunc, x_array, y_array, p0=initial_guess, bounds=bounds)
    return popt_exp, pcov_exp


def _fit_histograms(histogram_dict: dict[str, Any], fit_in_log: bool = False) -> dict[str, Any]:
    """Fits histograms.

    Fits the histograms from the single shot readout of g and e states. The Q
    component is first fitted with a single Gaussian to determine the std.
    Then the I component is fitted twice with a double Gaussian, first  mu1,
    mu2 and p as free parameters to determine mu1 and mu2, and then with p as
    the only free parameter.

    Args:
        histogram_dict: A scaled histogram dictionary as returned from
            :meth:`_scale_histogram_dict`.
        fit_in_log: If True, the later double Gaussian fit is fitted in
            log10 scale.

    Returns:
        Dictionary with the fitted values and covariace matricies.

    """
    ## FIT 1

    # fit imaginary/Q part to get the right Gaussian spread as avg_std
    fit_dict = {}
    for state in ["g", "e"]:
        popt_exp, pcov_exp = _fit_single_gaussian(
            histogram_dict["imag_bins_center"],
            histogram_dict[state + "_imag_prob_dens"],
        )
        fit_dict.update({"popt_exp_Q_" + state: popt_exp, "pcov_exp_Q_" + state: pcov_exp})
    avg_std = (fit_dict["popt_exp_Q_g"][1] + fit_dict["popt_exp_Q_e"][1]) / 2

    # Fit a double Gaussian to the real/I part in two steps, first get the
    # Gaussian centers mu1 and mu2, and then get the ratio of the two Gaussians.
    g_max_i = histogram_dict["real_bins_center"][np.argmax(histogram_dict["g_real_counts"])]
    e_max_i = histogram_dict["real_bins_center"][np.argmax(histogram_dict["e_real_counts"])]

    ## FIT 2

    for state in ["g", "e"]:
        popt_exp, pcov_exp = _fit_double_gaussian(
            histogram_dict["real_bins_center"],
            histogram_dict[state + "_real_prob_dens"],
            avg_std,
            [g_max_i, e_max_i],
            fit_mu=True,
            fit_in_log=False,
        )
        fit_dict.update(
            {
                "popt_exp_I_interm_" + state: popt_exp,
                "pcov_exp_I_interm_" + state: pcov_exp,
            }
        )

    # get the fitted mu1 and mu2
    fitted_mu_g = fit_dict["popt_exp_I_interm_g"][0]
    fitted_mu_e = fit_dict["popt_exp_I_interm_e"][1]

    # convenient variable for the double Gaussian function
    fit_dict.update({"mu1_sigma1_mu2_sigma2": np.array([fitted_mu_g, avg_std, fitted_mu_e, avg_std])})

    ## FIT 3

    # fit again with p as the only free parameter
    for state in ["g", "e"]:
        if fit_in_log:
            # fine tune limited to 1 std around the peaks
            x_array = histogram_dict["real_bins_center"][
                np.where(
                    (abs(histogram_dict["real_bins_center"] - g_max_i) < 1)
                    | (abs(histogram_dict["real_bins_center"] - e_max_i) < 1)
                )
            ]
            y_array = histogram_dict[state + "_real_prob_dens"][
                np.where(
                    (abs(histogram_dict["real_bins_center"] - g_max_i) < 1)
                    | (abs(histogram_dict["real_bins_center"] - e_max_i) < 1)
                )
            ]
            popt_exp, pcov_exp = _fit_double_gaussian(
                x_array,
                y_array,
                avg_std,
                [fitted_mu_g, fitted_mu_e],
                fit_mu=False,
                fit_in_log=True,
            )
        else:
            popt_exp, pcov_exp = _fit_double_gaussian(
                histogram_dict["real_bins_center"],
                histogram_dict[state + "_real_prob_dens"],
                avg_std,
                [fitted_mu_g, fitted_mu_e],
                fit_mu=False,
                fit_in_log=False,
            )
        fit_dict.update({"popt_exp_I_" + state: popt_exp, "pcov_exp_I_" + state: pcov_exp})
    return fit_dict


def plot_two_histograms(
    hist_dict: tuple[dict[str, Any], dict[str, Any]],
    fit_dict: Sequence[Any],
    scale: str = "log",
    plot_title: str = "",
    label_options: str = "",
) -> mpl.figure.Figure:
    """Plots two sets of histograms.

    I_g and I_e are plotted together in either linear or log scale.

    Args:
        hist_dict: Tuple of two scaled histogram dictionaries as returned by
            :meth:`_scale_histogram_dict`, e.g. preselected and postselected.
        fit_dict: Sequence of two fit dictionaries, as returned by
            :meth:`_fit_histograms`, matching `hist_dict`; or a sequence
            starting with None if the fits should not be plotted.
        scale: If 'log' then I_g and I_e are plotted on a log scale.
        plot_title: the title of the plot
        label_options: If "multi" use labels for multiplexed readout,
            otherwise use labels for original vs postselected data.

    Returns:
        Matplotlib figure object.

    """
    # plot the contrast/I for g and e on the same plot
    fig, axis = plt.subplots(figsize=(9, 6))
    y_lims = (-0.03, 0.48)
    if scale == "log":
        y_lims = (10 / hist_dict[0]["g_real_counts"].sum(), 0.6)
    for readout_id, hist in enumerate(hist_dict):
        for state in ["g", "e"]:
            axis.scatter(
                hist["real_bins_center"],
                hist[state + "_real_prob_dens"],
                label=_gen_labels(readout_id, state, label_options=label_options),
            )
    axis.set_ylim(y_lims)
    axis.set_yscale(scale)
    axis.set_xlabel("I [std]")
    axis.set_ylabel("Prob. Density")
    if fit_dict[0] is not None:
        for dicts in zip(hist_dict, fit_dict, [0, 1]):
            for state in ["g", "e"]:
                axis.plot(
                    dicts[0]["real_bins_center"],
                    _double_gaussian(
                        dicts[0]["real_bins_center"],
                        *dicts[1]["mu1_sigma1_mu2_sigma2"],
                        *dicts[1]["popt_exp_I_" + state],
                    ),
                    label=_gen_labels(dicts[2], state, "fit", label_options=label_options),
                )
    axis.grid()
    axis.legend(prop={"size": 9})
    plt.title(plot_title, fontsize=10)
    plt.tight_layout()
    return fig


def _gen_labels(readout_id: int, state: str, fit: str = "", label_options: str = "") -> str:
    """Build a legend label for a histogram state or fit.

    Args:
        readout_id: Index of the dataset in the plotted sequence (0 or 1).
        state: Qubit state the label refers to, either "g" or "e".
        fit: Optional suffix appended to the label, e.g. "fit".
        label_options: If "multi" use labels for multiplexed readout,
            otherwise use labels for original vs postselected data.

    Returns:
        The generated legend label.

    """
    names = ["Original", "Postselected", "Single", "Multiplexed"]
    count = 2 if label_options == "multi" else 0
    if readout_id == 0:
        return f"{names[count]} {state} state {fit}"
    return f"{names[count + 1]} {state} state {fit}"


def plot_histograms(
    hist_dict: dict[str, Any],
    all_separate: bool = False,
    scale: str = "log",
    fit_dict: dict | None = None,
    plot_title: str = "",
) -> mpl.figure.Figure:
    """Plots histograms.

    Plots the histogram data from hist dict. Either all histograms
    (Q_g, Q_e, I_g, I_e) are plotted separately in linear scale or I_g and I_e
    are plotted together in either linear or log scale.

    Args:
        hist_dict: Scaled histogram dictionary as returned by
            :meth:`_scale_histogram_dict`.
        all_separate: If True histograms (Q_g, Q_e, I_g, I_e) are plotted
            separately, otherwise I_g and I_e are plotted together.
        scale: If 'log' then I_g and I_e are plotted on a log scale. If
            all_separate = False then this parameter is redundant.
        fit_dict: Optional. If a fit_dict as returned by _fit_histograms is
            given then the fits are plotted as well. If all_separate = False
            then this parameter is redundant.
        plot_title: the title of the plot

    Returns:
        Matplotlib figure object.

    """
    y_lims = (-0.03, 0.48)
    if scale == "log":
        y_lims = (10 / hist_dict["g_real_counts"].sum(), 0.6)
    if all_separate:
        # plot I and Q for g and e separately
        fig, axis = plt.subplots(2, 2, figsize=(9, 6))
        # plot Q
        for i, state in enumerate(["g", "e"]):
            axis[0, i].scatter(hist_dict["imag_bins_center"], hist_dict[state + "_imag_prob_dens"])
            axis[0, i].set_xlabel("Q [std]")
            axis[0, i].set_ylabel("Prob. Density")
            axis[0, i].set_title(state + " state")
            axis[0, i].set_ylim(y_lims)
            axis[0, i].set_yscale(scale)
        # plot I
        for i, state in enumerate(["g", "e"]):
            axis[1, i].scatter(hist_dict["real_bins_center"], hist_dict[state + "_real_prob_dens"])
            axis[1, i].set_xlabel("I [std]")
            axis[1, i].set_ylabel("Prob. Density")
            axis[1, i].set_ylim(y_lims)
            axis[1, i].set_yscale(scale)
        for ax in axis.flatten():
            ax.grid()
        plt.title(plot_title, fontsize=10)
        plt.tight_layout()
    else:
        # plot the contrast/I for g and e on the same plot
        fig, axis = plt.subplots(figsize=(9, 6))
        for state in ["g", "e"]:
            axis.scatter(
                hist_dict["real_bins_center"],
                hist_dict[state + "_real_prob_dens"],
                label=state + " state",
            )
        axis.set_ylim(y_lims)
        axis.set_yscale(scale)
        axis.set_xlabel("I [std]")
        axis.set_ylabel("Prob. Density")
        if fit_dict is not None:
            for state in ["g", "e"]:
                axis.plot(
                    hist_dict["real_bins_center"],
                    _double_gaussian(
                        hist_dict["real_bins_center"],
                        *fit_dict["mu1_sigma1_mu2_sigma2"],
                        *fit_dict["popt_exp_I_" + state],
                    ),
                    label=state + " state",
                )
        axis.grid()
        axis.legend(prop={"size": 9})
        plt.title(plot_title, fontsize=10)
        plt.tight_layout()
    return fig


def _error_budget(
    mu_g: float | Variable,
    mu_e: float | Variable,
    p_g: float | Variable,
    p_e: float | Variable,
    std: float | Variable = 1.0,
) -> dict[str, float | Variable]:
    """Calculates error budget of single shot readout.

    This function calculates the error budget based on the parameters from
    the double Gaussian fit and the Gaussian SNR=abs(mu_g-mu_e)/std.

    Args:
        mu_g: Center of the Gaussian on the I axis corresponding to the qubit
            in the g state.
        mu_e: Center of the Gaussian on the I axis corresponding to the qubit
            in the e state.
        p_g: Probability of measuring qubit in g state when it is prepared in
            the g state.
        p_e: Probability of measuring qubit in e state when it is prepared in
            the e state.
        std: Standard deviation of the Gaussians estimated from the spread
            along the Q axis.

    Returns:
        Dictionary with the error budget.

    """
    abs_diff = mu_g - mu_e if getattr(mu_g, "n", mu_g) > getattr(mu_e, "n", mu_e) else mu_e - mu_g
    overlap_error = umath.erfc(abs_diff / 2 / (np.sqrt(2) * std))
    return {
        "mu_e": mu_e,
        "mu_g": mu_g,
        "overlap_error": overlap_error,
        "mixing_error": 1 - p_g,
        "qubit_decay_error": p_g - p_e,
        "gaussian_snr": abs_diff / std,
        "fidelity_histogram_fit": 0.5 * (p_g + p_e - overlap_error),
    }


def _fit_error_square_avg(
    histogram_dict: dict[str, Any], fit_dict: dict[str, Any], fit_in_log: bool = False
) -> dict[str, Any]:
    """Estimates the goodness of histograms fit.

    Args:
        histogram_dict: Scaled histogram dictionary as returned by
            :meth:`_scale_histogram_dict`.
        fit_dict: Scaled double Gaussian fit dictionary as returned by
            _fit_histograms().
        fit_in_log: If to estimate error in log10 scale or not.

    Returns:
        The error squared average over I values between the fit and the data,
        one for the g state and one for the e state.

    """
    fit_error_square_avg_dict = {}
    x_array = histogram_dict["real_bins_center"]
    for state in ["g", "e"]:
        y_array = histogram_dict[state + "_real_prob_dens"]
        fit = _double_gaussian(
            x_array,
            *fit_dict["mu1_sigma1_mu2_sigma2"],
            *fit_dict["popt_exp_I_" + state],
        )
        if fit_in_log:
            error = np.array([(np.log10(y0) - np.log10(fit0)) ** 2 for y0, fit0 in zip(y_array, fit) if y0 > 0]).sum()
        else:
            error = ((y_array - fit) ** 2).mean()
        fit_error_square_avg_dict.update({state + "_fit_sum_square_avg": error})
    return fit_error_square_avg_dict


def point_metrics_ro_freq_amp(
    values: np.ndarray,
    *,
    core_dims: Sequence[str],
    is_pi_pulse_coord: xr.DataArray | None,
    classifier: Literal["LDA", "PCA"],
    current_phase: float,
) -> np.ndarray:
    r"""Compute SSRO scalar metrics for a single (frequency, amplitude) sweep point.

    This helper is designed to be called by :func:`xarray.apply_ufunc` when computing
    SSRO metrics point-by-point across a 2D (frequency, amplitude) sweep, and not
    manually.

    Args:
        values: Values for single shot readout at a single (frequency, amplitude)
            sweep point.
        core_dims: Names of the core dimensions of ``point_values``.

        is_pi_pulse_coord: Coordinate values for the ``"is_pi_pulse_on"`` dimension when present.

        classifier: Classification method passed to :func:`format_g_and_e_data`.

        current_phase: Phase of the readout pulse in radians.

    Returns:
        A 1D float array of length 8 with values ordered as:

        0. ``contrast``
        1. ``fidelity``
        2. ``g_error``
        3. ``e_error``
        4. ``integration_threshold``
        5. ``phase`` (radians)
        6. ``avg_g``
        7. ``avg_e``

        When used with ``xarray.apply_ufunc``, the caller should set
        ``output_core_dims=[["metric"]]`` and ``output_sizes={"metric": 8}``.

    """
    point_da = xr.DataArray(
        values,
        dims=list(core_dims),
        coords={"is_pi_pulse_on": is_pi_pulse_coord.values}
        if ("is_pi_pulse_on" in core_dims and is_pi_pulse_coord is not None)
        else None,
    )

    data_g, data_e, (center, rot) = format_g_and_e_data(point_da, classifier=classifier)

    angle = rot - current_phase
    angle = (angle + np.pi) % (2 * np.pi) - np.pi
    phase_val = -float(angle)

    center_rotated = float(np.real(center * np.exp(-1j * rot)))

    # Fast threshold estimate based on CDF difference.
    threshold = float(find_threshold_cdf(np.array([data_g, data_e])))
    integration_threshold = threshold + center_rotated

    avg_g = float(data_g.real.mean() + center_rotated)
    avg_e = float(data_e.real.mean() + center_rotated)

    summary_data, _ = calculate_error(data_g, data_e, threshold=threshold, calculate_uncertainty=False)

    contrast = float(np.abs(avg_g - avg_e))
    fidelity = float(summary_data["fidelity"])
    g_err = float(summary_data["g_error"])
    e_err = float(summary_data["e_error"])

    return np.array(
        [contrast, fidelity, g_err, e_err, integration_threshold, phase_val, avg_g, avg_e],
        dtype=float,
    )


def slice_metrics_surface(
    metrics_da: xr.DataArray,
    *,
    metric_name: str,
    sweep_dim_names: Sequence[str],
) -> xr.DataArray:
    """Extract a named metric surface from an ``apply_ufunc`` metrics array.

    This is a small utility for the common pattern where a vectorized
    :func:`xarray.apply_ufunc` returns a ``DataArray`` with an extra ``"metric"``
    dimension, and you want one metric as a clean 2D/ND surface over the sweep
    dimensions.

    The function will also remove any non-sweep dimensions deterministically:

    - singleton dims are squeezed out
    - remaining leftover dims are averaged (``mean(skipna=True)``)

    Args:
        metrics_da: Output of a vectorized ``xarray.apply_ufunc`` call where one
            dimension is named ``"metric"``.
        metric_name: Label to select from ``metrics_da.coords["metric"]``.
        sweep_dim_names: Dimension names to preserve (e.g. ``{freq_dim, amp_dim}``).

    Returns:
        A float ``xarray.DataArray`` containing the selected metric over the sweep
        dimensions.

    """
    out = metrics_da.sel(metric=metric_name).astype(float)
    out = out.drop_vars("metric", errors="ignore")

    leftover_dims = [d for d in out.dims if d not in sweep_dim_names]
    if leftover_dims:
        singleton_dims = [d for d in leftover_dims if out.sizes.get(d, 0) == 1]
        if singleton_dims:
            out = out.squeeze(dim=singleton_dims, drop=True)

        leftover_dims = [d for d in out.dims if d not in sweep_dim_names]
        if leftover_dims:
            out = out.mean(dim=leftover_dims, skipna=True)

    return out
