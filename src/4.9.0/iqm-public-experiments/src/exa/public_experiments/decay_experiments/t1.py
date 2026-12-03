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

"""T1 experiment measures the rate at which an excitation is lost from a qubit."""

from exa.core import (
    AnalyzeResult,
    ChipTopology,
    Experiment,
    ParallelGroup,
    Parameter,
    PlotDefinition,
    RangeValidationRule,
    RunResult,
    ScheduleBuilder,
    SettingNode,
    Sweeps,
    TimeBox,
    annotate,
    generic_plot_definition,
    wrap_mpl_plot,
)
from exa.core.error_estimation.fit_statistical_error import statistical_uncertainty
from exa.core.experiment.utils.gates_utils import ConstantDelay, id_quantum_op
import exa.core.model_selection_fitter as msf
from exa.core.model_selection_fitter.models.exponential_offset_model import biexponential_decay_with_offset
from iqm.cpc.core.observation.observation_parameters import T1_TIME, T1_TIME_FITS
import lmfit
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import root_scalar
import xarray as xr

from .shared import DecayExperimentOptions, iteration_sweep


def t1_circuit(
    group: tuple[str, ...],
    builder: ScheduleBuilder,
) -> TimeBox:
    """Defines the circuit for a parallel T1 experiment.

    The circuit is an X180 gate on the qubit, followed by a delay implemented using the identity gate.

    Args:
        group: The parallelisable group. Should be a single qubit.
        builder: the schedule builder

    Returns:
        The T1 circuit for a single qubit as a timebox containing the schedule.

    """
    (qubit,) = group
    # id_quantum_op/"constant" is registered as a gate implementation in setup_additional_init_properties;
    # representing the wait as a gate gives it a duration setting, used as the sweep coordinate in analysis/plotting.
    wait = builder.get_implementation(id_quantum_op.name, [qubit], impl_name="constant")()
    return (builder.prx([qubit]).rx(np.pi) + wait).set_alap()


def analyze_single_qubit(
    group: tuple[str, ...],
    run_result: RunResult,
    data_color: xr.Dataset,
    use_biexponential_model: bool = False,
) -> AnalyzeResult:
    """Analyze the T1 decay of a single qubit using ``_analyze_t1_circuit_msf``.

    Args:
        group: The parallelisable group. Should be a single qubit.
        run_result: The run result containing the full dataset and run data.
        data_color: The dataset for the colour group this qubit belongs to.
        use_biexponential_model: Fit T1 using model selection with single and bi-exponential models. When false,
            uses only single exponential model.

    Returns:
        The analysis result for the qubit.

    """
    (component,) = group
    run_result.dataset = data_color
    analyze_result = AnalyzeResult(run_result)

    additional_run_properties = run_result.run_definition.additional_run_properties
    targets = (
        additional_run_properties.get("target_data_parameters") or run_result.run_definition.default_data_parameters
    )
    target_name = targets[additional_run_properties["readout_components"].index(component)]

    _analyze_t1_circuit_msf(
        result=analyze_result,
        component=component,
        target_name=target_name,
        observation_parameters=(T1_TIME, T1_TIME_FITS),
        use_biexponential_model=use_biexponential_model,
    )
    return analyze_result


@wrap_mpl_plot
def plot_standard_t1_with_iterations(
    run_result: RunResult,
    fit_result: xr.Dataset,
    component: str,
    data_variable: str,
) -> Figure:
    """A function to be used inside a PlotDefinition, attached to an AnalyzeResult.

    Plots the results of a T1 experiment for a single component, under the
    assumption that it's executed with the default sweeps.

    Args:
        run_result: The run result containing the dataset.
        fit_result: The ModelSelectionFitter result containing the fit data.
        component: The component to plot. Supports coupler or qubit.
        data_variable: The name of the data variable to plot.

    Returns:
        A matplotlib Figure object containing the plot of the T1 experiment.

    """
    fig, ax = plt.subplots(figsize=(12, 8))
    colorcycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    comptype = "Coupler" if "TC" in component else "Qubit"
    delay_component = data_variable.split("_")[0]
    delay = run_result.dataset[f"gates.id.constant.{delay_component}.duration"].values * 1e6
    t1 = fit_result["effective_t1"]
    t1_stderr = fit_result["effective_t1_stderr"]
    run_options = run_result.run_definition.options
    iterations = run_options.get("iterations", 1) if run_options else 1
    for iteration in range(iterations):
        data = (
            run_result.dataset[data_variable].sel({"options.iterator": iteration + 1}).to_numpy()
            if iterations > 1
            else run_result.dataset[data_variable].to_numpy()
        )
        fit = (
            fit_result.data_vars["best_fit"].sel({"options.iterator": iteration + 1}).to_numpy().reshape(data.shape)
            if iterations > 1
            else fit_result.data_vars["best_fit"].to_numpy().reshape(data.shape)
        )
        uncertainty_array = (
            fit_result["uncertainty"]
            .sel({"options.iterator": iteration + 1})
            .isel(models=fit_result.best_model_index.sel({"options.iterator": iteration + 1}).values[()])
            if iterations > 1
            else fit_result.data_vars["uncertainty"]
            .isel(models=fit_result.best_model_index.values[()])
            .values.reshape(data.shape)
        )
        ax.plot(
            delay,
            data,
            "o",
            color=colorcycle[iteration],
            label=f"Iteration {iteration + 1}",
        )
        ax.plot(delay, fit, color=colorcycle[iteration])
        ax.fill_between(delay, fit - uncertainty_array, fit + uncertainty_array, color=colorcycle[iteration], alpha=0.2)

    uncertainty = float(statistical_uncertainty(t1.values, np.atleast_1d(t1_stderr.to_numpy())))
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel(r"Delay ($\mu$s)", fontsize=16)
    ax.set_ylabel(data_variable.replace("_", " ").capitalize().replace("Qb", "QB"), fontsize=16)

    ax.set_title(
        rf"""{comptype} $T_{1}$ experiment
        run_id = {str(run_result.run_definition.run_id)},
        {component} $T_{1}={t1.mean() * 1e6:.4f} \pm {uncertainty * 1e6:.4f} \mu$s""",
        fontsize=16,
    )
    ax.legend(fontsize=16)

    return fig


def _find_single_exp_fit_params(fit_result: xr.Dataset, exp_fit_params: dict, index: int) -> xr.Dataset:
    """Add the single exponential model fitted parameters to the fit result and update best model"""
    fit_result["best_model_index"][index] = 0
    fit_result["best_model"][index] = fit_result["models"][0]

    fit_result.tau.values[index] = exp_fit_params["tau"]
    fit_result.tau_stderr.values[index] = exp_fit_params["tau_stddev"]

    fit_result.A.values[index] = exp_fit_params["A"]
    fit_result.A_stderr.values[index] = exp_fit_params["A_stddev"]

    fit_result.y_0.values[index] = exp_fit_params["y_0"]
    fit_result.y_0_stderr.values[index] = exp_fit_params["y_0_stddev"]

    return fit_result


def _calculate_biexp_effective_t1(fit_result: xr.Dataset, index: int) -> tuple[float, float]:
    """Calculate the effective T1 and uncertainty using biexponential fit parameters"""
    lmfit_result: lmfit.model.ModelResult = fit_result["best_model"][index].values[()]
    tau_a = float(fit_result.tau_a[index])
    tau_b = float(fit_result.tau_b[index])
    A_bi = float(fit_result.A_bi[index])
    y_0_bi = float(fit_result.y_0_bi[index])
    alpha = float(fit_result.alpha[index])

    # Find the point where biexp model equals 1/e
    def objective(x: float) -> float:
        return float(
            biexponential_decay_with_offset(np.asarray(x), A_bi, alpha, tau_a, tau_b, y_0_bi - (A_bi - y_0_bi) / np.e)
        )

    t_1_val = root_scalar(objective, bracket=(0.0, 10 * max(tau_a, tau_b))).root

    # error estimation: calculate partial derivatives and propagate using covariance
    exp_a = np.exp(-t_1_val / tau_a)
    exp_b = np.exp(-t_1_val / tau_b)
    df_dt = -A_bi * (alpha * exp_a / tau_a + (1 - alpha) * exp_b / tau_b)
    df_dalpha = A_bi * (exp_a - exp_b)
    df_dtaua = A_bi * alpha * exp_a * t_1_val / tau_a**2
    df_dtaub = A_bi * (1 - alpha) * exp_b * t_1_val / tau_b**2
    df_dA_bi = alpha * exp_a + (1 - alpha) * exp_b
    df_dy0_bi = 1

    # dt/dtheta_i |t=T1 = - df/dtheta_i|t=T1 / df/dt|t=T1
    gradient_vector = -np.array([df_dA_bi, df_dalpha, df_dtaua, df_dtaub, df_dy0_bi]) / df_dt
    covariance_matrix = lmfit_result.covar
    t_1_variance = gradient_vector @ covariance_matrix @ gradient_vector
    t_1_stderr_val = np.sqrt(t_1_variance)

    return (t_1_val, t_1_stderr_val)


def _use_single_exp_t1(fit_result: xr.Dataset, iterations: int, index: int) -> tuple[xr.Dataset, float, float]:
    """Fall back to the single-exponential fit for one iteration. Adds single exp
    fit parameters to the fit result

    Args:
        fit_result: Fit result from msf.fitter
        iterations: Number of iterations
        index: the index of current iteration

    Returns:
        A tuple with updated fit_result and t1 and t1_stderr

    """
    key = (0,) if iterations == 1 else (0, index)
    exp_fit_params = fit_result["fit"].attrs["fit_parameters"][key]

    fit_result = _find_single_exp_fit_params(fit_result, exp_fit_params, index)
    return fit_result, float(fit_result.tau.values[index]), float(fit_result.tau_stderr.values[index])


def _t1_for_iteration(
    fit_result: xr.Dataset,
    iterations: int,
    index: int,
    uncertainty_threshold: float,
) -> tuple[xr.Dataset, float, float]:
    """Determine effective T1 for a single iteration

    Args:
        fit_result: msf.Fitter fit result dataset
        iterations: number of iterations in the experiment run
        index: the index of current iteration
        uncertainty_threshold: The maximul allowed relave uncertainty to use the biexponential model

    Returns:
        A tuple containing updated fit result, the effective T1 and T1 uncertainty

    """
    if fit_result["best_model_index"][index] == 0:
        tau = float(np.atleast_1d(fit_result.tau.values)[index])
        tau_stderr = float(np.atleast_1d(fit_result.tau_stderr.values)[index])
        return fit_result, tau, tau_stderr

    lmfit_result: lmfit.model.ModelResult = fit_result["best_model"][index].values[()]

    # Due to the nature of the biexp model, the covariance is rarely singular
    if lmfit_result.covar is None:
        return _use_single_exp_t1(fit_result, iterations, index)

    t_1_val, t_1_stderr_val = _calculate_biexp_effective_t1(fit_result, index)
    relative_error = t_1_stderr_val / t_1_val

    # Reject the biexp effective T1 if its uncertainty is undefined or too large
    if np.isnan(relative_error) or relative_error > uncertainty_threshold:
        return _use_single_exp_t1(fit_result, iterations, index)

    return fit_result, t_1_val, t_1_stderr_val


def _analyze_t1_circuit_msf(  # noqa: PLR0915
    result: AnalyzeResult,
    component: str,
    target_name: str,
    observation_parameters: tuple[Parameter, Parameter],
    use_biexponential_model: bool = False,
) -> None:
    """Analyzes the T1 circuit for a single component in the multi-sweep format.

    Args:
        result: The AnalyzeResult to update.
        component: The component to analyze; used for observations and plotting.
        target_name: The name of the variable name.
        observation_parameters: The observation parameters to use for analysis.
        use_biexponential_model: Fit T1 using model selection with single and bi-exponential models. When false,
            Uses only single exponential model.

    """
    uncertainty_threshold = 0.35

    fitter = msf.Fitter()
    model_single = msf.models.ExponentialDecayWithOffset(name="exp")
    fitter.add_model(model_single)

    if use_biexponential_model:
        model_bi = msf.models.BiexponentialDecayWithOffset(name="biexp")
        fitter.add_model(model_bi)

    fitter_options = {"max_nfev": 1500, "method": "leastsq", "nan_policy": "omit"}

    target_data = result.dataset

    coord_component = target_name.split("_")[0]
    coord = f"gates.id.constant.{coord_component}.duration"
    fit_result = fitter.fit(
        target_data,
        datavar=target_name,
        x=coord,
        fitter_options=fitter_options,
    )

    best_fit = annotate(fit_result["best_fit"], "fit", prefix=target_name)
    best_model_index = annotate(fit_result["best_model_index"], "best_model_index", prefix=component)
    r_squared = annotate(fit_result.r2s, "R2", prefix=component)

    # Scalar fit results are temporarily expanded so the iteration loop can index them.
    if is_scalar_fit := (fit_result["best_model_index"].ndim == 0):
        fit_result = fit_result.expand_dims("run").copy()

    fit_result = fit_result.copy(deep=True)

    best_fit = annotate(fit_result["best_fit"], "fit", prefix=target_name)
    best_model_index = annotate(fit_result["best_model_index"], "best_model_index", prefix=component)
    r_squared = annotate(fit_result.r2s, "R2", prefix=component)

    iterations = best_model_index.values.size

    t1_array = np.full(iterations, np.nan)
    t1_std_err_array = np.full(iterations, np.nan)

    # Loop over iteration and update fit result
    for j in range(iterations):
        fit_result, t1_array[j], t1_std_err_array[j] = _t1_for_iteration(
            fit_result, iterations, j, uncertainty_threshold
        )

    if is_scalar_fit:
        # Remove the synthetic "run" dimension before adding arrays to the analysis result.
        fit_result = fit_result.squeeze("run", drop=True)
        t1_array = t1_array[0]
        t1_std_err_array = t1_std_err_array[0]

        best_fit = annotate(fit_result["best_fit"], "fit", prefix=target_name)
        best_model_index = annotate(fit_result["best_model_index"], "best_model_index", prefix=component)
        r_squared = annotate(fit_result.r2s, "R2", prefix=component)

    t_1 = xr.DataArray(
        data=t1_array,
        dims=fit_result.best_model_index.dims,
        coords=fit_result.best_model_index.coords,
    )

    t_1_stderr = xr.DataArray(
        data=t1_std_err_array,
        dims=fit_result.best_model_index.dims,
        coords=fit_result.best_model_index.coords,
    )

    t_1 = annotate(t_1, observation_parameters[0], prefix=component)
    t_1_stderr = annotate(t_1_stderr, "T1_stddev", prefix=component)

    result.add_arrays(best_fit, r_squared, t_1, t_1_stderr, best_model_index)

    # Append effective T1 to fit results
    fit_result["effective_t1"] = t_1
    fit_result["effective_t1_stderr"] = t_1_stderr

    if len(t_1.dims) > 1:
        result.plots[component] = generic_plot_definition(str(t_1))
        return
    result.plots[component] = PlotDefinition(
        function=plot_standard_t1_with_iterations,
        default_kwargs={
            "component": component,
            "fit_result": fit_result,
            "data_variable": target_name,
        },
    )

    if t_1.dims == () or (len(t_1.dims) == 1 and t_1.dims[0] == "options.iterator"):
        result.add_observation(
            dut_field=f"characterization.model.{component}.{observation_parameters[0].name}",
            value=float(t_1.mean()),
            unit=observation_parameters[0].unit,
            uncertainty=float(statistical_uncertainty(t_1.values, np.atleast_1d(t_1_stderr.values))),
            validation_rules=[RangeValidationRule(0, 10e-3)],
        )
        if len(t_1.dims) == 1 and t_1.dims[0] == "options.iterator":
            result.add_observation(
                dut_field=f"characterization.model.{component}.{observation_parameters[1].name}",
                value=np.atleast_1d(t_1.values),
                unit=observation_parameters[1].unit,
                uncertainty=np.atleast_1d(t_1_stderr.values),
                validation_rules=[RangeValidationRule(0, 10e-3)],
            )


def _t1_single_qubit_sweep(
    group: tuple[str, ...],
    chip_topology: ChipTopology,
    settings: SettingNode,
    pulse_sweep_points: int = 41,
    max_delay: float = 100e-6,
    max_delay_for_component: dict[str, float] | None = None,
) -> Sweeps:
    """Default sweep for a single qubit in a parallel T1 experiment.

    The default sweep is over ``settings.gates.id.constant.{qubit}.duration``.
    If ``.DecayExperimentOptions.iterations`` is more than 1, a dummy sweep is added.

    Args:
        group: The parallelisable group. Should be a single qubit.
        chip_topology: Chip topology information (unused).
        settings: Settings to use for the experiment.
        pulse_sweep_points: Number of sweep points.
        max_delay: Maximum delay time in seconds.
        max_delay_for_component: Optional mapping to override max_delay for specific components.

    Returns:
        The sweeps for the given qubit.

    """
    (component,) = group
    max_delay_override = (max_delay_for_component or {}).get(component, max_delay)
    wait_sweep = settings.get_gate_node_for_locus(id_quantum_op.name, component, "constant").duration.sweep(
        np.linspace(0, max_delay_override, pulse_sweep_points)
    )
    sweeps: Sweeps = [(wait_sweep,)]
    if (iterations := settings.controllers.options.iterator.value) > 1:
        sweeps.append(iteration_sweep(settings, iterations))
    return sweeps


class ParallelT1(Experiment):
    r"""Experiment that measures the relaxation time of a qubit.

    Information stored in a qubit decays at an exponential rate.
    The time constant of the decay is called the relaxation time :math:`T_1`.

    The experiment measures :math:`T_1` by preparing selected qubits in the  excited state by playing a pi pulse,
    waiting some time, and measuring the qubit.
    The waiting time is swept to reveal the exponential decay of the excited state probability.
    """

    name = "parallel_t1_v3"
    default_label = "T1"
    parallel_group = ParallelGroup.SINGLES
    default_options = DecayExperimentOptions(pulse_sweep_points=41, max_delay=100e-6)
    options: DecayExperimentOptions
    default_circuit_generation_function = staticmethod(t1_circuit)
    default_sweep_generation_function = staticmethod(_t1_single_qubit_sweep)
    default_analyze_function = staticmethod(analyze_single_qubit)

    def setup_additional_init_properties(self) -> None:
        self.register_gate_implementation(
            id_quantum_op.name, "constant", ConstantDelay, set_as_default=True, quantum_op=id_quantum_op
        )
        self.set_calibration_data_for_gate_implementation(
            id_quantum_op.name, "constant", {(qubit,): {"duration": 0.0} for qubit in self.chip_topology.qubits}
        )

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        settings.controllers.options.iterator = self.options.iterations
