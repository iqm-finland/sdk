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

"""Experiment for the T2 Ramsey experiment, which measures the rate at which phase information is lost from a qubit."""

from exa.common.data import Parameter, Setting, SettingNode
from exa.core import Experiment, ParallelGroup
from exa.core.analyze_result import AnalyzeResult, PlotDefinition, generic_plot_definition, wrap_mpl_plot
from exa.core.error_estimation.fit_statistical_error import statistical_uncertainty
from exa.core.experiment.utils.gates_utils import ConstantDelay, id_quantum_op
from exa.core.experiment.utils.setting_utils import filter_components_with_drive
import exa.core.model_selection_fitter as msf
from exa.core.observation import RangeValidationRule
from exa.core.run_result import RunResult
from exa.core.util.dataset import annotate
from iqm.cpc.core.observation.observation_parameters import (
    T2_RAMSEY_EXP_TIME_FITS,
    T2_RAMSEY_GAUSS_TIME_FITS,
    T2_RAMSEY_TIME,
    T2_RAMSEY_TIME_FITS,
)
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from pydantic import Field
import xarray as xr

from exa.public_experiments.decay_experiments.shared import (
    NUMBER_OF_ECHOES,
    SIGN_INVERSION,
    decay_sweeps,
    get_target_name,
    standard_cpmg_circuit,
)

from .shared import DecayExperimentOptions

CPMG_DECAY_TIME = Parameter("cpmg_decay_time", "CPMG decay time", unit="s")


@wrap_mpl_plot
def plot_standard_t2_ramsey_with_iterations(  # noqa: D417
    run_result: RunResult,
    fit_result: xr.Dataset,
    qubit: str,
    data_variable: str,
) -> Figure:
    """A function to be used inside a PlotDefinition, attached to an AnalyzeResult.

    Plots the results of a T2 Ramsey experiment for a single qubit, under the
    assumption that it's executed with the default sweeps.

    Args:
        run-result: The run result containing the dataset.
        fit_result: The ModelSelectionFitter result containing the fit data.
        qubit: The qubit to plot.
        data_variable: The name of the data variable to plot.

    Returns:
        A matplotlib Figure object containing the plot of the T2 Ramsey experiment.

    """
    fig, ax = plt.subplots(figsize=(12, 8))
    colorcycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    delay = run_result.dataset[f"gates.id.constant.{qubit}.duration"].values * 1e6
    t2 = fit_result["T_2"]
    t2_stderr = fit_result["T_2_stderr"]
    run_options = run_result.run_definition.options or {}
    iterations = run_options.get("iterations", 1)
    for iteration in range(iterations):
        data = (
            run_result.dataset[data_variable].sel({"options.iterator": iteration + 1})
            if iterations > 1
            else run_result.dataset[data_variable]
        )
        fit = (
            fit_result.data_vars["best_fit"].sel({"options.iterator": iteration + 1})
            if iterations > 1
            else fit_result.data_vars["best_fit"]
        ).transpose(*data.sizes)
        uncertainty_array = (
            fit_result["uncertainty"]
            .sel({"options.iterator": iteration + 1})
            .isel(models=fit_result.best_model_index.sel({"options.iterator": iteration + 1}).values[()])
            if iterations > 1
            else fit_result.data_vars["uncertainty"]
            .isel(models=fit_result.best_model_index)
            .transpose(*data.sizes)
            .values
        )
        ax.plot(
            delay,
            data.values,
            "o",
            color=colorcycle[iteration],
            label=f"Iteration {iteration + 1}",
        )
        ax.plot(delay, fit.values, color=colorcycle[iteration])
        ax.fill_between(
            delay,
            fit.values - uncertainty_array,
            fit.values + uncertainty_array,
            color=colorcycle[iteration],
            alpha=0.2,
        )

    uncertainty = float(statistical_uncertainty(t2.values, np.atleast_1d(t2_stderr.to_numpy())))
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel(r"Delay ($\mu$s)", fontsize=16)
    ax.set_ylabel(data_variable.replace("_", " ").capitalize().replace("Qb", "QB"), fontsize=16)
    ax.set_title(
        rf"""$T_{2}$ Ramsey experiment
        run_id = {str(run_result.run_definition.run_id)},
        {qubit} $T_{2}={t2.mean() * 1e6:.4f} \pm {uncertainty * 1e6:.4f} \mu$s""",
        fontsize=16,
    )
    ax.legend(fontsize=16)

    return fig


def t2_ramsey_fit_and_add_to_dataset(
    analyze_result: AnalyzeResult,
    qubit: str,
    target_name: str,
    wait: str,
    extra_prefix: str | None = None,
    extra_scaling_factor: float = 1.0,
    use_pure_gaussian_model: bool = True,
) -> tuple[
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.DataArray,
    xr.Dataset,
]:
    """Use ModelSelectionFitter to fit one of three models to T2Ramsey data. The models all are a decaying oscillation,
    they differ only by the type of decay. The exponential model uses a simple exponential, the Gaussian model uses
    Gaussian decay only, and the combined model uses a sum of both.

    Args:
        analyze_result: Experiment AnalyzeResult
        qubit: Qubit whose data to analyze
        target_name: Name of the target variable
        wait: The name of the time parameter
        extra_prefix: Extra prefix to add to the fitted name
        extra_scaling_factor: Multiply all output fit parameters with time dimension by this factor.
        use_pure_gaussian_model: If True, will try pure Gaussian model as well.

    Returns:
        Fitted quantities as data arrays.

    """
    fitter = msf.Fitter()
    model_exp = msf.GaussExpSineModel(name="exp")
    model_exp.set_param_hint(name="T_gauss", value=np.inf, vary=False)
    model_gauss = msf.GaussExpSineModel(name="gauss")
    model_gauss.set_param_hint(name="T_exp", value=np.inf, vary=False)
    model_both = msf.GaussExpSineModel(name="both")

    if use_pure_gaussian_model:
        fitter.add_model(model_gauss)
    fitter.add_model(model_exp)
    fitter.add_model(model_both)
    fitter_options = {"max_nfev": 1500, "method": "least_sq", "nan_policy": "raise"}

    target_data = analyze_result.run_result.dataset

    fit_result = fitter.fit(
        target_data,
        datavar=target_name,
        t=wait,
        fitter_options=fitter_options,
    )

    prefix = qubit + "_" + extra_prefix if extra_prefix is not None else qubit

    best_fit = annotate(fit_result["best_fit"], "fit", prefix=target_name)
    best_model_index = annotate(fit_result["best_model_index"], "best_model_index", prefix=prefix)
    r_squared = annotate(fit_result.r2s, "R2", prefix=prefix)
    t_2 = annotate(fit_result.T_2 * extra_scaling_factor, T2_RAMSEY_TIME, prefix=prefix)
    t_2_stderr = annotate(fit_result.T_2_stderr * extra_scaling_factor, "T2_stddev", prefix=prefix)
    t_exp = annotate(fit_result.T_exp * extra_scaling_factor, "T_exp", prefix=prefix)
    t_exp_stderr = annotate(fit_result.T_exp_stderr * extra_scaling_factor, "T_exp_stddev", prefix=prefix)
    t_gauss = annotate(fit_result.T_gauss * extra_scaling_factor, "T_gauss", prefix=prefix)
    t_gauss_stderr = annotate(fit_result.T_gauss_stderr * extra_scaling_factor, "T_gauss_stddev", prefix=prefix)

    analyze_result.add_arrays(
        best_fit, r_squared, t_2, t_2_stderr, t_exp, t_exp_stderr, t_gauss, t_gauss_stderr, best_model_index
    )
    return best_fit, r_squared, t_2, t_2_stderr, t_exp, t_exp_stderr, t_gauss, t_gauss_stderr, fit_result


def analyze_ramsey_one_qubit_msf(
    analyze_result: AnalyzeResult,
    qubit: str,
    target_name: str,
    dut_field_prefix: str | None = None,
    wait_name: str = "gates.id.constant.{qubit}.duration",
) -> None:
    """Analyze the T2 Ramsey decay of a single qubit using Model Selection Fitter (MSF).

    Computes the T2 Ramsey decay time observations and plots the decay as function of the wait time.
    The results are added to the analyze_result object.

    Args:
        analyze_result: The analyze result to mutate with the fit results and observations.
        qubit: The qubit to analyze (qubit name).
        target_name: The name of the target variable in the dataset.
        dut_field_prefix: Optional prefix for the DUT field names in the observations.
        wait_name: The name of the wait time parameter in the dataset, formatted with the qubit name.

    """
    dut_field_prefix = dut_field_prefix or f"characterization.model.{qubit}"
    (
        _,
        _,
        t2_array,
        decay_const_stddev,
        t_exp,
        t_exp_stddev,
        t_gauss,
        t_gauss_stddev,
        fit_result,
    ) = t2_ramsey_fit_and_add_to_dataset(
        analyze_result,
        qubit,
        target_name,
        wait=wait_name.format(qubit=qubit),
    )
    if len(t2_array.dims) > 1 or (len(t2_array.dims) == 1 and t2_array.dims[0] != "options.iterator"):
        analyze_result.plots[qubit] = generic_plot_definition(str(t2_array.name))
        return

    analyze_result.plots[qubit] = PlotDefinition(
        function=plot_standard_t2_ramsey_with_iterations,
        default_kwargs={
            "qubit": qubit,
            "fit_result": fit_result,
            "data_variable": target_name,
        },
    )

    if t2_array.dims == () or (len(t2_array.dims) == 1 and t2_array.dims[0] == "options.iterator"):
        analyze_result.add_observation(
            dut_field=f"{dut_field_prefix}.{T2_RAMSEY_TIME.name}",
            value=float(t2_array.mean()),
            unit=T2_RAMSEY_TIME.unit,
            uncertainty=float(statistical_uncertainty(t2_array.values, np.atleast_1d(decay_const_stddev.values))),
            validation_rules=[RangeValidationRule(0, 1e-3)],
        )
        analyze_result.add_observation(
            dut_field=f"{dut_field_prefix}.{T2_RAMSEY_EXP_TIME_FITS.name}",
            value=np.atleast_1d(t_exp.values),
            unit=T2_RAMSEY_EXP_TIME_FITS.unit,
            uncertainty=np.atleast_1d(t_exp_stddev.values),
            validation_rules=[RangeValidationRule(0, np.inf)],
        )
        analyze_result.add_observation(
            dut_field=f"{dut_field_prefix}.{T2_RAMSEY_GAUSS_TIME_FITS.name}",
            value=np.atleast_1d(t_gauss.values),
            unit=T2_RAMSEY_GAUSS_TIME_FITS.unit,
            uncertainty=np.atleast_1d(t_gauss_stddev.values),
            validation_rules=[RangeValidationRule(0, np.inf)],
        )
        if len(t2_array.dims) == 1 and t2_array.dims[0] == "options.iterator":
            analyze_result.add_observation(
                dut_field=f"{dut_field_prefix}.{T2_RAMSEY_TIME_FITS.name}",
                value=np.atleast_1d(t2_array.values),
                unit=T2_RAMSEY_TIME_FITS.unit,
                uncertainty=np.atleast_1d(decay_const_stddev.values),
                validation_rules=[RangeValidationRule(0, 1e-3)],
            )


def analyze_t2_ramsey(group: tuple[str, ...], analyze_result: AnalyzeResult) -> None:
    """Analyze the T2 Ramsey decay of a single qubit.

    The experiment is parallelized over single qubits (see :attr:`.ParallelGroup.SINGLES`), so this function
    only analyzes one qubit and mutates ``analyze_result`` in place.

    Args:
        group: The parallelisable group, containing a single qubit.
        analyze_result: The analyze result to mutate with the fit results and observations.

    """
    (qubit,) = group
    analyze_ramsey_one_qubit_msf(analyze_result, qubit, get_target_name(analyze_result.run_result, qubit))


class T2RamseyOptions(DecayExperimentOptions):
    """Options to control behavior of the Ramsey experiment."""

    detuning: float = 0.5e6
    """Deviation of qubit drive frequency. Unit: Hz."""

    detuning_for_component: dict[str, float] = Field(default_factory=dict)
    """Component specific detuning values. If a component is not in the dictionary,
    `detuning` is used."""


class ParallelT2Ramsey(Experiment):
    r"""Experiment that uses Ramsey oscillations to determine the dephasing rate of a qubit.

    In addition to relaxation rate, the phase information of a qubit state is lost at an exponential rate.
    The time constant of this exponential decay is called the dephasing rate :math:`T_2^{*}`.

    The experiment performs a Ramsey-type measurement, where two :math:`\pi/2` pulses are sent to the qubit before
    measuring it.
    The drive frequency of the pulse is detuned from the actual drive frequency by
    :attr:`~exa.public_experiments.decay_experiments.t2_ramsey.T2RamseyOptions.detuning` to produce visible
    oscillations.
    The detuning should be chosen to be large enough from the expected true drive frequency to produce visible
    oscillations, but small enough to have some effect on the qubit.
    Usual value is between 100 kHz and 2 MHz.

    Sweeping the delay time between the 2 pulses results in an oscillation pattern that decays at a rate
    :math:`1/T_2^{*}`.
    """

    name = "parallel_t2_ramsey_v3"
    default_label = "T2 Ramsey"
    default_options = T2RamseyOptions(max_delay=40e-6, pulse_sweep_points=101)
    options: T2RamseyOptions
    parallel_group = ParallelGroup.SINGLES
    default_circuit_generation_function = staticmethod(standard_cpmg_circuit)
    default_sweep_generation_function = staticmethod(decay_sweeps)
    default_analyze_function = staticmethod(analyze_t2_ramsey)

    def get_default_circuit_settings(self) -> list[Setting]:
        return [
            Setting(NUMBER_OF_ECHOES, 0),
            Setting(SIGN_INVERSION, False),
        ]

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        """Update settings for the T2 Ramsey experiment.

        Detunes the drive frequency of the qubits and couplers by the specified detuning values in the options.

        Args:
            qubits: List of qubit names.
            couplers: List of coupler names.
            settings: The SettingNode containing the current settings for the experiment.

        """
        settings.controllers.options.iterator = self.options.iterations
        components = filter_components_with_drive(qubits + couplers, settings)
        default_detuning = self.options.detuning

        for component in components:
            frequency = settings.controllers[component].drive.frequency.value
            component_detuning = self.options.detuning_for_component.get(component, default_detuning)
            if frequency is None:
                self.logger.warning("The drive frequency of %s is set to None, can't detune it.", component)
                continue
            settings.controllers[component].drive.frequency = frequency + component_detuning

    def setup_additional_init_properties(self) -> None:
        """Registers the Identity QuantumOp (Wait)."""
        self.register_gate_implementation(
            id_quantum_op.name, "constant", ConstantDelay, set_as_default=True, quantum_op=id_quantum_op
        )
        self.set_calibration_data_for_gate_implementation(
            id_quantum_op.name, "constant", {(qubit,): {"duration": 0.0} for qubit in self.chip_topology.qubits}
        )
