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

"""Standard CPMG experiment."""

from exa.common.data.parameter import Parameter
from exa.common.data.setting_node import Setting, SettingNode
from exa.core import Experiment, ParallelGroup
from exa.core.analyze_result import (
    AnalyzeResult,
    PlotDefinition,
    generic_plot_definition,
    wrap_mpl_plot,
)
from exa.core.error_estimation.fit_statistical_error import statistical_uncertainty
from exa.core.experiment.utils.gates_utils import ConstantDelay, id_quantum_op
import exa.core.model_selection_fitter as msf
from exa.core.observation.observation_validation_rules import RangeValidationRule
from exa.core.run_result import RunResult
from exa.core.util.dataset import annotate
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from .shared import (
    NUMBER_OF_ECHOES,
    SIGN_INVERSION,
    DecayExperimentOptions,
    decay_sweeps,
    get_target_name,
    standard_cpmg_circuit,
)

CPMG_DECAY_TIME = Parameter("cpmg_decay_time", "CPMG decay time", unit="s")


class CPMGOptions(DecayExperimentOptions):  # noqa: D101
    n_echoes: int = 2
    """Number of echoes in the CPMG sequence."""


def analyze_cpmg_single_qubit(group: tuple[str, ...], analyze_result: AnalyzeResult) -> None:
    """Analyze the CPMG decay of a single qubit using :func:`.cpmg.analyze_ramsey_one_qubit_msf`.

    The experiment is parallelized over single qubits (see :attr:`.ParallelGroup.SINGLES`).
    The observation parameters are named after the number of echoes used in the run.

    Args:
        group: The parallelisable group, containing a single qubit.
        analyze_result: The analyze result to mutate with the fit results and observations.

    """
    (qubit,) = group
    run_result = analyze_result.run_result
    n_echoes = run_result.run_definition.sweep_definition.settings.stages.circuit_generation.circuit.n_echoes.value
    new_label = CPMG_DECAY_TIME.label.replace("CPMG", f"CPMG(N={n_echoes})")
    analyze_ramsey_one_qubit_msf(
        analyze_result,
        qubit,
        get_target_name(run_result, qubit),
        observation_parameters=(
            CPMG_DECAY_TIME.model_copy(update={"label": new_label}),
            Parameter(f"cpmg_n_echoes_{n_echoes}_decay_time_fits", f"CPMG(N={n_echoes}) decay time fits", unit="s"),
            Parameter(
                f"cpmg_n_echoes_{n_echoes}_exp_decay_time_fits", f"CPMG(N={n_echoes}) exp decay time fits", unit="s"
            ),
            Parameter(
                f"cpmg_n_echoes_{n_echoes}_gauss_decay_time_fits",
                f"CPMG(N={n_echoes}) gauss decay time fits",
                unit="s",
            ),
        ),
    )


class CPMG(Experiment):
    r"""The CPMG experiment measures dephasing of the qubit at different timescales.

    The CPMG is an application of dynamical decoupling and  a generalization of the Hahn spin echo pulse sequence.
    It uses a pulse sequence where :math:`N` number of equally-spaced X180 gates (echoes) are inserted between
    two Y90 gates.

    The purpose of the echoes is to remove effects of dephasing caused by small variations in the magnetic flux.
    Each echo effectively reverses the direction of the small drift caused by the flux variations, thus preventing the
    drift from accumulating.
    In the limit :math:`N\rightarrow\inf`, the exponential decay should approach the limit :math:`1/2T_1`.

    In the CPMG experiment, the wait time between the gates is then increased to observe an exponentially decaying
    probability of the excited state.

    For more information, see :cite:`Biercuk_2011`.
    """

    name = "cpmg_v3"
    default_label = "CPMG"
    default_options = CPMGOptions(
        max_delay=200e-6,
        pulse_sweep_points=51,
    )
    options: CPMGOptions
    parallel_group = ParallelGroup.SINGLES
    default_circuit_generation_function = staticmethod(standard_cpmg_circuit)
    default_sweep_generation_function = staticmethod(decay_sweeps)
    default_analyze_function = staticmethod(analyze_cpmg_single_qubit)

    def get_default_circuit_settings(self) -> list[Setting]:
        return [
            Setting(NUMBER_OF_ECHOES, self.options.n_echoes),
            Setting(SIGN_INVERSION, False),
        ]

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        settings.controllers.options.iterator = self.options.iterations

    def setup_additional_init_properties(self) -> None:
        self.register_gate_implementation(
            id_quantum_op.name, "constant", ConstantDelay, set_as_default=True, quantum_op=id_quantum_op
        )


@wrap_mpl_plot
def plot_standard_cpmg_with_iterations(
    run_result: RunResult,
    fit_result: xr.Dataset,
    component: str,
    data_variable: str,
) -> Figure:
    """A function to be used inside a PlotDefinition to plot the CPMG data with iterations.

    Plots the results of a T1 experiment for a single qubit, under the
    assumption that it's executed with the default sweeps.

    Args:
        run_result: RunResult instance containing the dataset.
        fit_result: Fit result containing the best fit and uncertainty.
        component: The component to analyze; used for observations and plotting.
        data_variable: Name of the data variable to plot.

    Returns:
        A matplotlib Figure object containing the plot of the CPMG experiment.

    """
    fig, ax = plt.subplots(figsize=(12, 8))
    colorcycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    delay_component = data_variable.split("_")[0]
    delay = run_result.dataset[f"gates.id.constant.{delay_component}.duration"].values * 1e6
    t2 = fit_result["T_2"]
    t2_stderr = fit_result["T_2_stderr"]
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

    n_echoes = run_options.get("n_echoes", np.nan) if run_options else np.nan
    uncertainty = float(statistical_uncertainty(t2.values, np.atleast_1d(t2_stderr.to_numpy())))
    ax.tick_params(axis="both", which="major", labelsize=16)
    ax.set_xlabel(r"Delay ($\mu$s)", fontsize=16)
    ax.set_ylabel(data_variable.replace("_", " ").capitalize().replace("Qb", "QB"), fontsize=16)
    if n_echoes == 1:
        title_string = rf"""T2 Echo experiment,
        run_id = {str(run_result.run_definition.run_id)},
        {component} $T_{2}={t2.mean() * 1e6:.4f} \pm {uncertainty * 1e6:.4f} \mu$s"""
    else:
        title_string = rf"""CPMG experiment, {n_echoes} echoes
        run_id = {str(run_result.run_definition.run_id)},
        {component} $T_{2}={t2.mean() * 1e6:.4f} \pm {uncertainty * 1e6:.4f} \mu$s"""
    ax.set_title(
        title_string,
        fontsize=16,
    )
    ax.legend(fontsize=16)

    return fig


def analyze_ramsey_one_qubit_msf(  # noqa: ANN201
    result: AnalyzeResult,
    component: str,
    target_name: str,
    observation_parameters: tuple[Parameter, Parameter, Parameter, Parameter],
):
    """Analysis which fits an exponential and Gaussian curve to the decaying curve.

    Args:
        result: Analyze results instance.
        component: The component to analyze; used for observations and plotting.
        target_name: Data variable name
        observation_parameters: Tuple of observation parameters

    """
    fitter = msf.Fitter()
    model_exp = msf.GaussExpSineModel(name="exp")
    model_exp.set_param_hint(name="T_gauss", value=np.inf, vary=False)
    model_exp.set_param_hint(name="phi", value=np.pi / 2, vary=False)
    model_exp.set_param_hint(name="f", value=0, vary=False)
    model_gauss = msf.GaussExpSineModel(name="gauss")
    model_gauss.set_param_hint(name="T_exp", value=np.inf, vary=False)
    model_gauss.set_param_hint(name="phi", value=np.pi / 2, vary=False)
    model_gauss.set_param_hint(name="f", value=0, vary=False)
    model_both = msf.GaussExpSineModel(name="both")
    model_both.set_param_hint(name="phi", value=np.pi / 2, vary=False)
    model_both.set_param_hint(name="f", value=0, vary=False)
    fitter.add_model(model_exp)
    fitter.add_model(model_gauss)
    fitter.add_model(model_both)
    fitter_options = {"max_nfev": 1500, "method": "least_sq", "nan_policy": "raise"}

    target_data = result.dataset

    coord_component = target_name.split("_")[0]
    coord = f"gates.id.constant.{coord_component}.duration"
    fit_result = fitter.fit(
        target_data,
        datavar=target_name,
        t=coord,
        fitter_options=fitter_options,
    )

    best_fit = annotate(fit_result["best_fit"], "fit", prefix=target_name)
    best_model_index = annotate(fit_result["best_model_index"], "best_model_index", prefix=component)
    r_squared = annotate(fit_result.r2s, "R2", prefix=component)
    t_2 = annotate(fit_result.T_2, observation_parameters[0], prefix=component)
    t_2_stderr = annotate(fit_result.T_2_stderr, "T2_stddev", prefix=component)
    t_exp = annotate(fit_result.T_exp, "T_exp", prefix=component)
    t_exp_stderr = annotate(fit_result.T_exp_stderr, "T_exp_stddev", prefix=component)
    t_gauss = annotate(fit_result.T_gauss, "T_gauss", prefix=component)
    t_gauss_stderr = annotate(fit_result.T_gauss_stderr, "T_gauss_stddev", prefix=component)

    result.add_arrays(
        best_fit,
        r_squared,
        t_2,
        t_2_stderr,
        t_exp,
        t_exp_stderr,
        t_gauss,
        t_gauss_stderr,
        best_model_index,
    )

    if len(t_2.dims) > 1:
        result.plots[component] = generic_plot_definition(str(t_2.name))
        return

    result.plots[component] = PlotDefinition(
        function=plot_standard_cpmg_with_iterations,
        default_kwargs={
            "component": component,
            "fit_result": fit_result,
            "data_variable": target_name,
        },
    )
    if t_2.dims == () or (len(t_2.dims) == 1 and t_2.dims[0] == "options.iterator"):
        result.add_observation(
            dut_field=f"characterization.model.{component}.{observation_parameters[0].name}",
            value=float(t_2.mean()),
            unit=observation_parameters[0].unit,
            uncertainty=float(statistical_uncertainty(t_2.values, np.atleast_1d(t_2_stderr.values))),
            validation_rules=[RangeValidationRule(0, 10e-3)],
        )
        result.add_observation(
            dut_field=f"characterization.model.{component}.{observation_parameters[2].name}",
            value=np.atleast_1d(t_exp.values),
            unit=observation_parameters[2].unit,
            uncertainty=np.atleast_1d(t_exp_stderr.values).astype(float),
            validation_rules=[RangeValidationRule(0, np.inf)],
        )
        result.add_observation(
            dut_field=f"characterization.model.{component}.{observation_parameters[3].name}",
            value=np.atleast_1d(t_gauss.values),
            unit=observation_parameters[3].unit,
            uncertainty=np.atleast_1d(t_gauss_stderr.values).astype(float),
            validation_rules=[RangeValidationRule(0, np.inf)],
        )
        if len(t_2.dims) == 1 and t_2.dims[0] == "options.iterator":
            result.add_observation(
                dut_field=f"characterization.model.{component}.{observation_parameters[1].name}",
                value=np.atleast_1d(t_2.values),
                unit=observation_parameters[1].unit,
                uncertainty=np.atleast_1d(t_2_stderr.values),
                validation_rules=[RangeValidationRule(0, 10e-3)],
            )
