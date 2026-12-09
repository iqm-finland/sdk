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

"""Functionality shared between different decay experiments."""

from collections.abc import Callable, Sequence
from functools import lru_cache, partial

from exa.common.data import DataType, Parameter, SettingNode, Sweep
from exa.common.errors import ValidationError
from exa.common.qcm_data import ChipTopology
from exa.core import Sweeps, get_gate_node_for_locus
from exa.core.analyze_result import (
    AnalyzeResult,
    PlotDefinition,
    generic_plot_definition,
    wrap_mpl_plot,
)
from exa.core.error_estimation.fit_statistical_error import statistical_uncertainty
from exa.core.experiment.utils import plot_with_circuit_index
from exa.core.experiment.utils.analysis_utils import analyze_singles
from exa.core.experiment.utils.gates_utils import id_quantum_op
from exa.core.experiment_definitions import ExperimentOptions
from exa.core.observation import RangeValidationRule
from exa.core.plotting import generic_plot
from exa.core.run_result import RunResult
from exa.core.util.dataset import (
    add_many_data_arrays,
    annotate,
    apply_along_coordinate,
    compute_2d_fit,
    multifit_along_coordinates,
)
from exa.core.util.model_functions import get_estimated_exponent, get_exponential_fitter
from iqm.pulse.builder import ScheduleBuilder, SchedulingStrategy
from iqm.pulse.timebox import TimeBox
from iqm.station_control.client.qon import QONGateMetric, QONMetric, QONSystemMetric, locus_to_locus_str
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
import numpy as np
from pydantic import Field
from sympy import Matrix, exp, lambdify, symbols
from sympy.simplify import simplify
import xarray as xr

WAIT_TIME = Parameter("wait_time", "Wait time", unit="s")
"""Total wait time in :func:`.standard_cpmg_circuit`."""

NUMBER_OF_ECHOES = Parameter("n_echoes", "Number of echoes", unit="")
"""Number of echoes in :func:`.standard_cpmg_circuit`."""

SIGN_INVERSION = Parameter("sign_inversion", data_type=DataType.BOOLEAN, unit="")
"""Finish the :func:`.standard_cpmg_circuit` with a -90 degree rotation instead of 90."""

T_11_10_TIME = Parameter("decay_time_11_10", "|11> -> |10> decay constant", "s")
T_11_01_TIME = Parameter("decay_time_11_01", "|11> -> |01> decay constant", "s")
T_10_00_TIME = Parameter("decay_time_10_00", "|10> -> |00> decay constant", "s")
T_01_00_TIME = Parameter("decay_time_01_00", "|01> -> |00> decay constant", "s")

DECAY_PARAMETERS = [T_11_10_TIME, T_11_01_TIME, T_10_00_TIME, T_01_00_TIME]

INITIAL_FINAL_INDEX = Parameter("initial_final_index", "Initial and Final Index")
INITIAL_FINAL_STATE = Parameter("initial_final_state", "Initial and Final State")
REORDERED_RESULT = Parameter("reordered_result", "Reordered Results")

INITIAL_FINAL_STATE_MAPPING = [
    "|01> -> |00>",
    "|01> -> |01>",
    "|01> -> |10>",
    "|01> -> |11>",
    "|10> -> |00>",
    "|10> -> |01>",
    "|10> -> |10>",
    "|10> -> |11>",
    "|11> -> |00>",
    "|11> -> |01>",
    "|11> -> |10>",
    "|11> -> |11>",
]


def get_target_name(run_result: RunResult, qubit: str) -> str:
    """Return the name of the target data variable of ``qubit`` in ``run_result``."""
    additional_run_properties = run_result.run_definition.additional_run_properties
    targets = (
        additional_run_properties.get("target_data_parameters") or run_result.run_definition.default_data_parameters
    )
    return targets[additional_run_properties["readout_components"].index(qubit)]


def decay_sweeps(
    group: tuple[str, ...],
    chip_topology: ChipTopology,
    settings: SettingNode,
    pulse_sweep_points: int = 41,
    max_delay: float = 200e-6,
    max_delay_for_component: dict[str, float] | None = None,
) -> Sweeps:
    """Returns sweeps for decay experiments for a single qubit.

    The experiment is parallelized over single qubits (see :attr:`.ParallelGroup.SINGLES`), so this function
    only defines the sweeps of one qubit.
    The default sweep is over :const:`settings.gates.id.constant.{qubit}.duration`.
    If the iterator setting ``controllers.options.iterator`` is more than 1, a dummy sweep is added.

    Args:
        group: The parallelisable group, containing a single qubit.
        chip_topology: Chip topology information (not used in this function).
        settings: Settings to use for the experiment.
        pulse_sweep_points: Number of sweep points. Defaults to 41.
        max_delay: Maximum delay time in seconds. Defaults to 200e-6.
        max_delay_for_component: Optional mapping to override max_delay for specific components. Defaults to None.

    Returns:
        The sweeps for the given qubit.

    """
    (qubit,) = group
    max_delay_override = (max_delay_for_component or {}).get(qubit, max_delay)
    wait_sweep = settings.get_gate_node_for_locus(id_quantum_op.name, qubit, "constant").duration.sweep(
        np.linspace(0, max_delay_override, pulse_sweep_points)
    )
    sweeps: Sweeps = [(wait_sweep,)]
    if (iterations := settings.controllers.options.iterator.value) > 1:
        sweeps.append(iteration_sweep(settings, iterations))
    return sweeps


def standard_cpmg_circuit(
    group: tuple[str, ...],
    builder: ScheduleBuilder,
    n_echoes: int,
    sign_inversion: bool = False,
    round_wait_times: bool = True,
) -> TimeBox:
    """Circuit generator for standard CPMG pulse sequence.

    The pulse sequence is :math:`[Y_{90}, I(t/2N), (X_{180}, I(t/N))^{N-1}, X_{180}, I(t/2N), Y_{90}]`
    where :math:`I(t)` is a wait pulse of duration :math:`t` and :math:`N` is the number of echoes.
    The last pulse is :math:`Y_{-90}` if `sign_inversion` is True.
    In case :math:`N=0`, the sequence is :math:`[Y_{90}, I(t), Y_{90}]`.

    .. note::
        Each individual wait time (of duration `wait_time/n_echoes` or `wait_time/(2*n_echoes)`) must be compatible
        with each qubit's channel granularity which is set by the control hardware.
        This can be mitigated by setting `round_wait_times` to True, in which case the schedule builder will
        automatically adjust each wait time to the granularity. Be aware that in this case the CPMG sequence might
        have altered wait times, which impacts the meaning of the experiment (in the sense of noise spectral analysis)
        and may render the analysis result meaningless.

    The experiment is parallelized over single qubits (see :attr:`.ParallelGroup.SINGLES`), so this function
    only generates the circuit of one qubit.

    Args:
        group: The parallelisable group, containing a single qubit.
        builder: The schedule builder.
        n_echoes: total number of echoes to be used between the two Y pulses.
        sign_inversion: if True, flips the sign of the last rotation.
        round_wait_times:
            Tells the schedule builder to round each individual wait time between the pulses to
            the nearest possible value allowed by the granularity of the qubit channel.
            If True, this might produce altered wait times, which will impact the meaning of the experiment result.
            If False, an error might be raised if the requested wait time is not possible to achieve on a channel.

    Returns:
        The CPMG circuit for the qubit as a nested timebox containing the schedule.

    """
    (qubit,) = group
    boxes = []
    y_90 = builder.prx([qubit]).ry(np.pi / 2)
    boxes.extend([y_90])
    wait_gate = builder.get_implementation(id_quantum_op.name, [qubit], impl_name="constant")

    if n_echoes > 0:
        x_180 = builder.prx([qubit]).rx(np.pi)
        wait_full = builder.wait([qubit], wait_gate.calibration_data["duration"] / n_echoes, rounding=round_wait_times)
        wait_half = builder.wait(
            [qubit], wait_gate.calibration_data["duration"] / (2 * n_echoes), rounding=round_wait_times
        )
        boxes.extend([wait_half] + [x_180, wait_full] * (int(n_echoes) - 1) + [x_180, wait_half])
    else:
        boxes.extend([builder.wait([qubit], wait_gate.calibration_data["duration"], rounding=round_wait_times)])

    if sign_inversion:
        boxes.extend([builder.prx([qubit]).ry(-np.pi / 2)])
    else:
        boxes.extend([y_90])

    return TimeBox.composite(boxes, scheduling=SchedulingStrategy.ALAP)


def analyze_exponential_decay(
    run: RunResult,
    observation_parameters: tuple[Parameter, Parameter | None],
    coord: str,
    qubits: Sequence[str] | None = None,
    guesses: dict[str, float] | None = None,
    decay_symbol: str = "time_constant",
) -> AnalyzeResult:
    """Fit exponentially decaying curves to the excited state probabilities.

    If there were no extra sweeps or the only extra sweep was the dummy iteration, outputs the decay constant of the
    fit as the observation given by the first of parameter `observation_parameters`.

    If the sweep was over the dummy iteration, the decay constant is computed as the statistical average of the
    iterations. In this case, the constants of the individual fits are output as the second
    parameter of `observation_parameters`.

    Plots the excited state probability if there were max 1 extra sweep, otherwise the T1 is plotted over the
    extra dimensions.

    Args:
        run: RunResult to analyze.
        observation_parameters: Tuple of a parameter and an optional parameter.
            The first one represents the observed exponential decay constant as a scalar (possibly averaged).
            The second one the list of the individual decay constants.
        qubits: Apply the analysis to these qubits. By default, analyzes all.
        guesses: dict from qubit names to guesses for the decay constants. Can be used to force an initial guess for
            the fitter. Unit: s.
        decay_symbol: Short string for the decay constant, like ``"T1"`` or ``"T2"``.
        coord: Coordinate to use for the fit.

    Returns:
        AnalyzeResult instance.

    """
    return analyze_singles(
        run,
        _analyze_one_qubit,
        qubits,
        observation_parameters=observation_parameters,
        guesses=guesses or {},
        decay_symbol=decay_symbol,
        coord=coord,
    )


def _analyze_one_qubit(
    analyze_result: AnalyzeResult,
    qubit: str,
    target_name: str,
    observation_parameters: tuple[Parameter, Parameter],
    guesses: dict[str, float],
    decay_symbol: str,
    coord: str,
    dut_field_prefix: str | None = None,
) -> None:
    coord = coord.format(component=qubit)
    dut_field_prefix = dut_field_prefix or f"characterization.model.{qubit}"
    data_array = analyze_result.run_result.dataset[target_name]
    fit, decay_const, decay_const_stddev = apply_along_coordinate(
        data_array=data_array,
        coord=coord,
        func=get_exponential_fitter(decay_estimate=guesses.get(qubit), decay_symbol=decay_symbol),
        returns=[decay_symbol, f"{decay_symbol}_stddev"],
        prefix=qubit,
    )
    annotate(decay_const, observation_parameters[0], prefix=qubit)
    analyze_result.add_arrays(fit, decay_const)

    if len(decay_const.dims) > 1:
        analyze_result.plots[qubit] = generic_plot_definition(str(decay_const.name))
        return

    analyze_result.plots[qubit] = generic_plot_definition(target_name, coords=[coord])
    first_dim_is_iteration = len(decay_const.dims) == 1 and decay_const.dims[0] in {
        "iteration",
        analyze_result.settings.controllers.options.iterator.name,
    }

    if decay_const.dims == () or first_dim_is_iteration:
        analyze_result.add_observation(
            dut_field=f"{dut_field_prefix}.{observation_parameters[0].name}",
            value=float(decay_const.mean()),
            unit=observation_parameters[0].unit,
            uncertainty=float(statistical_uncertainty(decay_const.values, np.atleast_1d(decay_const_stddev.values))),
            validation_rules=[RangeValidationRule(0, 1e-3)],
        )
        if observation_parameters[1] and first_dim_is_iteration:
            analyze_result.add_observation(
                dut_field=f"{dut_field_prefix}.{observation_parameters[1].name}",
                value=np.atleast_1d(decay_const.values),
                unit=observation_parameters[1].unit,
                uncertainty=np.atleast_1d(decay_const_stddev.values),
                validation_rules=[RangeValidationRule(0, 1e-3)],
            )


def get_geometric_wait_sweep(settings: SettingNode, qubit: str, max_wait: float, wait_sweep_points: int) -> Sweep:
    """Calculate a geometric sweep of wait times, used in T1-like experiments. Makes sure each point in the sweep is
    compatible with the instrument granularity.

    Args:
        settings: Full setting tree.
        qubit: Qubit for which to create the sweep.
        max_wait: The longest wait in the sweep.
        wait_sweep_points: The maximum number of points in the sweep.

    Returns:
        A Sweep containing the sweep of the WAIT_TIME parameter.

    """
    sampling_rate_drive = settings.controllers[qubit].drive.awg.sampling_rate.value
    granularity = settings.controllers[qubit].drive.awg.instruction_duration_granularity.value
    min_samples = settings.controllers[qubit].drive.awg.instruction_duration_min.value

    min_delay_samples = min_samples / granularity
    max_delay_samples = max_wait * sampling_rate_drive / granularity

    # use geometric space as we are expecting an exponential
    delay_list = np.unique(
        np.geomspace(min_delay_samples, max_delay_samples, wait_sweep_points, dtype=int)
        * granularity
        / sampling_rate_drive
    ).tolist()
    wait_sweep = Sweep(
        parameter=WAIT_TIME,
        data=delay_list,
    )
    return wait_sweep


@lru_cache
def get_decay_function_array(use_direct_decay: bool = False) -> np.ndarray:
    """Precalculate the matrix of functions used for fitting a model based on a continuous Markov process. We start
    from a generator matrix Q, parametrized with some parameters. Then, we calculate exp(t * Q), where t is a time
    parameter using the symbolic math library sympy. Next, this symbolic matrix is converted into an array of callables,
    whose first argument is t, and subsequent arguments are parameters of Q in order.

    Args:
        use_direct_decay: If True, adds a direct decay between state 11 and 00 to the model.

    Returns:
        An array of functions describing the dynamics of a decaying two-qubit four-level system.

    """
    time_axis = symbols("t", real=True)
    relax_rate_11_10, relax_rate_11_01, relax_rate_10_00, relax_rate_01_00, relax_rate_11_00 = symbols(
        [
            "R_32",
            "R_31",
            "R_20",
            "R_10",
            "R_30",
        ],
        real=True,
    )

    if use_direct_decay:
        markov_generator_matrix = Matrix(
            [
                [0, 0, 0, 0],
                [
                    relax_rate_01_00,
                    -relax_rate_01_00,
                    0,
                    0,
                ],
                [relax_rate_10_00, 0, -relax_rate_10_00, 0],
                [
                    relax_rate_11_00,
                    relax_rate_11_01,
                    relax_rate_11_10,
                    -relax_rate_11_10 - relax_rate_11_01 - relax_rate_11_00,
                ],
            ]
        )
    else:
        markov_generator_matrix = Matrix(
            [
                [0, 0, 0, 0],
                [
                    relax_rate_01_00,
                    -relax_rate_01_00,
                    0,
                    0,
                ],
                [relax_rate_10_00, 0, -relax_rate_10_00, 0],
                [0, relax_rate_11_01, relax_rate_11_10, -relax_rate_11_10 - relax_rate_11_01],
            ]
        )

    def _decoy_zeros(time: float | np.ndarray | xr.DataArray, *args) -> float | np.ndarray | xr.DataArray:
        _ = args
        return 0.0 * time

    decay_matrix = simplify(exp(time_axis * markov_generator_matrix))
    function_array = np.array(
        [
            [
                lambdify(
                    (time_axis, relax_rate_11_10, relax_rate_11_01, relax_rate_10_00, relax_rate_01_00),
                    decay_matrix[j, i],
                )
                if decay_matrix[j, i]
                else _decoy_zeros
                for i in range(4)
            ]
            for j in range(4)
        ]
    )
    return function_array


def get_readout_error_matrix(e_error_1: float, g_error_1: float, e_error_2: float, g_error_2: float) -> np.ndarray:
    """Produces a readout assignment matrix for 2 qubits from individual misassignment errors.

    Args:
        e_error_1: probability of measuring 0 if the state of the first qubit is excited
        g_error_1: probability of measuring 1 if the state of the first qubit is ground
        e_error_2: probability of measuring 0 if the state of the second qubit is excited
        g_error_2: probability of measuring 1 if the state of the second qubit is ground

    Returns:
        A readout assignment matrix.

    """
    error_matrix = np.array(
        [
            [
                (1 - g_error_1) * (1 - g_error_2),
                (1 - g_error_1) * g_error_2,
                g_error_1 * (1 - g_error_2),
                g_error_1 * g_error_2,
            ],  # state is 00
            [
                (1 - g_error_1) * e_error_2,
                (1 - g_error_1) * (1 - e_error_2),
                g_error_1 * e_error_2,
                g_error_1 * (1 - e_error_2),
            ],  # state is 01
            [
                e_error_1 * (1 - g_error_2),
                e_error_1 * g_error_2,
                (1 - e_error_1) * (1 - g_error_2),
                (1 - e_error_1) * g_error_2,
            ],  # state is 10
            [
                e_error_1 * e_error_2,
                e_error_1 * (1 - e_error_2),
                (1 - e_error_1) * e_error_2,
                (1 - e_error_1) * (1 - e_error_2),
            ],  # state is 11
        ]
    )
    return error_matrix


def get_4state_exponential_2d_fitter(
    time_axis_scale: float = 1.0,
    time_11_10_estimate: None | float = None,
    time_11_01_estimate: None | float = None,
    time_10_00_estimate: None | float = None,
    time_01_00_estimate: None | float = None,
    readout_error_estimate: None | float | list[float] = None,
) -> Callable:
    """Generates a 2-dimensional fitter for the data from a coupled T1 experiment, where states 01, 10 and 11 are
    prepared, and their decay is observed. The fitter uses a Markov continuous process generator matrix as a base,
    and it also fits the parameters of the readout assignment matrix, correcting for the amplitudes spilling into
    other counter containers.
    The Markov process model only includes single photon events and assumes zero temperature.

    Args:
        time_axis_scale: Scaling for the time axis. Typically either 1.0, or the duration of the CZ gate
            if the x-axis is 'n_cphases'.
        time_11_10_estimate: estimate for the decay time from 11 to 10.
        time_11_01_estimate: estimate for the decay time from 11 to 01.
        time_10_00_estimate: estimate for the decay time from 10 to 00.
        time_01_00_estimate: estimate for the decay time from 01 to 00.
        readout_error_estimate: estimate for the readout error, used to fit the readout assignment matrix.

    Returns:
        A fitter function compatible with multifit_along_coordinates.

    """
    decay_function_array = get_decay_function_array()

    def _decay_model(x, y, time_11_10, time_11_01, time_10_00, time_01_00, e_error_1, g_error_1, e_error_2, g_error_2):  # noqa: ANN001, ANN202, PLR0913
        readout_error_matrix = get_readout_error_matrix(e_error_1, g_error_1, e_error_2, g_error_2)
        t_axis = x * time_axis_scale
        y_int = y.astype(int) + 4  # index array does not include the first 4 state combinations - we don't prepare 00
        result = np.zeros_like(x, dtype=float)

        def _get_readout_state(initial_state: int, evolving_state: int):  # noqa: ANN202
            return initial_state ^ evolving_state

        def _get_readout_mixed_model(initial_state: int, evolving_state: int):  # noqa: ANN202
            correct_readout_state = _get_readout_state(initial_state, evolving_state)
            partial_result = np.zeros_like(x, dtype=float)
            for k in range(4):
                partial_result += readout_error_matrix[
                    correct_readout_state, _get_readout_state(initial_state, k)
                ] * decay_function_array[initial_state][k](
                    t_axis, 1 / time_11_10, 1 / time_11_01, 1 / time_10_00, 1 / time_01_00
                )
            return partial_result

        for i in range(1, 4):
            for j in range(4):
                result += np.where(y_int == 4 * i + j, _get_readout_mixed_model(i, j), np.zeros_like(x, dtype=float))

        return result

    def _fitter(x, y, z, cloned_arguments=None):  # noqa: ANN001, ANN202
        if z.shape == (len(x), len(y)):
            z = z.T
        # calculate estimates based on the first slice
        t = x * time_axis_scale
        time_11_10 = time_11_10_estimate or 2 * get_estimated_exponent(t, z[11])
        time_11_01 = time_11_01_estimate or 2 * get_estimated_exponent(t, z[11])
        time_10_00 = time_10_00_estimate or get_estimated_exponent(t, z[4])
        time_01_00 = time_01_00_estimate or get_estimated_exponent(t, z[0])

        m_00 = readout_error_estimate or z[11][np.argmax(x)] / 2
        m_11 = readout_error_estimate or z[8][np.argmin(x)] / 2
        estimates = {
            "time_11_10": time_11_10,
            "time_11_01": time_11_01,
            "time_10_00": time_10_00,
            "time_01_00": time_01_00,
            "e_error_1": m_00,
            "e_error_2": m_00,
            "g_error_1": m_11,
            "g_error_2": m_11,
        }
        return compute_2d_fit(x, y, z, _decay_model, estimates, cloned_arguments, only_index_y=True)

    return _fitter


@wrap_mpl_plot
def plot_t1coupled_rates_cdf(
    run_result: RunResult,
    locus: list[str] | str,
    decay_parameter: str | list[str],
) -> Figure:
    """A function to be used inside a PlotDefinition, attached to an AnalyzeResult. Plots cumulative distributions
    for decay parameters on the gate separately.

    Args:
        run_result: The run result containing the full dataset and run data.
        locus: The qubit names for the pair.
        decay_parameter: Key(s) to the decay time data.

    Returns:
        A matplotlib Figure object that contains the plot of decay parameters CDF.

    """
    dataset = run_result.dataset

    fig, axs = plt.subplots(1, 1, constrained_layout=True)
    if isinstance(decay_parameter, str):
        decay_parameter = [decay_parameter]

    for param in decay_parameter:
        median = float(np.median(dataset[param].values))
        axs.hist(
            dataset[param].values,
            2000,
            density=True,
            histtype="step",
            cumulative=True,
            linewidth=2.5,
            label=f"{dataset[param].long_name} median {median:.2e} s",
        )

    axpolygons = [poly for poly in axs.get_children() if isinstance(poly, Polygon)]
    for poly in axpolygons:
        poly.set_xy(poly.get_xy()[:-1])

    axs.set_xscale("log")
    axs.set_xlabel("Decay time [s]")
    axs.set_ylabel("Experimental CDF")
    axs.legend()
    axs.set_title(
        f"{run_result.run_definition.experiment_label} for {locus}, run_id = {str(run_result.run_definition.run_id)}"
    )
    return fig


def _add_reordered_readout_results(
    group: tuple[str, ...],
    chip_topology: ChipTopology,
    run_result: RunResult,
    data_color: xr.Dataset,
    prefix: str,
    reverse_qubits: bool = False,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Reorders the readout results to follow initial_final state. Collapses one dimension.

    Args:
        group: The component names, for CONNECTED_PAIRS it is target_qubit, control_qubit,
               for STAR_TRIPLETS it is target_qubit, resonator, move_qubit.
        chip_topology: The chip topology.
        run_result: The run result containing the full dataset and run data.
        data_color: The dataset for the colour group this pair belongs to.
        prefix: Prefix to add to array names.
        reverse_qubits: If True, qubits in the locus of the CZ gates are in the order opposite to the target-control
            used to prepare the states.

    Returns:
        Reordered array and its new coordinate.

    """
    target_qubit, control_qubit = group[0], group[-1]
    coupler = chip_topology.get_coupler_for(target_qubit, group[1])

    # Figure out readout grouping
    readout_group_names = run_result.run_definition.additional_run_properties["readout_group_names"]  # type: ignore[index]
    readout_groups = run_result.run_definition.additional_run_properties["readout_groups"]  # type: ignore[index]
    readout_group = readout_groups[readout_group_names.index(coupler)]

    if readout_group == [target_qubit, control_qubit]:
        readout_order = True
    elif readout_group == [control_qubit, target_qubit]:
        readout_order = False
    else:
        raise ValidationError("Critical error handling readout groups. This analysis assumes counter readout.")

    basis_param = f"{coupler}_multi_qubit_basis"
    result_param = f"{coupler}_counter_readout"

    # the integers in the lists for `if_vals` should be interpreted as binary strings. For example, 13 is 1101. The
    # first two digits represent the initial state on two qubits, and the last digits represent the final state.
    # Thus, 13 is 1101 is initial 11, final 01.
    # This needs to be reordered, as the qubits the experiment was originally run are in order input by the user,
    # qubits in the cz locus (which we want to have in the observation) are in order usually defined by which qubit
    # is tunable, and the qubits in the readout group are ordered alphanumerically.
    if readout_order and not reverse_qubits:
        if_vals = np.array([5, 4, 7, 6, 10, 11, 8, 9, 15, 14, 13, 12])
    elif not readout_order and not reverse_qubits:
        if_vals = np.array([5, 7, 4, 6, 10, 8, 11, 9, 15, 13, 14, 12])
    elif readout_order and reverse_qubits:
        if_vals = np.array([10, 11, 8, 9, 5, 4, 7, 6, 15, 14, 13, 12])
    else:
        if_vals = np.array([10, 8, 11, 9, 5, 7, 4, 6, 15, 13, 14, 12])
    if_index = INITIAL_FINAL_INDEX.build_data_array(if_vals)
    if_state = INITIAL_FINAL_STATE.build_data_array(
        np.array([INITIAL_FINAL_STATE_MAPPING[i - 4] for i in if_vals]),
        dimensions=(if_index.name,),  # type: ignore[arg-type]
        coords={if_index.name: if_index},
    )
    counter_readout = data_color[result_param]
    data_to_concat = [
        counter_readout.sel({"initial_state": i + 1, basis_param: j}, drop=True) for i in range(3) for j in range(4)
    ]
    new_array = annotate(
        xr.concat(data_to_concat, if_index)
        .assign_coords({if_state.name: if_state})
        .sortby(if_index.name)
        .swap_dims({if_index.name: if_state.name}),
        REORDERED_RESULT,
        prefix=prefix,
    )
    run_result.dataset.update({new_array.name: new_array})

    return new_array, if_state


def _add_clean_fit_results_t1_coupled(
    dataset: xr.Dataset,
    fit_results: tuple[xr.DataArray, ...],
    if_state: xr.DataArray,
    fit_x_parameter: str,
    time_axis_scale: float,
    prefix: str,
) -> list[str]:
    """Add to the dataset the readout mitigated populations of each state, according to the fit, for better
     visualization.

    Args:
        dataset: Dataset to add things to.
        fit_results: Results of the fit.
        if_state: Initial-final state data array.
        fit_x_parameter: Name of the x-axis parameter used for the fit.
        time_axis_scale: Scaling for the x-axis used in the fit.
        prefix: Prefix to add to data array names.

    Returns:
        List of names of time parameters to plot on the CDF plot later.

    """
    decay_params_plot = []
    for decay_array, decay_parameter in zip(fit_results[1:5], DECAY_PARAMETERS):
        new_decay_array = annotate(decay_array, decay_parameter, prefix=prefix)
        dataset.update({new_decay_array.name: new_decay_array})
        decay_params_plot.append(new_decay_array.name)

    new_decay_arrays = []
    for decay_array, decay_parameter in zip(fit_results[5:], DECAY_PARAMETERS):
        new_decay_array = annotate(decay_array, decay_parameter.name + "_stddev", prefix=prefix)
        new_decay_arrays.append(new_decay_array)
    add_many_data_arrays(dataset, new_decay_arrays)

    clean_fits = []
    function_array = get_decay_function_array()
    fitted_rates = [1 / fitted_time for fitted_time in fit_results[1:5]]
    for i in range(3):
        for j in range(4):
            clean_fit = function_array[i + 1, j](dataset[fit_x_parameter] * time_axis_scale, *fitted_rates)
            for dim in fit_results[1].dims:
                if dim not in clean_fit.dims:
                    clean_fit = clean_fit * dataset[dim]
            clean_fits.append(clean_fit)
    clean_fit_array = xr.concat(clean_fits, dataset[if_state.name], coords="minimal")
    clean_fit_param = Parameter("readout_mitigated_pop", "Readout Mitigated Population")
    dataset.update({(arr := annotate(clean_fit_array, clean_fit_param, prefix=prefix)).name: arr})
    return decay_params_plot  # type: ignore[return-value]


def analyze_t1coupled_single_pair(
    group: tuple[str, ...],
    chip_topology: ChipTopology,
    run_result: RunResult,
    data_color: xr.Dataset,
    settings: SettingNode,
    circuit_index: int,
    use_cz_gates: bool,
) -> AnalyzeResult:
    """Performs the analysis on a single pair of qubits.

    The 4 decay times, quantifying single-photon decay events that may occur in a system of two coupled qubits,
    are fitted to the data. It supports experiments which fill the time with waits, or with a sequence of CZ gates.

    Args:
        group: The component names, for CONNECTED_PAIRS it is target_qubit, control_qubit,
               for STAR_TRIPLETS it is target_qubit, resonator, move_qubit.
        chip_topology: The chip topology.
        run_result: The run result containing the full dataset and run data.
        data_color: The dataset for the colour group this pair belongs to.
        settings: The settings tree.
        circuit_index: Index of the colour group this pair belongs to.
        use_cz_gates: Is the experiment using CZ gates or just wait?

    Returns:
         The analysis result for the pair.

    """
    reverse_qubits = False
    if use_cz_gates:
        node = get_gate_node_for_locus((group[0], group[1]), settings, "cz")
        impl = node.name.split(".")[2]
        locus_str = node.name.split(".")[3]
        if locus_to_locus_str(group[::-1]) == locus_str:
            # order the qubits based on the CZ locus string to avoid misunderstanding the observation names
            group = group[::-1]
            reverse_qubits = True
        gate = "cz"
    else:
        locus_str = locus_to_locus_str(group)
        gate = None
        impl = None

    new_array, if_state = _add_reordered_readout_results(
        group, chip_topology, run_result, data_color, locus_str, reverse_qubits
    )

    if use_cz_gates:
        cz_default_node = get_gate_node_for_locus([group[0], group[1]], settings, "cz")
        time_axis_scale = cz_default_node.duration.value
        fit_x_parameter = "n_cphases"
    else:
        time_axis_scale = 1.0
        fit_x_parameter = WAIT_TIME.name

    fit_results = multifit_along_coordinates(  # type: ignore[call-overload]
        data_array=new_array,
        main_coord=fit_x_parameter,
        supp_coord=if_state.name,  # "initial_final_index",
        func=get_4state_exponential_2d_fitter(time_axis_scale),
        returns=[
            "time_11_10",
            "time_11_01",
            "time_10_00",
            "time_01_00",
            "time_11_10_stddev",
            "time_11_01_stddev",
            "time_10_00_stddev",
            "time_01_00_stddev",
        ],
        cloned_arguments=[],
        prefix=locus_str,
    )
    fit = fit_results[0]
    run_result.dataset.update({fit.name: fit})
    decay_params_plot = _add_clean_fit_results_t1_coupled(
        run_result.dataset, fit_results, if_state, fit_x_parameter, time_axis_scale, locus_str
    )

    if len(fit.dims) == 2:
        plots = {
            f"{group[0]}__{group[1]}_t1coupled_with_fit": PlotDefinition(
                partial(plot_with_circuit_index, generic_plot, circuit_index),
                {"data_variable": new_array.name, "coords": [fit_x_parameter, if_state.name]},
            )
        }
    elif settings.controllers.options.iterator.name in fit.dims or "iteration" in fit.dims:
        plots = {
            f"{group[0]}__{group[1]}_t1coupled_decay_dist": PlotDefinition(
                partial(plot_with_circuit_index, plot_t1coupled_rates_cdf, circuit_index),
                {
                    "locus": group,
                    "decay_parameter": decay_params_plot,
                },
            )
        }
    else:
        plots = {}

    analyze_result = AnalyzeResult(run_result=run_result, plots=plots)

    time_names = [param.name for param in DECAY_PARAMETERS]
    time_stddev_names = [param.name + "_stddev" for param in DECAY_PARAMETERS]
    for time_name, time_stddev_name in zip(
        time_names,
        time_stddev_names,
    ):
        t1_param = Parameter(
            time_name,
            time_name,
            "s",
        )
        t1_fits_param = Parameter(
            f"{time_name}_fits",
            f"Fits of {time_name}",
            "s",
        )
        decay_const = analyze_result.dataset[f"{locus_str}_{time_name}"]
        decay_const_stddev = analyze_result.dataset[f"{locus_str}_{time_stddev_name}"]
        add_decay_constant_observations(
            locus_str,
            analyze_result,
            [decay_const],
            [decay_const_stddev],
            [t1_param],
            [t1_fits_param],
            gate=gate,
            implementation=impl,
        )

    return analyze_result


def add_decay_constant_observations(  # noqa: PLR0913
    qubit: str,
    analyze_result: AnalyzeResult,
    decay_constants: list[xr.DataArray],
    decay_constant_stderrs: list[xr.DataArray],
    mean_params: list[Parameter],
    fits_params: list[Parameter],
    mean_exponent: int = -1,
    gate: str | None = None,
    implementation: str | None = None,
) -> None:
    """Add decay constant observations for ``qubit`` to ``analyze_result``.

    Args:
        qubit: The analyzed qubit.
        analyze_result: The AnalyzeResult object to receive the observations,
        decay_constants: List of decay constant arrays.
        decay_constant_stderrs: List of decay constant stderr arrays.
        mean_params: List of mean parameters.
        fits_params: List of fits parameters.
        mean_exponent: Before taking the mean, raise each value to this power, and then raise the mean to the inverse.
            Exponent 1 results in arithmetic mean, -1 in harmonic mean etc.
        gate: The name of the gate used in the experiment, if applicable. Defaults to None.
        implementation: The name of the gate implementation used in the experiment, if applicable. Defaults to None.

    """

    def make_qon(metric: str) -> QONMetric:
        """Build the appropriate QON."""
        if gate is not None and implementation is not None:
            return QONGateMetric(
                method=exp_name, gate=gate, implementation=implementation, locus_str=qubit, metric=metric
            )
        return QONSystemMetric(method=exp_name, locus_str=qubit, metric=metric)

    exp_name = analyze_result.run_result.run_definition.experiment_name

    for decay_const, decay_const_stddev, mean_param, fits_param in zip(
        decay_constants, decay_constant_stderrs, mean_params, fits_params
    ):
        first_dim_is_iteration = decay_const.dims and decay_const.dims[0] in {
            "iteration",
            analyze_result.settings.controllers.options.iterator.name,
        }
        if decay_const.dims == () or (len(decay_const.dims) == 1 and first_dim_is_iteration):
            rev_values = decay_const**mean_exponent
            rev_fit_errors = abs(mean_exponent) * rev_values / decay_const * decay_const_stddev
            decay_mean = rev_values.mean() ** (1 / mean_exponent)
            mean_uncertainty = (
                abs(1 / mean_exponent)
                * statistical_uncertainty(rev_values.values, np.atleast_1d(rev_fit_errors.values))
                / rev_values.mean()
                * rev_values.mean() ** (1 / mean_exponent)
            )

            analyze_result.add_observation_with_qon(
                qon=make_qon(mean_param.name),
                value=decay_mean.item(),
                unit=mean_param.unit,
                uncertainty=mean_uncertainty.item(),
                validation_rules=[RangeValidationRule(0, 1e-3)],
            )
            if fits_param and len(decay_const.dims) == 1 and first_dim_is_iteration:
                analyze_result.add_observation_with_qon(
                    qon=make_qon(fits_param.name),
                    value=np.atleast_1d(decay_const.values),
                    unit=fits_param.unit,
                    uncertainty=np.atleast_1d(decay_const_stddev.values),
                    validation_rules=[RangeValidationRule(0, 1e-3)],
                )


def iteration_sweep(settings: SettingNode, n_iterations: int) -> tuple[Sweep]:
    """Return a dummy sweep whose integer values go from 1 to `n_iterations`."""
    return (settings.controllers.options.iterator.sweep(list(range(1, n_iterations + 1))),)


class DecayExperimentOptions(ExperimentOptions):
    """Options shared by decay experiments."""

    pulse_sweep_points: int = 41
    """The delay parallel sweep point count."""
    readout_mode: str = "threshold"
    circuit_mode: str = "pulse_schedule"
    iterations: int = 1
    """Number of iterations of the same measurement, to gather statistics over a longer period of time."""
    max_delay: float = 100e-6
    """Maximum default delay in the sweep. Unit: s."""
    max_delay_for_component: dict[str, float] = Field(default_factory=dict)
    """Maximum delay for each component in the sweep. Unit: s."""
