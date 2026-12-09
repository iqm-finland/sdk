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

"""Parallel Randomized Benchmarking analysis based natively on IQM Pulse."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from functools import partial
import logging
from typing import Any

from exa.common.data import DataType, Parameter, SettingNode
from exa.common.errors import IQMError
from exa.common.qcm_data import ChipTopology
from exa.core.analyze_result import AnalyzeResult, PlotDefinition, generic_plot_definition, wrap_mpl_plot
from exa.core.experiment.utils import plot_with_circuit_index
from exa.core.experiment.utils.setting_utils import (
    get_default_implementation_name,
    get_gate_node_for_locus,
)
import exa.core.model_selection_fitter as msf
from exa.core.observation import RangeValidationRule
from exa.core.run_result import RunResult
from exa.core.util.dataset import annotate, apply_along_coordinate, multifit_along_coordinates
from exa.core.util.model_functions import get_exponential_interleaved_rb_fitter, get_exponential_rb_fitter
from iqm.pulse.builder import CircuitOperation
from iqm.pulse.circuit_operations import CircuitOperationList
from iqm.station_control.client.qon import QONGateMetric, locus_to_locus_str
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
from numpy.polynomial import polynomial
import xarray as xr

from .analyze_helper import (
    compute_fidelity,
    compute_interleaved_fidelities,
)
from .clifford_decomposition_1qb import Clifford1QbDecompositionOption
from .clifford_decomposition_2qb import CZBasicOption

logger = logging.getLogger(__name__)

NO_GATE = "ref"
"""Name of the reference Clifford trace, no interleaved gate. The analysis calculates interleaved fidelities by
comparing depolarization probabilities of interleaved traces to the depolarization probability of this."""

BIT_FLIP = Parameter("bit_flip", "Bit flip at the end of the sequence", "", DataType.BOOLEAN)
"""If True, performs a bit flip on all qubits at the end of the whole identity sequence."""

INTERLEAVED_SEQUENCE = Parameter("interleaved_sequence", "Interleaved gate or circuit", data_type=DataType.STRING)
"""Which gate/circuit is interleaved between the random Cliffords."""

INTERLEAVED_SEQUENCE_COUNT = Parameter(
    "interleaved_sequence_count", "Number of interleaved gates or circuits", data_type=DataType.INT
)
"""How many gates or circuits are interleaved."""

SEQUENCE_INDEX = Parameter("gate_sequence_index", "Sequence index")
"""Enumerates one of the random Clifford sequences."""

NUMBER_OF_CLIFFORDS = Parameter("number_of_cliffords", "Number of Cliffords")
"""How many different Clifford sequences are generated for a given sequence length."""

ROOT_SEED = Parameter("root_seed", "Root seed", "", data_type=DataType.INT)
"""Root seed used to generate seeds for all qubit pairs that need a unique random seed."""


def _deserialize_circuitoperation(**op_list) -> CircuitOperation:
    """Deserialize a circuit operation."""
    return CircuitOperation(**op_list)


def _get_clifford_string(group: tuple[str, ...], run_result: RunResult) -> str:
    """Construct the string describing the Clifford implementation for observation saving.

    Clifford implementation string consists of two parts:
    1. The single qubit gate decomposition. If one of the 4 defaults was used, its name will be part of the string.
    Otherwise, this part will be "custom", or another name set by the user.
    2. Name of the CZ circuit. Similarly, if one of the 2 defaults was used, its name will be part of the string.
    Otherwise, this part will be "custom", or another name set by the user.

    Args:
        group: Qubits on which the experiment was run. Only used to separate case of 1 qubit from 2+ qubits.
        run_result: Full run result, used to retrieve the options.

    Returns:
        Clifford string part of the observation DUT.

    """
    sqb_decomposition = run_result.run_definition.options["clifford_decomposition_name"]  # type: ignore[index]

    # temporary until old 1QB RB can be removed
    try:
        match Clifford1QbDecompositionOption[sqb_decomposition]:
            case 0:
                decomp_str = "xy"
            case 1:
                decomp_str = "xy_sx"
            case 2:
                decomp_str = "uz"
            case 3:
                decomp_str = "uz_sx"
            case _:
                raise NotImplementedError("Not implemented decomposition.")
    except KeyError:
        decomp_str = sqb_decomposition

    cz_circuit = run_result.run_definition.options["cz_circuit"]  # type: ignore[index]
    try:
        cz_circ_str = CZBasicOption[cz_circuit]
    except KeyError:
        cz_circ_str = cz_circuit

    clifford_impl = decomp_str
    if len(group) > 1:
        clifford_impl += "_" + cz_circ_str

    return clifford_impl


def add_ground_probability_two_state_counter(
    analyze_result: AnalyzeResult,
    qubit_count: int,
    basis_param: str,
    result_param: str,
    group: tuple[str, ...],
    data_color: xr.Dataset,
) -> tuple[xr.DataArray, xr.DataArray]:
    """Creates probability arrays for data collected with 2-state counter/threshold modes.

    If the RB data were collected using standard two-state classifier, this function produces the correct arrays to use
    to analyze gate fidelity in Randomized Benchmarking. It adds them to the dataset and returns the arrays.

    Returns:
        ground state probability: results of RB
        average ground state probability: results averaged over ``'gate_sequence_index``` sweep

    """
    locus_str = locus_to_locus_str(group)
    gg_probability = (
        1 - data_color[result_param] if qubit_count == 1 else data_color[result_param].sel({basis_param: 0})
    )
    g_string = "g" * qubit_count
    annotate(
        gg_probability,
        Parameter(
            f"{locus_str}_{g_string}_probability",
            f"{locus_str} {g_string.upper()} state probability",
        ),
    )
    average_gg_probability = gg_probability.mean(SEQUENCE_INDEX.name)
    annotate(
        average_gg_probability,
        Parameter(
            f"{locus_str}_average_{g_string}_probability",
            f"{locus_str} Average {g_string.upper()} state probability",
        ),
    )
    analyze_result.add_arrays(average_gg_probability, gg_probability)

    return gg_probability, average_gg_probability


def check_clifford_sweep_long_enough(
    analyze_result: AnalyzeResult,
    locus_str: str,
    average_ground_state_probability: xr.DataArray,
    circuit_index: int,
) -> bool:
    """Checks if the Clifford sweep is long enough to support exponential fit. If not returns False.

    In case of extra sweeps and not enough Cliffords, additionally creates a helper plot before returning. The analysis
    should return the AnalyzeResult immediately if this function returns False.
    """
    cliffords_in_sweep = len(average_ground_state_probability[NUMBER_OF_CLIFFORDS.name])
    if cliffords_in_sweep < 4:
        logger.warning("Fewer than 4 points in the sweep over number of Cliffords. Exponential fit not possible.")
        if len(average_ground_state_probability.dims) == 3:
            analyze_result.plots[locus_str + "_vs_extra_sweep"] = PlotDefinition(
                partial(plot_with_circuit_index, _plot_average_ground_probability_with_extra_sweep, circuit_index),
                {
                    "locus_str": locus_str,
                    "average_gg_probability_param": str(average_ground_state_probability.name),
                },
            )
        return False

    return True


def analyze_fidelity(  # noqa: PLR0913
    analyze_result: AnalyzeResult,
    qubit_count: int,
    group: tuple[str, ...],
    ground_state_probability: xr.DataArray,
    average_ground_state_probability: xr.DataArray,
    circuit_index: int,
    fidelity_guess: float = 0.98,
    offset_guess: float = 0.25,
    amplitude_guess: float = 0.75,
    fit_offsets_separately: bool = False,
    plot_logarithmic_xscale: bool = False,
) -> tuple[bool, tuple[xr.DataArray, ...] | None]:
    """Analyze just the fidelity of each sequence.

    Performs the exponential fit and adds all required arrays to the dataset. Adds a single plot per locus with fitted
    fidelities. Only adds an observation for Clifford fidelity.

    Returns:
        * Whether the dataset contains interleaved gates
        * Clifford fidelity, Clifford fidelity sttdev, interleaved fidelity, interleaved stddev

    """
    run_result = analyze_result.run_result
    dataset = run_result.dataset
    locus_str = locus_to_locus_str(group)

    # The interleaved sweep is always included and always contains the reference (NO_GATE). The analysis will proceed
    # as for interleaved RB if there are other sequences in this sweep.
    interleaved = len(dataset[INTERLEAVED_SEQUENCE.name]) > 1

    if not interleaved:
        # fit a single exponential decay
        fit, depolarization_probability, depolarization_probability_stddev = apply_along_coordinate(
            data_array=average_ground_state_probability.isel({INTERLEAVED_SEQUENCE.name: 0}, drop=True),
            coord=NUMBER_OF_CLIFFORDS.name,
            func=get_exponential_rb_fitter(fidelity_guess, offset_guess, amplitude_guess),
            returns=["depolarization_probability", "depolarization_probability_stddev"],
        )
        # in case of single qubit RB, the prx fidelity can be found from Clifford fidelity, if the Clifford
        # decomposition does not contain RZ operations.
        if qubit_count == 1:
            gates_per_clifford = run_result.run_definition.options["gates_per_clifford"][0]  # type: ignore[index]
            if rz_count := run_result.run_definition.options["gates_per_clifford"][1]:  # type: ignore[index]
                logger.warning(
                    "Used single qubit Clifford decomposition contains on average %.3f non-zero duration"
                    " virtual Z rotations, so the fidelity per gate might be inaccurate.",
                    rz_count,
                )
        else:
            gates_per_clifford = None
        fidelity_arrays = compute_fidelity(
            depolarization_probability,
            depolarization_probability_stddev,
            qubit_count=qubit_count,
            gates_per_clifford=gates_per_clifford,
        )
    else:
        # for interleaved operation, we fit all exponential decays at once, fixing the amplitude at zero gates
        # and optionally, the offset, to reduce the variance of the fitted fidelities.
        try:
            fit, depolarization_probability, depolarization_probability_stddev = multifit_along_coordinates(
                data_array=average_ground_state_probability,
                main_coord=NUMBER_OF_CLIFFORDS.name,
                supp_coord=INTERLEAVED_SEQUENCE.name,
                func=get_exponential_interleaved_rb_fitter(fidelity_guess, offset_guess, amplitude_guess),
                cloned_arguments=["depolarization_probability"] + fit_offsets_separately * ["offset"],
                returns=["depolarization_probability", "depolarization_probability_stddev"],
            )
        except RuntimeError:
            logger.warning("Fitter failed for qubit pair: %s", locus_str)
            if len(dataset[str(ground_state_probability.name)].dims) == 3:
                analyze_result.plots[locus_str] = PlotDefinition(
                    partial(plot_with_circuit_index, _plot_interleaved_rb_with_fit, circuit_index),
                    {
                        "locus_str": locus_str,
                        "gg_probability_param": str(ground_state_probability.name),
                        "average_gg_probability_param": str(average_ground_state_probability.name),
                        "fidelity_labels": [],
                        "plot_logarithmic_xscale": plot_logarithmic_xscale,
                    },
                )
            return interleaved, None

        # the counts are used to calculate roots, but for the general case, this may be incorrect
        # so the counts are set to 1. same helper can be used in more specific cases, so we don't want to modify it
        counts = dict.fromkeys(dataset[INTERLEAVED_SEQUENCE.name].values, 1)

        fidelity_arrays = compute_interleaved_fidelities(
            depolarization_probability,
            depolarization_probability_stddev,
            gate_dimension_name=INTERLEAVED_SEQUENCE.name,
            name_for_no_gate=NO_GATE,
            qubit_count=qubit_count,
            interleaved_gate_counts=counts,
        )

    array = annotate(
        depolarization_probability,
        Parameter("depolarization_probability", "Depolarization Probability"),
        prefix=locus_str,
    )
    analyze_result.add_arrays(array)
    array = annotate(
        depolarization_probability_stddev,
        Parameter("depolarization_probability_stddev", "STD of Depolarization Probability"),
        prefix=locus_str,
    )
    analyze_result.add_arrays(array)

    params = [
        Parameter("fidelity_per_clifford", "Fidelity per Clifford"),
        Parameter("fidelity_per_clifford_sttdev", "STD of Fidelity per Clifford"),
        Parameter("fidelity_per_gate", "Fidelity per gate"),
        Parameter("fidelity_per_gate_stddev", "STD of Fidelity per gate"),
    ]
    for array, param in zip(fidelity_arrays, params):
        array = annotate(array, param, prefix=locus_str)  # noqa: PLW2901
        analyze_result.add_arrays(array)

    if len(fidelity_arrays[0].dims) > 0:
        # if additional sweeps were added, we cannot save observations or create regular plots
        array_to_plot = fidelity_arrays[2] if len(fidelity_arrays) > 2 else fidelity_arrays[0]
        analyze_result.plots[locus_str] = generic_plot_definition(str(array_to_plot.name))

        return interleaved, fidelity_arrays

    analyze_result.add_arrays(fit)
    analyze_result.plots[locus_str] = PlotDefinition(
        partial(plot_with_circuit_index, _plot_interleaved_rb_with_fit, circuit_index),
        {
            "locus_str": locus_str,
            "gg_probability_param": str(ground_state_probability.name),
            "average_gg_probability_param": str(average_ground_state_probability.name),
            "fidelity_labels": [f"{locus_str}_" + param.name for param in params],
            "plot_logarithmic_xscale": plot_logarithmic_xscale,
        },
    )

    clifford_impl = _get_clifford_string(group, run_result)

    analyze_result.add_observation_with_qon(
        qon=QONGateMetric(
            method="rb", gate="clifford", implementation=clifford_impl, locus_str=locus_str, metric="fidelity"
        ),
        value=float(fidelity_arrays[0]),
        unit="",
        uncertainty=float(fidelity_arrays[1]),
        validation_rules=[RangeValidationRule(0, 1)],
    )
    if not interleaved and qubit_count == 1:
        # Save RB fidelity for single qubit gate (prx). This is a special case.
        implementation = get_default_implementation_name(group, analyze_result.settings, "prx")
        analyze_result.add_observation_with_qon(
            qon=QONGateMetric(
                method="rb", gate="prx", implementation=implementation, locus_str=locus_str, metric="fidelity"
            ),
            value=float(fidelity_arrays[2]),
            unit="",
            uncertainty=float(fidelity_arrays[3]),
            validation_rules=[RangeValidationRule(0, 1)],
        )

    return interleaved, fidelity_arrays


def _get_qualified_observation_name(
    circuit: Sequence[list[Any]],
    group: tuple[str, ...],
    settings: SettingNode,
    sequence: str,
    count: int,
    metric: str = "fidelity",
) -> QONGateMetric:
    """Create a qualified observation name for the given metric of a generic interleaved sequence.

    Args:
        circuit: Interleaved sequence, serialized.
        group: Tuple of qubits on which the RB experiment was run.
        settings: Setting tree for the experiment.
        sequence: Name of the interleaved sequence.
        count: Number of times the interleaved gate/sequence is repeated each time.
        metric: Metric to construct the qualified observation name for.

    Returns:
        Qualified observation name for the metric.

    """
    # repetition suffix
    suffixes: dict[str, str] = {}

    # Repetition suffix can be omitted when the count is 1 (the default).
    if count > 1:
        suffixes["n_interleaved_gates"] = str(count)
    elif count <= 0:
        raise ValueError("Count must be positive.")

    # try to figure out the implementation part of the observation string
    # in general this will be very difficult to do correctly for arbitrary composite interleaved sequences

    if len(circuit) == count:
        # the sequence is just a single gate
        op = _deserialize_circuitoperation(
            name=circuit[0][0], locus=circuit[0][1], args=circuit[0][2], implementation=circuit[0][3]
        )
        gate = op.name
        implementation = (
            get_default_implementation_name(group, settings, op.name)
            if op.implementation is None
            else op.implementation
        )

        # TODO for gates with arguments we need an instance suffix, for now, but it should be removed
        # once we have a proper serialization of the interleaved sequence (in which case the instance can be
        # determined from the args in the CircuitOperation).
        # The method here is not really extendable and is quite unsafe.
        def convert_angle_args(args: dict[str, Any]) -> dict[str, int]:
            """Convert radians to rounded full degrees."""
            return {key: int(np.round(180 / np.pi * value)) for key, value in args.items()}

        if op.name == "prx":
            suffixes["instance"] = "{angle}__{phase}".format(**convert_angle_args(op.args))
        elif op.name == "u":
            suffixes["instance"] = "{theta}__{phi}__{lam}".format(**convert_angle_args(op.args))
        elif op.name == "rz":
            suffixes["instance"] = "{angle}".format(**convert_angle_args(op.args))

        # gate locus
        n_rb = len(group)
        if n_rb == 1:
            # 1-qubit RB: gate locus is the one qubit used
            locus_str = locus_to_locus_str(group)
        elif n_rb == 2:
            # 2-qubit RB: Obtain the requested physical gate locus using ``group``
            locus = CircuitOperationList([op], num_qubits=len(group)).map_loci(list(group), make_circuit=False)[0].locus  # type: ignore[union-attr]
            if len(locus) == 2:
                # For symmetric gates, the locus order of the actually applied gate can
                # be a permutation of ``op.locus`` (so that we only need to provide cal data for one permutation).
                try:
                    node = get_gate_node_for_locus(group, settings, op.name, implementation=implementation)
                    locus_str = node.name.split(".")[3]
                except (ValueError, IQMError):
                    # gate not in settings - custom gate added by the user
                    # FIXME can be symmetric as well, we should perform the check by asking the
                    # GateImplementation which loci it can be applied on.
                    locus_str = locus_to_locus_str(group)
            elif locus == (group[0],):
                # one-qubit gate on the first qubit
                # NOTE this extends the meaning of the gate quality metric locus: if the locus has more
                # qubits than the gate arity, it means the metric actually describes gate \otimes I.
                locus_str = locus_to_locus_str(group)
            elif locus == (group[1],):
                # one-qubit gate on the second qubit
                locus_str = locus_to_locus_str(group[::-1])
            else:
                raise ValueError(f"Locus {locus} is not possible in 2-qubit RB.")
        else:
            raise ValueError("Can only handle one- and two-qubit RB at the moment.")
    else:
        # HACK: For sequences we use the reserved operation name "circuit". No actual operation may have this name.
        # The sequence name is stored in the implementation field.
        gate = "circuit"
        implementation = sequence
        # for sequences the locus order of the observation is always the same as the group order
        locus_str = locus_to_locus_str(group)

    return QONGateMetric(
        method="irb", gate=gate, implementation=implementation, locus_str=locus_str, metric=metric, suffixes=suffixes
    )


def _add_generic_interleaved_fidelities(
    analyze_result: AnalyzeResult,
    group: tuple[str, ...],
    fidelity_arrays: tuple[xr.DataArray, ...],
    settings: SettingNode,
) -> None:
    """Add interleaved fidelity observations for all sequences.

    Adds observations for interleaved sequence fidelities for all sequences using the sequence name,
    or the gate name if the sequence only consists of a single gate.

    Args:
        analyze_result: Full AnalyzeResult which will be modified.
        group: Tuple of qubits for which to add the observation
        fidelity_arrays: A tuple of xarrays containing Clifford fidelity, Clifford fidelity error, interleaved fidelity,
            interleaved fidelity error, in this order.
        settings: Setting tree for the experiment.

    Returns:
        Nothing, modifies the analyze_result.

    """
    interleaved_sequences = analyze_result.dataset[INTERLEAVED_SEQUENCE.name].values
    interleaved_counts = analyze_result.dataset[INTERLEAVED_SEQUENCE_COUNT.name].values
    for i, (sequence, count) in enumerate(zip(interleaved_sequences, interleaved_counts)):
        if sequence == NO_GATE:
            continue
        gate_fidelity = fidelity_arrays[2].isel({INTERLEAVED_SEQUENCE.name: i}).item()

        circuit = analyze_result.run_result.run_definition.options["interleaved_sequences"][f"{sequence}__{count}"]  # type: ignore[index]
        # circuit is empty -> this is another non-interleaved case, so we would just generate errors from noise
        if not circuit:
            continue

        qon_metric = _get_qualified_observation_name(circuit, group, settings, sequence, count)
        analyze_result.add_observation_with_qon(
            qon=qon_metric,
            value=gate_fidelity,
            unit="",
            uncertainty=fidelity_arrays[3].isel({INTERLEAVED_SEQUENCE.name: i}).item(),
            validation_rules=[RangeValidationRule(0, 1)],
        )


def construct_data_array_from_polyfit(
    polyfit_array: np.ndarray,
    sequence: str,
    parameter_name: str,
    quadratic_fit_coefficient_names: list[str],
    prefix: str,
) -> xr.DataArray:
    """Creates the data array for the polynomial fit coefficients (or uncertainties) to be added to the dataset.

    Prepends a NaN value in case of a linear fit to ensure that the dimensions match when adding the polynomial
    coefficients and uncertainties to the dataset. Annotates the data array using the given parameter_name and the
    name of the data array containing the interleaved gate fidelities.

    Args:
        polyfit_array: An array of values, either the polynomial fit coefficients or the uncertainties of
            the polynomial fit coefficients.
        sequence: The name of the interleaved sequence.
        parameter_name: The parameter name used for annotating the data array.
        quadratic_fit_coefficient_names: The names of the quadratic fit coefficients.
        prefix: The prefix to be added to the name of the data array.

    Returns:
        An xarray DataArray with the dimensions and coordinates reflecting the polynomial coefficients.

    """
    polyfit_da = xr.DataArray(
        np.concatenate(([np.nan] * (len(quadratic_fit_coefficient_names) - len(polyfit_array)), polyfit_array)),
        dims=["quadratic_fit_coefficients"],
        coords={"quadratic_fit_coefficients": quadratic_fit_coefficient_names},
    )
    annotate(
        polyfit_da,
        Parameter(f"{sequence}_polyfit_{parameter_name}", f"{sequence} Polyfit {parameter_name}"),
        prefix=prefix,
    )
    return polyfit_da


def polynomial_fit_to_iterative_irb(
    analyze_result: AnalyzeResult,
    interleaved_gate_fidelities: xr.DataArray,
    sequence: str,
) -> tuple[xr.Dataset, np.ndarray, np.ndarray]:
    """Fits a polynomial curve to the interleaved gate fidelities versus interleaved sequence count.

    Determines the better fit between a linear and quadratic polynomial model for the given data using the
    model-selection-fitter. If the quadratic polynomial coefficient is smaller than twice its uncertainty, a pure
    linear dependence is fitted instead.

    Args:
        analyze_result: The AnalyzeResult instance.
        interleaved_gate_fidelities: The data array containing the interleaved gate fidelities.
        sequence: The name of the interleaved sequence.

    Returns:
        The polynomial fit result, the best polynomial fit coefficients and the best covariance matrix.

    """
    fitter_options = {"max_nfev": 1500, "method": "least_sq", "nan_policy": "omit"}

    fitter = msf.Fitter()
    quadratic_model = msf.SecondOrderPolyModel(name="second-order-polynomial")
    quadratic_model.set_param_hint(name="a_1", max=0)
    quadratic_model.set_param_hint(name="a_2", max=0)
    fitter.add_model(quadratic_model)

    polyfit_result = fitter.fit(
        interleaved_gate_fidelities, x=INTERLEAVED_SEQUENCE_COUNT.name, fitter_options=fitter_options
    )

    quadratic_fit_coefficient = polyfit_result.best_model.values[()].params["a_2"]

    if (
        np.abs(quadratic_fit_coefficient.value) < 2 * quadratic_fit_coefficient.stderr
        or quadratic_fit_coefficient.value >= 0
    ):
        fitter = msf.Fitter()
        linear_model = msf.FirstOrderPolyModel(name="first-order-polynomial")
        linear_model.set_param_hint(name="a_1", max=0)
        fitter.add_model(linear_model)

        polyfit_result = fitter.fit(
            interleaved_gate_fidelities, x=INTERLEAVED_SEQUENCE_COUNT.name, fitter_options=fitter_options
        )

    prefix = str(interleaved_gate_fidelities.name)
    best_polyfit_result_array = annotate(
        polyfit_result.fit.isel(models=polyfit_result.best_model_index.data),
        Parameter(f"{sequence}_fit", f"{sequence} fit result"),
        prefix=prefix,
    )
    analyze_result.add_arrays(best_polyfit_result_array)

    polyfit_parameters = polyfit_result.best_model.values[()].params
    param_keys = list(polyfit_parameters.keys())
    polyfit_coeffs = np.array([polyfit_parameters[i].value for i in param_keys], dtype=float)
    polyfit_coeffs_stderr = np.array([polyfit_parameters[i].stderr for i in param_keys], dtype=float)
    polyfit_covar = polyfit_result.best_model.values[()].covar

    polyfit_coeffs_da = construct_data_array_from_polyfit(
        polyfit_coeffs, sequence, "coefficients", quadratic_model.param_names, prefix
    )
    polyfit_coeffs_stderr_da = construct_data_array_from_polyfit(
        polyfit_coeffs_stderr, sequence, "uncertainties", quadratic_model.param_names, prefix
    )

    analyze_result.add_arrays(polyfit_coeffs_da, polyfit_coeffs_stderr_da)

    return polyfit_result, polyfit_coeffs, polyfit_covar


def _analyze_sequence_fidelity_polyfit(
    analyze_result: AnalyzeResult,
    group: tuple[str, ...],
    fidelity_arrays: tuple[xr.DataArray, ...],
    sequence: str,
    circuit_index: int = 0,
    n_interleaved_gates_evaluation: int = 1,
) -> None:
    """Perform an additional polynomial fit for a specific interleaved sequence to extract its fidelity.

    For a given interleaved sequence, which appears in the sweeps at least 3 times, fit a quadratic or a linear model
    to the raw extracted interleaved fidelities to find the fidelity of adding one more gate to the circuit.
    Adds a plot showing a linear/quadratic model fitted to interleaved fidelities, and an observation with DUT field
    identical to the interleaved fidelities observations, but missing the ``n_interleaved`` suffix.

    Args:
        analyze_result: Full AnalyzeResult which will be modified.
        group: Tuple of qubits for which to add the observation
        fidelity_arrays: A tuple of xarrays containing Clifford fidelity, Clifford fidelity error, interleaved fidelity,
            interleaved fidelity error, in this order.
        sequence: Name of the interleaved sequence.
        circuit_index: int, selector for raw data in case needed
        n_interleaved_gates_evaluation: Number of interleaved gates at which the polynomial fit should be evaluated at.
            By default, set to one interleaved gate.

    """
    fidelity_data = fidelity_arrays[2]
    fidelity_stddev_data = fidelity_arrays[3]

    interleaved_fidelities = fidelity_data.where(analyze_result.dataset[INTERLEAVED_SEQUENCE.name] == sequence)
    interleaved_fidelities_stddev = fidelity_stddev_data.where(
        analyze_result.dataset[INTERLEAVED_SEQUENCE.name] == sequence
    )
    number_of_interleaved_gates = analyze_result.dataset[INTERLEAVED_SEQUENCE_COUNT.name].where(
        analyze_result.dataset[INTERLEAVED_SEQUENCE.name] == sequence
    )

    polyfit_result, polyfit_coeffs, polyfit_covar = polynomial_fit_to_iterative_irb(
        analyze_result, interleaved_fidelities, sequence
    )

    fitted_slope = float(
        polynomial.polyval(n_interleaved_gates_evaluation, polynomial.polyder(np.flip(polyfit_coeffs)))
    )

    if fitted_slope > 0:  # If slope is positive, then the result yields unphysical fidelities.
        single_gate_fidelity: float = 1  # Overwrite fidelity to be 1.
        single_gate_fidelity_stddev = 1  # Set uncertainty to 1.
    else:
        single_gate_fidelity = 1 + fitted_slope
        # Calculate stddev: For polynomial of 2nd order, the Jacobian = [df'/da_2, df'/da_1] = [2N, 1].
        # For polynomial of 1st order, the Jacobian = [1], meaning that the stddev is just the stddev of the slope.
        jacobian = np.array(
            [i * n_interleaved_gates_evaluation ** (i - 1) for i in range(len(polyfit_coeffs) - 1, 0, -1)]
        )
        single_gate_fidelity_stddev = np.sqrt(jacobian @ polyfit_covar[:-1, :-1] @ jacobian.T)

    not_nan_counts = number_of_interleaved_gates[~np.isnan(number_of_interleaved_gates)]
    count = int(not_nan_counts.values[0])

    circuit = analyze_result.run_result.run_definition.options["interleaved_sequences"][f"{sequence}__{count}"]  # type: ignore[index]
    # circuit is empty -> this is another non-interleaved case, so we would just generate errors from noise
    if not circuit:
        return

    qon_metric = _get_qualified_observation_name(
        circuit, group, analyze_result.settings, sequence, count, metric="fidelity_fit"
    )
    analyze_result.plots[qon_metric.locus_str + f"_{sequence}_polynomial_fit"] = PlotDefinition(
        partial(plot_with_circuit_index, plot_irb_with_polynomial_fit, circuit_index),
        {
            "locus_str": qon_metric.locus_str,
            "number_of_interleaved_gates": number_of_interleaved_gates,
            "interleaved_gate_fidelities": interleaved_fidelities,
            "interleaved_gate_fidelities_stddev": interleaved_fidelities_stddev,
            "polyfit_result": polyfit_result,
            "sequence": sequence,
        },
    )
    analyze_result.add_observation_with_qon(
        qon=qon_metric,
        value=single_gate_fidelity,
        unit="",
        uncertainty=single_gate_fidelity_stddev,
        validation_rules=[RangeValidationRule(0, 1)],
    )


def analyze_single_group(  # noqa: PLR0913
    group: tuple[str, ...],
    chip_topology: ChipTopology,
    run_result: RunResult,
    data_color: xr.Dataset,
    settings: SettingNode,
    circuit_index: int,
    fidelity_guess: float = 0.98,
    offset_guess: float = 0.25,
    amplitude_guess: float = 0.75,
    fit_offsets_separately: bool = False,
    plot_logarithmic_xscale: bool = False,
) -> AnalyzeResult:
    """Performs the RB analysis on a single pair of qubits.

    Extracts the probability of GG state for the pair from raw counter data. Averages it along the Clifford
    gate sequence index dimension, and then fits an exponential decay in number of Clifford gates.
    For a non-interleaved experiment, extracts the fidelity per Clifford from the fit.
    For an interleaved experiment, extracts an estimate for the interleaved gate/sequence fidelity,
    using the exponential fit and the fidelity per Clifford found for the non-interleaved data.

    The fidelity for a given sequence is estimated by fitting an exponential decay model
    :math:`P_e = A p^{N_{Cl}} + B` for the average excited state probability to the data where
    :math:`N_{Cl}` is the number of Clifford gates,
    for both the standard RB sequences and the sequences containing the interleaved gate/sequence.
    This gives us two estimates of the survival probability, :math:`p_{RB}` and :math:`p_{IRB}`,
    where the first corresponds to the standard RB sequence, and the second corresponds to the interleaved
    RB sequence. Importantly, the ratio :math:`p_{int} = p_{IRB}/p_{RB}` corresponds to the survival
    probability per one interleaved gate/sequence. Thus, we can estimate the average fidelity for the interleaved
    gate/sequence as :math:`F_{int} = p_{int} + (1-p_{int})/d`, where :math:`d = 4` is the dimension of the two-qubit
    Hilbert space. Note, that the IRB experiment can provide relatively good estimates for the fidelity
    of the interleaved gate/sequence as long as the infidelity of the interleaved gate is not substantially smaller
    (> factor of 10 difference) than the average infidelity of the Clifford gates.

    For more details, see, e.g., :cite:`Magesan_2012` or :cite:`Epstein_2014`.

    The analysis adds the data arrays ``fidelity_per_clifford`` for each qubit pair.
    In interleaved mode, also ``fidelity_per_gate`` is added.

    If no extra sweeps were performed, makes observations about ``fidelity_per_clifford`` and ``fidelity_per_gate``.

    .. note::

       To obtain accurate results with the exponential fit, sufficiently many Clifford gates need to be used
       in the IRB experiment so that the offset and the amplitude (and thus also the depolarization probability)
       can be determined accurately.

    Args:
        group: The parallelised component group. Should be ``(qubit, qubit)`` for ConnectedPairs, or
            ``(cz_qubit, computational_resonator, move_qubit)`` for star triplets.
        chip_topology: Chip topology information.
        run_result: The run result containing the full dataset and run data.
        data_color: dataset with selected raw data corresponding to the coupler being involved
        settings: settings used in the experiment
        circuit_index: int, selector for raw data in case needed
        fidelity_guess: estimate for the depolarization probability (=1-p above).
            The depolarization probability equals twice the average gate infidelity per Clifford.
        offset_guess: estimate of the offset (=B above)
        amplitude_guess: estimate of the amplitude (=A above)
        fit_offsets_separately: only matters for interleaved RB. If True, fits offset separately for each
            interleaved (or not) trace. By default, False, only one value is fitted.
        plot_logarithmic_xscale: Whether to plot the x-axis of the gg state probability versus number of cliffords in
            logarithmic scale.

    """
    analyze_result = AnalyzeResult(run_result=run_result)
    locus_str = locus_to_locus_str(group)
    if len(group) == 3:
        # special case for star
        # group == (cz_qubit, computational_resonator, move_qubit)
        basis_param = f"{locus_str}_multi_qubit_basis"
        result_param = f"{locus_str}_counter_readout"
        qubit_count = 2
    elif len(group) == 2:
        # For nearest-neighbor gates, the pair identifier prefix is the coupler. Otherwise, it is the locus_str.
        if chip_topology.are_nearest_neighbors(group):
            pair_identifier = chip_topology.get_coupler_for(*group)
        else:
            pair_identifier = locus_str
        basis_param = f"{pair_identifier}_multi_qubit_basis"
        result_param = f"{pair_identifier}_counter_readout"
        qubit_count = 2
    elif len(group) == 1:
        basis_param = ""
        result_param = f"{group[0]}_excited_state_probability"
        qubit_count = 1
    else:
        raise ValueError(f"Component group {group} should have 1, 2 or 3 elements.")

    ground_state_probability, average_ground_state_probability = add_ground_probability_two_state_counter(
        analyze_result,
        qubit_count,
        basis_param,
        result_param,
        group,
        data_color,
    )
    if not check_clifford_sweep_long_enough(analyze_result, locus_str, average_ground_state_probability, circuit_index):
        return analyze_result

    interleaved, fidelity_arrays = analyze_fidelity(
        analyze_result,
        qubit_count,
        group,
        ground_state_probability,
        average_ground_state_probability,
        circuit_index,
        fidelity_guess,
        offset_guess,
        amplitude_guess,
        fit_offsets_separately,
        plot_logarithmic_xscale,
    )

    if fidelity_arrays is None:  # fitter failed.
        return analyze_result

    if interleaved and len(fidelity_arrays[0].dims) == 0:
        _add_generic_interleaved_fidelities(
            analyze_result,
            group,
            fidelity_arrays,
            settings,
        )

    seq_counts = Counter(analyze_result.dataset[INTERLEAVED_SEQUENCE.name].values)
    for sequence, number in seq_counts.items():
        if number > 2:
            _analyze_sequence_fidelity_polyfit(
                analyze_result,
                group,
                fidelity_arrays,
                sequence,
                circuit_index=circuit_index,
            )

    return analyze_result


@wrap_mpl_plot
def _plot_interleaved_rb_with_fit(  # noqa: PLR0913
    run_result: RunResult,
    locus_str: str,
    gg_probability_param: str,
    average_gg_probability_param: str,
    fidelity_labels: list[str],
    quantity_label: str = "fidelity",
    print_all: bool = True,
    marker: str = "o",
    plot_logarithmic_xscale: bool = False,
) -> Figure:
    """Plot the exponential decay, fit, and raw data points overlayed on top of each other.

    Args:
        run_result: The run result containing the full dataset and run data.
        locus_str: str, name of the locus
        gg_probability_param: str, name of the variable containing the G...G probability
        average_gg_probability_param: str, name of the dimension containing average gg probability
        fidelity_labels: list[str], list of names of dimensions containing fidelity data
        marker: str, marker type to use

    Returns:
        object representing the plot

    """
    dataset = run_result.dataset

    regular_probabilities_array = dataset[gg_probability_param]
    full_average_array = dataset[average_gg_probability_param]
    if fidelity_labels:
        full_fit_array = dataset[average_gg_probability_param + "_fit"]

    interleaved_gates = dataset[INTERLEAVED_SEQUENCE.name].values
    interleaved_counts = dataset[INTERLEAVED_SEQUENCE_COUNT.name].values
    fig = plt.figure(figsize=(12, 10))
    for j, (gate, count) in enumerate(zip(interleaved_gates, interleaved_counts)):
        # for each interleaved sequence or gate, plot individual results from each random Clifford sequence, average
        # results and the fit. Add the information about Clifford fidelity to the NO_GATE label and the information
        # about the interleaved fidelity to other traces labels.
        gg_array = regular_probabilities_array.isel({INTERLEAVED_SEQUENCE.name: j})
        average_array = full_average_array.isel({INTERLEAVED_SEQUENCE.name: j})
        if fidelity_labels:
            fit_array = (
                full_fit_array.isel({INTERLEAVED_SEQUENCE.name: j})
                if INTERLEAVED_SEQUENCE.name in full_fit_array.dims
                else full_fit_array
            )
            data_label = _create_interleaved_rb_plot_label(
                dataset, fidelity_labels, fit_array.fit_parameters, gate, int(count), j, quantity_label, print_all
            )
            fit_array.plot(color=f"C{j}", label=data_label)  # type: ignore[call-arg]
        for i in range(int(run_result.run_definition.options["number_of_sequences"])):  # type: ignore[index]
            gg_array.isel({SEQUENCE_INDEX.name: i}).plot(marker=marker, color=f"C{j}", ms=4, alpha=0.3, linestyle="")  # type: ignore[call-arg]
        avg_arr_label = None if fidelity_labels else f"avg_gg_prob for {gate} n={count}"
        average_array.plot(marker=marker, color=f"C{j}", ms=10, alpha=1, linestyle="", label=avg_arr_label)  # type: ignore[call-arg]
    if plot_logarithmic_xscale:
        plt.xscale("log")
    plt.title(
        run_result.run_definition.experiment_label + " " + locus_str + " " + str(run_result.run_definition.run_id)
    )
    plt.legend()
    return fig


def _create_interleaved_rb_plot_label(
    dataset: xr.Dataset,
    fidelity_labels: list[str],
    fit_parameters: dict,
    gate: str,
    gate_count: int,
    gate_idx: int,
    quantity_label: str = "fidelity",
    print_all: bool = True,
) -> str:
    """Create a data label for the 2QB Randomized Benchmarking plot.

    Args:
        dataset: Dataset
        fidelity_labels: list[str], list of names of dimensions containing fidelity data
        fit_parameters: fit parameters attached to the fit DataArray
        gate: name of the gate
        gate_idx: index of the gate.
        quantity_label: what is the extracted quantity. Default fidelity, but could be leakage, error etc.
        print_all: If True, adds all fit parameters to the plot legend. If False, only the quantity label.

    Returns:
        str, the label to display next to data

    """
    dep_prob = fit_parameters[()]["depolarization_probability"]
    dep_prob_stddev = fit_parameters[()]["depolarization_probability_stddev"]
    amplitude = fit_parameters[()]["amplitude"]
    amplitude_stddev = fit_parameters[()]["amplitude_stddev"]
    offset = fit_parameters[()]["offset"]
    offset_stddev = fit_parameters[()]["offset_stddev"]

    # the fidelity is a high number, close to 1, so it needs many significant digits if it is high.
    # other potential quantities (leakage) are typically expressed as errors, close to 0, so scientific notation
    # is more appropriate
    if quantity_label == "fidelity":
        string_format = ".5f"
    else:
        string_format = ".2e"
        amplitude = 1 - amplitude

    # the analysis has an option to fit all the offsets as one number, or fit them separately
    # if there is only one number we display it only once
    one_offset = True
    if isinstance(offset, np.ndarray):
        offset = offset[gate_idx]
        offset_stddev = offset_stddev[gate_idx]
        one_offset = False
    if isinstance(dep_prob, np.ndarray):
        dep_prob = dep_prob[gate_idx]
        dep_prob_stddev = dep_prob_stddev[gate_idx]

    # show interleaved fidelity for any trace other than the reference, for which show Clifford fidelity
    if gate != NO_GATE:
        fidelity_label = (
            f"{quantity_label} of interleaved sequence: {dataset[fidelity_labels[2]].values[gate_idx]:{string_format}}"
            rf" $\pm$ {dataset[fidelity_labels[3]].values[gate_idx]:{string_format}}" + "\n"
        )
        amp_label = ""
        offset_label = "" if one_offset else rf"offset: {offset:.4f} $\pm$ {offset_stddev:.4f}" + "\n"
    else:
        fidelity_label = (
            f"{quantity_label} per Clifford: {dataset[fidelity_labels[0]].item():{string_format}}"
            rf" $\pm$ {dataset[fidelity_labels[1]].item():{string_format}}" + "\n"
        )
        # add a label in case of non-interleaved single qubit RB
        if len(fidelity_labels) > 2 and not dataset[fidelity_labels[2]].dims:
            fidelity_label += (
                f"{quantity_label} of gate: {dataset[fidelity_labels[2]].item():{string_format}}"
                rf" $\pm$ {dataset[fidelity_labels[3]].item():{string_format}}" + "\n"
            )
        amp_label = rf"amplitude at zero gates: {amplitude:.4f} $\pm$ {amplitude_stddev:.4f}" + "\n"
        offset_label = rf"offset: {offset:.4f} $\pm$ {offset_stddev:.4f}" + "\n"
    dep_prob_label = rf"depolarization_probability: {dep_prob:.2e} $\pm$ {dep_prob_stddev:.2e}" + "\n"
    data_label = (
        gate + f", {gate_count} time(s): \n" + fidelity_label + print_all * (dep_prob_label + amp_label + offset_label)
    )
    return data_label


@wrap_mpl_plot
def _plot_average_ground_probability_with_extra_sweep(
    run_result: RunResult,
    locus_str: str,
    average_gg_probability_param: str,
) -> Figure:
    """Plot the exponential decay, fit, and raw data points overlayed on top of each other.

    Args:
        run_result: The run result containing the full dataset and run data.
        locus_str: str, name of the locus
        average_gg_probability_param: str, name of the dimension containing average gg probability


    Returns:
        object representing the plot

    """
    dataset = run_result.dataset

    full_average_array = dataset[average_gg_probability_param]

    interleaved_gates = dataset[INTERLEAVED_SEQUENCE.name].values
    interleaved_counts = dataset[INTERLEAVED_SEQUENCE_COUNT.name].values
    clifford_counts = dataset[NUMBER_OF_CLIFFORDS.name].values
    fig = plt.figure(figsize=(8, 6))
    for j, (gate, count) in enumerate(zip(interleaved_gates, interleaved_counts)):
        for k in clifford_counts:
            average_array = full_average_array.isel({INTERLEAVED_SEQUENCE.name: j}).sel({NUMBER_OF_CLIFFORDS.name: k})
            data_label = f"{k} random Cliffords, " + gate + f", {count} time(s)"
            average_array.plot(marker="o", label=data_label)  # type: ignore[call-arg]

    plt.title(
        run_result.run_definition.experiment_label + " " + locus_str + " " + str(run_result.run_definition.run_id)
    )
    plt.legend()
    return fig


@wrap_mpl_plot
def plot_irb_with_polynomial_fit(
    run_result: RunResult,
    locus_str: str,
    number_of_interleaved_gates: xr.DataArray,
    interleaved_gate_fidelities: xr.DataArray,
    interleaved_gate_fidelities_stddev: xr.DataArray,
    polyfit_result: xr.Dataset,
    sequence: str,
    marker: str = "o",
) -> Figure:
    """Plot the interleaved gate fidelities versus the number of interleaved gates. Also plot the polynomial fit
    (either linear or quadratic).

    Args:
        run_result: The run result containing the full dataset and run data.
        locus_str: str, representing the names of all locus components
        number_of_interleaved_gates: Data array containing the number n of interleaved CZ gates
        interleaved_gate_fidelities: Data array containing the interleaved fidelities obtained from iRB
        interleaved_gate_fidelities_stddev: Data array containing the standard deviation of the interleaved
            fidelities obtained from iRB
        polyfit_result: Polynomial fit results.
        sequence: The name of the interleaved sequence.
        marker: str, marker type to use

    Returns:
        object representing the plot

    """
    fig = plt.figure(figsize=(8, 6))

    best_model = polyfit_result.models[polyfit_result.best_model_index.data].item()
    polyfit_parameters = polyfit_result.best_model.values[()].params
    polyfit_coeffs = [f"{polyfit_parameters[param].value:.4g}" for param in polyfit_parameters]

    polynomial_fit_label = best_model
    if len(polyfit_coeffs) == 2:
        polynomial_fit_label += f"\n{polyfit_coeffs[1]} + {polyfit_coeffs[0]}*n"
    elif len(polyfit_coeffs) == 3:
        polynomial_fit_label += f"\n{polyfit_coeffs[2]} + {polyfit_coeffs[1]}*n + {polyfit_coeffs[0]} * n**2"

    best_fit: xr.DataArray = polyfit_result["best_fit"].where(run_result.dataset[INTERLEAVED_SEQUENCE.name] == sequence)
    best_fit.plot(  # type: ignore[call-arg]
        x=INTERLEAVED_SEQUENCE_COUNT.name,
        label=polynomial_fit_label,
    )
    interleaved_fidelity_plot = interleaved_gate_fidelities.plot(  # type: ignore[call-arg]
        x=INTERLEAVED_SEQUENCE_COUNT.name, color="k", marker=marker, ms=8, alpha=1, linestyle=""
    )

    plt.errorbar(
        number_of_interleaved_gates,
        interleaved_gate_fidelities,
        interleaved_gate_fidelities_stddev,
        color=interleaved_fidelity_plot[0].get_color(),
        linestyle="",
    )
    plt.xlabel(number_of_interleaved_gates.attrs["parameter"].label)
    plt.ylabel(locus_str + " " + sequence + " Fidelity per sequence")
    plt.legend()
    plt.title(
        run_result.run_definition.experiment_label
        + " "
        + locus_str
        + " "
        + sequence
        + " "
        + str(run_result.run_definition.run_id)
    )
    return fig
