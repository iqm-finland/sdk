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

"""Post process EXA results."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from pandas import MultiIndex
from scipy.stats import beta
import sinter
import stim
import xarray as xr

from exa.common.data import DataType, Parameter
from exa.common.qcm_data import ChipTopology
from exa.core import AnalyzeResult
from exa.core.experiment.utils.parallel_utils import get_data_color
from exa.core.readout_helpers import resolve_target_name_for_f_state
from iqm.cpc.compiler._utils.stages import RAGGED_DATA_INDEX
from iqm.cpc.compiler.post_process import TRIGGER_INDEX
from iqm.cpc.core.dataset import annotate
from iqm.cpc.core.run_result import RunResult
from iqm.qecs.decoders import Decoder
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.calibration import get_run_noise_model
from iqm.qecs.experiments.analysis_helpers.detectors import get_detector_index_to_qubit_time_map
from iqm.qecs.experiments.analysis_helpers.fitting import fit_leakage_probability
from iqm.qecs.experiments.analysis_helpers.noisy_circuit import get_noisy_circuit
from iqm.qecs.utils.layout import get_physical_locus_from_stim_coords

MEASUREMENTS = Parameter("measurements", "Measurements", data_type=DataType.BOOLEAN)
DETECTION_EVENTS = Parameter("detection_events", "Detection Events", data_type=DataType.BOOLEAN)
OBSERVABLE_FLIPS = Parameter("observable_flips", "Observable Flips", data_type=DataType.BOOLEAN)
LOGICAL_ERRORS = Parameter("logical_errors", "Logical Errors", data_type=DataType.BOOLEAN)
LEAKED_SHOTS = Parameter("leaked_shots", "Leaked Shots", data_type=DataType.BOOLEAN)
"""Whether any qubit read the F state in a shot, on the index of :data:`LOGICAL_ERRORS`, from post-selection."""
POST_SELECTION_TAG = ":post_selected=leakage"
"""Suffix of the observation names of an analysis that post-selected on leakage."""
DETECTION_PROBABILITY = Parameter("detection_probability", "Detection Probability")
LOGICAL_ERROR_PROBABILITY = Parameter("logical_error_probability", "Logical Error Probability")
OBSERVABLE_INDEX = Parameter("observable_index", "Index of logical observable", data_type=DataType.INT)
RAGGED_DETECTION_INDEX = Parameter("ragged_detection_index", "Detection Index", data_type=DataType.INT)
RAGGED_OBSERVABLE_INDEX = Parameter("ragged_observable_index", "Observable Index", data_type=DataType.INT)


def get_detector_qubits(circuit: stim.Circuit, group: Sequence[str]) -> list[str]:
    """Extract the physical qubit names that act as detectors in a stim circuit.

    Args:
        circuit: Stim circuit containing ``QUBIT_COORDS`` and ``DETECTOR`` instructions.
        group: Physical qubits, where ``group[i]`` is the physical name of stim qubit index ``i``.

    Returns:
        Sorted list of unique physical qubit names that are detectors.

    """
    qubit_labels = get_detector_index_to_qubit_time_map(circuit).get_level_values("qubit")
    return sorted({group[int(q)] for q in qubit_labels if q.isdigit()})


def flatten_dict(spot_dict: dict[str, Any]) -> dict[str, Any]:
    """Flatten the full spot dict, keeping each setting's full dotted path as its key."""
    flat_dict: dict[str, Any] = {}
    for key, value in spot_dict.items():
        if isinstance(value, dict):
            new_flat_dict = flatten_dict(value)
            for new_key, new_value in new_flat_dict.items():
                flat_dict[f"{key}.{new_key}"] = new_value
        else:
            flat_dict[key] = value
    return flat_dict


def flatten_and_convert_stages_settings(spot_dict: dict[str, Any]) -> dict[str, Any]:
    """Clean the dict for stages settings."""
    flat_dict = flatten_dict(spot_dict)
    clean_dict: dict[str, Any] = {}
    for key, value in flat_dict.items():
        new_key = key.split(".")[-1] if "stages" in key else key
        clean_dict[new_key] = value
    return clean_dict


def _drop_scalar_coords(da: xr.DataArray) -> xr.DataArray:
    """Drop scalar coords"""
    return da.drop_vars([c for c in da.coords if da.coords[c].dims == ()])


def ragged_sel(dataset: xr.Dataset, sel_dict: dict) -> xr.Dataset:
    """More powerful ``xarray.Dataset.sel``, which affects ragged qubit MultiIndex arrays.

    Necessary as QEC experiments almost always sweep the number of measurements per ancilla qubit.

    Args:
        dataset: Full dataset.
        sel_dict: Mapping from sweep names to values of that parameter at the sweep spot requested.

    Returns:
        Dataset for the specific sweep spot.

    """
    labels = [
        str(dim).replace(f"_{RAGGED_DATA_INDEX.name}", "") for dim in dataset.dims if RAGGED_DATA_INDEX.name in str(dim)
    ]
    spot_sel_dict = {}
    for key, value in sel_dict.items():
        if key in dataset.dims:
            spot_sel_dict[key] = value
        for label in labels:
            if (lab_key := f"{label}::{key}") in dataset.coords:
                spot_sel_dict[lab_key] = value

    return dataset.sel(spot_sel_dict, drop=True)


def get_locus_prefix(group: Sequence[str], run_result: RunResult) -> str:
    """Compute the locus-string prefix identifying ``group`` within ``run_result``.

    Args:
        group: Physical qubits.
        run_result: Full run result.

    Returns:
        Locus-string prefix used to key group-specific arrays and plots in an analyze result.

    """
    noiseless_circuit = stim.Circuit(run_result.run_definition.additional_run_properties["noiseless_circuit"]["0"])
    return get_physical_locus_from_stim_coords(tuple(group), noiseless_circuit)


def drop_stale_decoder_arrays(dataset: xr.Dataset, decoder_names: Sequence[str]) -> None:
    """Remove the arrays of an earlier analysis with other decoders from ``dataset``, in place.

    Analysis results are stored in the dataset of the run, which every analysis of the run shares, and
    :meth:`xarray.Dataset.update` aligns new arrays to an existing ``"decoder"`` coordinate instead of replacing it.
    Nothing is removed if the coordinate already matches ``decoder_names``, so groups analyzed in the same call keep
    each other's results.

    Args:
        dataset: Dataset of the run, mutated in place.
        decoder_names: Names of the decoders of the current analysis.

    """
    if "decoder" not in dataset.coords or dataset["decoder"].values.tolist() == list(decoder_names):
        return
    for name in [name for name, variable in dataset.variables.items() if "decoder" in variable.dims]:
        del dataset[name]


def add_detections_and_logical_errors(
    group: tuple[str, ...],
    run_result: RunResult,
    data_color: xr.Dataset,
    decoders: dict[str, Decoder],
    prefix: str,
    analyze_result: AnalyzeResult,
    noise_model: NoiseModel,
    post_select_leakage: bool = False,
) -> None:
    """Get detection events, observable flips, and logical errors over hard and soft sweeps.

    Add them to ``analyze_result``.

    First, handles the hard sweeps, selecting the right Stim Circuit per sweep point. Often those change, for example
    when sweeping the number of rounds (circuit sweep).

    Then, for each hard sweep spot, calculates the detection events and observable flips using the Stim
    measurement to detection events converter. Next, decodes the circuit using the Stim detector error model and
    each of the provided ``Decoder`` instances.

    Finally, aggregates all the data in fresh MultiIndices. The observable flips and logical error arrays share the
    index, as they are always the same shape (logical errors have an additional ``"decoder"`` dimension).
    Detection events, observable flips, and detection event fraction are added to ``analyze_result`` unconditionally;
    logical errors are added only if ``decoders`` is non-empty.

    With ``post_select_leakage``, a shot in which any qubit read the F state is left out of the detection
    event fraction, and the :data:`LEAKED_SHOTS` mask is added for :func:`add_logical_error_probability` and the
    detection plots to leave it out too. The per-shot arrays keep every shot.

    Args:
        group: Physical qubits.
        run_result: Full run result.
        data_color: Dataset with data corresponding only to the group selected.
        decoders: Mapping from display name to ``Decoder`` instance.  The keys are used
            as coordinate values along the ``"decoder"`` dimension.
        prefix: Locus-string prefix identifying ``group``, as returned by :func:`get_locus_prefix`.
        analyze_result: Analyze result to add the computed arrays to, mutated in place.
        noise_model: Noise of the circuits, see :func:`.get_noisy_circuit`.
        post_select_leakage: Whether to post-select on leakage, which needs the ``{qubit}_state`` F-state readout
            of every measured qubit in ``data_color``, see :func:`add_f_states`.

    Raises:
        ValueError: If ``post_select_leakage`` is set but ``data_color`` lacks the F-state readout of a measured
            qubit.

    """
    if post_select_leakage:
        missing = [q for q in group if f"{q}_state_single_shot" in data_color and f"{q}_state" not in data_color]
        if missing:
            raise ValueError(
                f"Leakage post-selection needs the F-state readout of {missing}, from a run with detect_leakage."
            )
    drop_stale_decoder_arrays(analyze_result.dataset, list(decoders))
    sweep_spots = run_result.run_definition.additional_run_properties["sweep_spot_dict"]
    sweep_spots_flat = {key: flatten_and_convert_stages_settings(spot_dict) for key, spot_dict in sweep_spots.items()}
    hard_sweeps = sweep_spots_flat["0"]

    detection_array: list[xr.DataArray] = []
    observable_flip_array: list[xr.DataArray] = []
    logical_error_array: list[xr.DataArray] = []
    probability_array: list[xr.DataArray] = []
    leaked_per_observable: list[xr.DataArray] = []
    detector_index_array: list[int] = []
    observable_index_array: list[int] = []
    other_arrays_detections: dict[str, list[Any]] = {name: [] for name in hard_sweeps}
    other_arrays_observable: dict[str, list[Any]] = {name: [] for name in hard_sweeps}

    for key, mapping in sweep_spots_flat.items():
        circuit = get_noisy_circuit(run_result.run_definition, key, group, noise_model)
        selected_data = ragged_sel(data_color, mapping)
        measurements = get_measurement_array(group, circuit, selected_data).astype(bool)
        detection_events, observable_flips, logical_errors = get_detections_and_logical_errors(
            measurements, circuit, decoders
        )

        num_detectors = len(detection_events.detector_index)
        num_observables = len(logical_errors.observable_index)
        kept_detections = detection_events
        if post_select_leakage:
            states = get_measurement_array(group, circuit, selected_data, readout="state")
            leaked = (states == 2).any("measurement_index")
            leaked_per_observable.extend([leaked] * num_observables)
            kept_detections = detection_events.where(~leaked)
        spot_probability = kept_detections.mean("repetitions")

        detector_index_array.extend(list(np.arange(num_detectors)))
        observable_index_array.extend(list(np.arange(num_observables)))
        for sweep_name in hard_sweeps:
            other_arrays_detections[sweep_name].extend([mapping[sweep_name]] * num_detectors)
            other_arrays_observable[sweep_name].extend([mapping[sweep_name]] * num_observables)
        detection_array.extend([detection_events.isel(detector_index=i, drop=True) for i in range(num_detectors)])
        probability_array.extend([spot_probability.isel(detector_index=i, drop=True) for i in range(num_detectors)])
        observable_flip_array.extend(
            [observable_flips.isel(observable_index=i, drop=True) for i in range(num_observables)]
        )
        logical_error_array.extend([logical_errors.isel(observable_index=i, drop=True) for i in range(num_observables)])

    ragged_detector_index = MultiIndex.from_arrays(
        [detector_index_array] + [other_arrays_detections[name] for name in hard_sweeps],
        names=["detector_index"] + ["detector_" + name for name in hard_sweeps],
    )
    ragged_observable_index = MultiIndex.from_arrays(
        [observable_index_array] + [other_arrays_observable[name] for name in hard_sweeps],
        names=["observable_index"] + ["observable_" + name for name in hard_sweeps],
    )

    def per_detector(arrays: list[xr.DataArray]) -> xr.DataArray:
        """Concatenate one array per detector of every sweep spot along the ragged detector index."""
        return (
            xr.concat(arrays, dim=ragged_detector_index)
            .assign_coords({"concat_dim": ("concat_dim", ragged_detector_index)})
            .rename(concat_dim="ragged_detector_index")
        )

    def per_observable(arrays: list[xr.DataArray]) -> xr.DataArray:
        """Concatenate one array per observable of every sweep spot along the ragged observable index."""
        return (
            xr.concat(arrays, dim=ragged_observable_index)
            .assign_coords({"concat_dim": ("concat_dim", ragged_observable_index)})
            .rename(concat_dim="ragged_observable_index")
        )

    if decoders:
        errors = annotate(per_observable(logical_error_array), LOGICAL_ERRORS, prefix=prefix)
        analyze_result.add_arrays(errors)

    detections = annotate(per_detector(detection_array), DETECTION_EVENTS, prefix=prefix)
    observables = annotate(per_observable(observable_flip_array).squeeze(), OBSERVABLE_FLIPS, prefix=prefix)
    leaked_name = f"{prefix}_{LEAKED_SHOTS.name}"
    if post_select_leakage:
        analyze_result.add_arrays(annotate(per_observable(leaked_per_observable), LEAKED_SHOTS, prefix=prefix))
    elif leaked_name in analyze_result.dataset:
        # an earlier analysis of the run post-selected; its mask must not apply to this one
        del analyze_result.dataset[leaked_name]
    detection_probability = annotate(per_detector(probability_array), DETECTION_PROBABILITY, prefix=prefix)
    analyze_result.add_arrays(detections, observables, detection_probability)


def logical_error_probability_stats(
    errors: xr.DataArray, confidence: float
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Logical error probability and its confidence-interval half-widths, from a logical-errors array.

    The confidence interval comes from the posterior Beta(a+1, b+1), obtained by starting from the uniform
    prior, equal to Beta(1,1), and adding a logical errors and b logical non-errors.

    Args:
        errors: Logical-errors array, with a ``"repetitions"`` dimension to average over. Either boolean, or
            float with ``nan`` for a shot that was discarded (e.g. by post-selection) and does not count.
        confidence: Size of the confidence interval for the posterior distribution for the logical error
            probability given the data.

    Returns:
        Logical error probability, and the (generally asymmetric) lower and upper confidence-interval
        half-widths, with the same non-``"repetitions"`` dimensions as ``errors``.

    """
    logical_error_probability = errors.mean("repetitions")

    num_errors = errors.sum("repetitions")
    num_non_errors = errors.count("repetitions") - num_errors
    low_est, high_est = beta.interval(confidence, num_errors.values + 1, num_non_errors.values + 1)

    le_low = xr.DataArray((logical_error_probability - low_est).clip(min=0))
    le_high = xr.DataArray((high_est - logical_error_probability).clip(min=0))

    return logical_error_probability, le_low, le_high


def add_leakage_fit(
    analyze_result: AnalyzeResult, leakage: xr.DataArray, cycles: xr.DataArray, prefix: str
) -> tuple[xr.DataArray, xr.DataArray]:
    """Fit the leakage probability over cycles with :func:`.fit_leakage_probability` and add the fit to the result.

    Adds the initial leakage rate, the leakage saturation, their standard errors and the fitted curve, each prefixed
    with ``prefix``. The fitted curve runs along the dimension of ``cycles``.

    Args:
        analyze_result: Analyze result to add the fit arrays to, mutated in place.
        leakage: Leakage probability, running over the cycles along the dimension of ``cycles``.
        cycles: Cycle number of each leakage probability, along a single dimension.
        prefix: Prefix of the names of the added arrays.

    Returns:
        The initial leakage rate and the leakage saturation.

    """
    cycle_dim = cycles.dims[0]
    leakage_array = xr.apply_ufunc(
        fit_leakage_probability,
        leakage,
        cycles,
        input_core_dims=[[cycle_dim], [cycle_dim]],
        output_core_dims=[[], [], [], [], [], [], [], [], [cycle_dim]],
        vectorize=True,
    )

    initial_leakage_rate = annotate(leakage_array[6], "initial_leakage_rate", prefix=prefix)
    leakage_saturation = annotate(leakage_array[0], "leakage_saturation", prefix=prefix)
    initial_leakage_rate_stderr = annotate(leakage_array[7], "initial_leakage_rate_stderr", prefix=prefix)
    leakage_saturation_stderr = annotate(leakage_array[1], "leakage_saturation_stderr", prefix=prefix)
    leakage_fit = annotate(leakage_array[8], "leakage_probability_fit", prefix=prefix)
    analyze_result.add_arrays(
        initial_leakage_rate, initial_leakage_rate_stderr, leakage_saturation, leakage_saturation_stderr, leakage_fit
    )
    return initial_leakage_rate, leakage_saturation


def add_logical_error_probability(analyze_result: AnalyzeResult, prefix: str, confidence: float) -> None:
    """Add logical error probability and its confidence interval to ``analyze_result``.

    Reads the ``LOGICAL_ERRORS`` array back from ``analyze_result``'s dataset, so it must already have been
    added there (e.g. via :func:`add_detections_and_logical_errors`), and mutates ``analyze_result`` in place.
    Does nothing if it is missing, which happens when decoding was skipped. Leaves out the shots of
    :data:`LEAKED_SHOTS`, if the analysis post-selected on leakage.

    Args:
        analyze_result: Analyze result whose dataset may already contain the ``LOGICAL_ERRORS`` array for
            ``prefix``.
        prefix: Locus-string prefix used to annotate the arrays.
        confidence: Size of the confidence interval for the posterior distribution for the logical error
            probability given the data, used to calculate low and high error bars.

    """
    errors_name = f"{prefix}_{LOGICAL_ERRORS.name}"
    if errors_name not in analyze_result.dataset:
        return

    errors = analyze_result.dataset[errors_name]
    leaked = analyze_result.dataset.get(f"{prefix}_{LEAKED_SHOTS.name}")
    if leaked is not None:
        errors = errors.where(~leaked)
    probability, le_low, le_high = logical_error_probability_stats(errors, confidence)
    logical_error_probability = annotate(probability, LOGICAL_ERROR_PROBABILITY, prefix=prefix)

    le_interval: xr.DataArray = xr.concat(
        [le_low, le_high], xr.DataArray(["low", "high"], name="interval", dims=("interval",))
    )
    annotate(le_interval, LOGICAL_ERROR_PROBABILITY.name + "_interval", prefix=prefix)

    analyze_result.add_arrays(logical_error_probability, le_interval)


def get_measurement_array(
    group: Sequence[str],
    circuit: stim.Circuit,
    selected_data: xr.Dataset,
    readout: str = "state_single_shot",
) -> xr.DataArray:
    """For given physical components and Stim circuit, make measurement data in Stim format.

    Args:
        group: Physical qubits.
        circuit: Selected Stim Circuit.
        selected_data: Dataset with data corresponding only to the group and sweep spot selected.
        readout: Readout variable of each qubit to read, ``{qubit}_{readout}``: ``"state_single_shot"`` for the
            0/1 outcomes, or ``"state"`` for the 0/1/2 outcomes of the three-state classifier.

    Returns:
        The readout values for this sweep spot as stored, in the measurement order of ``circuit``.

    """
    measurements = []
    qb_measurement_index: dict[str, int] = defaultdict(int)

    for inst in circuit:
        if inst.name in ("M", "MR"):
            qubits = [group[target.qubit_value] for target in inst.targets_copy()]
            for qubit in qubits:
                # the index dimensions will be different based on whether there has been an isel executed on this
                # array before. This depends on whether there has been an extra sweep or not.
                # With no extra sweep, trigger index works with sel instead of isel, but with extra sweep, sel
                # is not good because after selecting a slice, the trigger index often does not start from 0.
                # TODO Make the actual dimension more predictable.
                single_qubit_data = _drop_scalar_coords(selected_data[f"{qubit}_{readout}"])
                ragged_index_dim = f"{qubit}_{RAGGED_DATA_INDEX.name}"
                trigger_dim = f"{qubit}::{TRIGGER_INDEX.name}"
                surviving_dim = ragged_index_dim if ragged_index_dim in single_qubit_data.dims else trigger_dim

                result_array = single_qubit_data.isel({surviving_dim: qb_measurement_index[qubit]}, drop=True)

                measurements.append(result_array)
                qb_measurement_index[qubit] += 1

    meas_index = xr.DataArray(np.arange(len(measurements)), name="measurement_index", dims=("measurement_index",))

    return xr.concat(measurements, meas_index)


def compile_decoders(circuit: stim.Circuit, decoders: Iterable[Decoder]) -> list[sinter.CompiledDecoder]:
    """Compile each decoder for the detector error model of ``circuit``.

    Args:
        circuit: Noisy Stim circuit defining the detectors and observables.
        decoders: Decoders to compile.

    Returns:
        Compiled decoders, in the order of ``decoders``.

    """
    dem = circuit.detector_error_model(decompose_errors=True)
    return [decoder.compile_decoder_for_dem(dem=dem) for decoder in decoders]


def get_detections_and_observables(
    measurements: np.ndarray,
    converter: stim.CompiledMeasurementsToDetectionEventsConverter,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert measurements to detection events and observable flips.

    Args:
        measurements: Boolean measurements of the shape ``(shots, num_measurements)``, in the measurement order of the
            circuit of ``converter``.
        converter: Measurements to detection events converter of the circuit.

    Returns:
        Detection events of the shape ``(shots, num_detectors)`` and observable flips of the shape
        ``(shots, num_observables)``.

    """
    detections, observables = converter.convert(measurements=measurements, separate_observables=True)
    return detections, np.atleast_2d(observables)


def decode(
    detections: np.ndarray,
    observables: np.ndarray,
    *,
    compiled_decoders: Sequence[sinter.CompiledDecoder],
) -> np.ndarray:
    """Decode detection events and compare the predictions with the observable flips.

    Args:
        detections: Boolean detection events of the shape ``(shots, num_detectors)``.
        observables: Boolean observable flips of the shape ``(shots, num_observables)``.
        compiled_decoders: Decoders compiled for the detector error model of the circuit, see
            :func:`compile_decoders`.

    Returns:
        Logical errors of the shape ``(num_decoders, shots, num_observables)``.

    """
    det_packed = np.packbits(detections, axis=1, bitorder="little")
    num_obs = observables.shape[1]

    all_logical_errors: list[np.ndarray] = []
    for compiled in compiled_decoders:
        pred_packed = compiled.decode_shots_bit_packed(bit_packed_detection_event_data=det_packed)
        predictions = np.unpackbits(pred_packed, axis=1, bitorder="little")[:, :num_obs]
        all_logical_errors.append((observables ^ predictions).astype(bool))

    # Stack along a new leading decoder axis: shape (n_decoders, shots, n_obs).
    # With no decoders, this is a zero-length decoder axis instead of an empty stack.
    return np.stack(all_logical_errors, axis=0) if all_logical_errors else np.empty((0, *observables.shape), dtype=bool)


def get_detections_and_logical_errors(
    measurements: xr.DataArray,
    circuit: stim.Circuit,
    decoders: dict[str, Decoder],
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Find detections, observables and errors from measured data already in the Stim circuit's measurement order.

    Computes detection events and observable flips once from the measurement data,
    then decodes with each decoder in ``decoders``.  The returned logical-error array
    has an extra ``"decoder"`` dimension.

    Args:
        measurements: Measurement data in Stim format, ordered as by :func:`get_measurement_array`.
        circuit: Selected Stim Circuit.
        decoders: Mapping from display name to ``Decoder`` instance.

    Returns:
        Detection events, observable flip events, logical errors (with a ``"decoder"`` dimension) for this sweep spot.

    """
    detection_array, observable_array = xr.apply_ufunc(
        get_detections_and_observables,
        measurements,
        kwargs={"converter": circuit.compile_m2d_converter()},
        input_core_dims=[["repetitions", "measurement_index"]],
        output_core_dims=[
            ["repetitions", "detector_index"],
            ["repetitions", "observable_index"],
        ],
        vectorize=True,
    )

    logical_error_array = xr.apply_ufunc(
        decode,
        detection_array,
        observable_array,
        kwargs={"compiled_decoders": compile_decoders(circuit, decoders.values())},
        input_core_dims=[
            ["repetitions", "detector_index"],
            ["repetitions", "observable_index"],
        ],
        output_core_dims=[["decoder", "repetitions", "observable_index"]],
        vectorize=True,
    )

    decoder_names = list(decoders.keys())
    logical_error_array = logical_error_array.assign_coords(decoder=decoder_names)

    annotate(detection_array, DETECTION_EVENTS)
    annotate(observable_array, OBSERVABLE_FLIPS)
    annotate(logical_error_array, LOGICAL_ERRORS)
    return detection_array, observable_array, logical_error_array


def add_f_states(group: Sequence[str], run_result: RunResult) -> xr.Dataset:
    """Classify the readout of each qubit of ``group`` into 0, 1 or 2 (the F state), as ``{qubit}_state``.

    The classifier adds the states to the dataset of the run, after the data of the group's color was selected
    from it, so this selects that data again. Qubits classified by an earlier analysis are not classified again.

    Args:
        group: Physical qubits.
        run_result: Full run result, run with ``detect_leakage``.

    Returns:
        Dataset with data corresponding only to the group, now with the ``{qubit}_state`` arrays.

    """
    settings = run_result.run_definition.sweep_definition.settings
    for qubit in group:
        if f"{qubit}_state" not in run_result.dataset:
            resolve_target_name_for_f_state(run_result, settings, qubit, measure_gate_name="measure")
    component_groups = run_result.run_definition.additional_run_properties["components"]
    circuit_index = next(index for index, color in enumerate(component_groups) if tuple(group) in map(tuple, color))
    force_ragged_data = run_result.run_definition.options["force_ragged_data"]
    return get_data_color(run_result.dataset, circuit_index, len(component_groups), force_ragged_data)


def get_all_measurements_for_group(
    group: tuple[str, ...],
    run_result: RunResult,
    data_color: xr.Dataset,
    noise_model: NoiseModel,
) -> dict[str, list[tuple[str, dict, stim.Circuit, xr.DataArray]]]:
    """Get measurements over hard and soft sweeps.

    First, handles the hard sweeps, selecting the right Stim Circuit per sweep point. Often those change, for example
    when sweeping the number of rounds (circuit sweep).

    Then, for each hard sweep spot, builds the noisy circuit and the measurement array in its measurement order.

    Args:
        group: Physical qubits.
        run_result: Full run result.
        data_color: Dataset with data corresponding only to the group selected.
        noise_model: Noise of the circuits, see :func:`.get_noisy_circuit`.

    Returns:
        Mapping from the physical locus string of ``group`` to a list with one
        ``(sweep spot key, sweep spot mapping, noisy circuit, measurements)`` tuple per hard sweep spot.

    """
    sweep_spots = run_result.run_definition.additional_run_properties["sweep_spot_dict"]
    sweep_spots_flat = {key: flatten_and_convert_stages_settings(spot_dict) for key, spot_dict in sweep_spots.items()}
    noiseless_circuit = stim.Circuit(run_result.run_definition.additional_run_properties["noiseless_circuit"]["0"])
    locus_string = get_physical_locus_from_stim_coords(group, noiseless_circuit)

    all_measurements: list[tuple[str, dict, stim.Circuit, xr.DataArray]] = []

    for key, mapping in sweep_spots_flat.items():
        circuit = get_noisy_circuit(run_result.run_definition, key, group, noise_model)
        selected_data = ragged_sel(data_color, mapping)
        measurements = get_measurement_array(group, circuit, selected_data).astype(bool)
        annotate(measurements, MEASUREMENTS)
        all_measurements.append((key, mapping, circuit, measurements))

    return {locus_string: all_measurements}


def get_all_measurements(
    run_result: RunResult,
    chip_topology: ChipTopology | None,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
) -> dict[str, list[tuple[str, dict, stim.Circuit, xr.DataArray]]]:
    """Get a dictionary of all measurement results in Stim format.

    Args:
        run_result: Full run result.
        chip_topology: Topology of the chip, for the calibration of each group, see
            :meth:`.ErrorMetrics.from_run_definition`.
        error_metrics: Error metrics to build the noise model of the circuits from, applied to every group.
            Exclusive with ``noise_model``. If neither is given, the noise
            model is built from the calibration in the settings of the run, see :func:`.get_run_noise_model`.
        noise_model: Noise model of the circuits, applied to every group. Exclusive with ``error_metrics``.

    Returns:
        The measurements of each qubit group, see :func:`get_all_measurements_for_group`.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or either for a run recorded before
            the layer durations were stored.

    """
    all_measurements = {}
    dataset = run_result.dataset
    force_ragged_data = run_result.run_definition.options["force_ragged_data"]
    component_groups = run_result.run_definition.additional_run_properties["components"]

    for circuit_index, color in enumerate(component_groups):
        for group in color:
            data_color = get_data_color(dataset, circuit_index, len(component_groups), force_ragged_data)
            group_noise_model = get_run_noise_model(
                run_result.run_definition,
                group,
                chip_topology,
                error_metrics=error_metrics,
                noise_model=noise_model,
            )
            all_measurements.update(get_all_measurements_for_group(group, run_result, data_color, group_noise_model))

    return all_measurements
