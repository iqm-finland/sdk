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

"""Experiment for amplifying the destruction of quantum state during readout."""

from collections.abc import Callable, Sequence
from functools import partial
import logging
from secrets import randbits

from exa.common.data import Parameter, Setting, SettingNode, Sweep
from exa.common.qcm_data import ChipTopology
from exa.common.sweep import Sweeps
from exa.core import Experiment
from exa.core.analyze_result import AnalyzeResult, PlotDefinition, wrap_mpl_plot
from exa.core.experiment.utils import plot_with_circuit_index
from exa.core.experiment.utils.setting_utils import get_default_implementation_name
from exa.core.experiment_definitions import (
    ComponentGrouping,
    ExperimentOptions,
    ParallelGroup,
    ReadoutMode,
    ReadoutProgrammingMode,
)
import exa.core.model_selection_fitter as msf
from exa.core.observation import RangeValidationRule
from exa.core.readout_helpers import get_measure_gate_name
from exa.core.run_result import RunResult
from exa.core.util.dataset import FitResults, annotate, multifit_along_coordinates
from exa.core.util.model_functions import get_estimated_exponent
from iqm.cpc.core.observation.observation_parameters import MEASURE_GATE_NAME
from iqm.pulse.builder import ScheduleBuilder
from iqm.pulse.timebox import TimeBox
from iqm.station_control.client.qon import QONGateMetric
import lmfit
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import xarray as xr

from exa.public_experiments.randomized_benchmarking import ROOT_SEED
from exa.public_experiments.single_shot_readout import find_threshold, format_g_and_e_data

logger = logging.getLogger(__name__)

BIT_SEQUENCE = Parameter(
    "bit_sequence",
    "Bit sequence index",
)
"""Index of the used sequence of random bit flips. Used to regenerate them with random number generator."""

BITS = Parameter("bits", "Bits used")
"""Bit flips used in the experiment."""

CORRELATION_TYPE = Parameter("correlation_type", "Readout correlation type")
"""Type of correlation. 0 is global correlation, which correlates the readout bit wth is expected value from the start
of the measurement. 1 is local correlation, which correlates a readout bit with the previous readout bit."""

CORRELATION = Parameter("correlation", "Readout correlation")
"""Mean correlation values, averaged over bit sequence and repetitions."""


def get_bits(seed: int, bit_sequence: int, n_measures: int) -> np.ndarray:
    """Get random bits for circuit and analysis.

    The seed sequence for the random number generator is initialized using the `seed`, `n_measures` and the
    `bit_sequence` arguments. The `bit_sequence` argument is an integer and its two last bits in the binary
    representation are not used to generate the bit sequences. Instead, they are used to identify one of 4 possible
    options for the post-processing of the generated bits: 00 -> Keep the bits as they are generated. 01 -> Flip the
    first bit. 10 -> Flip all the bits. 11 -> Flip all the bits except for the first one.

    This guarantees that if the number of generated bit sequences is divisible by 4, the probability of there being a
    1 or 0 at any position is 1/2 (guaranteed by average of 00 + 10 and average of 01 + 11), and also the probability
    of the parity of all the bits until any position in the bit sequence being 1 or 0 is also 1/2 (guaranteed by
    average of 00 + 01 and average of 10 + 11). Both of these conditions are necessary for the experiment to work
    correctly, and they could appear randomly with enough purely random sequences, but guaranteeing it makes the
    experiment more robust.

    Args:
        seed: A global random seed used to regenerate the results.
        bit_sequence: Index of the resulting bit sequence.
        n_measures: Number of measurements in the circuit.

    Returns:
        Random bits of length ``n_measures``.

    """
    bit_sequence_seeding = bit_sequence // 4
    bit_sequence_type = bit_sequence % 4
    seed_seq = np.random.SeedSequence([seed, bit_sequence_seeding, n_measures])
    rng = np.random.default_rng(seed_seq)
    raw_bits = rng.integers(2, size=n_measures)
    match bit_sequence_type:
        case 0:
            bits = raw_bits
        case 1:
            bits = raw_bits
            bits[0] = bits[0] ^ 1
        case 2:
            bits = raw_bits ^ 1
        case _:  # 3 but mypy is dumb
            bits = raw_bits ^ 1
            bits[0] = bits[0] ^ 1
    return bits


def readout_repetition_circuit(
    components: ComponentGrouping,
    builder: ScheduleBuilder,
    root_seed: int,
    bit_sequence: int = 0,
    n_measures: int = 10,
    measure_gate_name: str = "measure",
) -> list[TimeBox]:
    """Make a circuit with many measurements and random pi pulses.

    For each qubit in ``components``, the circuit consists of ``n_measures`` blocks. Each block is either a pi pulse
    or nothing, followed by a default ``measure`` operation. The pi pulses occur or not based on the sequence of bits
    generated with :func:`get_bits`.

    Args:
        components: List of qubits.
        builder: ScheduleBuilder containing the calibration.
        root_seed: Global seed to generate the bit sequence.
        bit_sequence: Index of this sequence of random bits.
        n_measures: Number of measurements in the circuit.
        measure_gate_name: Name of the measurement gate used.

    Returns:
        List of a single full circuit.

    """
    bits = get_bits(root_seed, bit_sequence, n_measures)

    circuit: list[TimeBox | list[TimeBox]] = []
    x180 = TimeBox.composite([builder.prx((qubit,))(np.pi, 0) for qubit in components.flatten()])
    measure = builder.get_implementation(measure_gate_name, components.flatten())()

    for bit in bits:
        if int(bit):
            circuit += [x180]
        circuit += [measure]
    return [TimeBox.composite(circuit).set_alap()]


def get_single_qubit_sweeps(
    group: tuple[str, str],
    chip_topology: ChipTopology,
    settings: SettingNode,
    number_of_sequences: int,
) -> Sweeps:
    """Get sweeps for a single qubit.

    Returns a sweep over the index of the bit sequence.

    Args:
        group: The parallelisable component group containing a single qubit (not used).
        chip_topology: The chip topology (not used).
        settings: The settings tree (not used).
        number_of_sequences: Number of different bit sequences to use.

    Returns:
        The default sweeps

    """
    bit_sequence_sweep = Sweep(
        parameter=BIT_SEQUENCE, data=np.linspace(0, number_of_sequences - 1, number_of_sequences).astype(int)
    )

    return [bit_sequence_sweep]


def _get_bit_array(slot_name: str, n_measures: int, analyze_result: AnalyzeResult) -> xr.DataArray:
    """Calculate the bit array that was used to perform the experiment.

    Calls the function :func:`get_bits` repeateadly for each bit sequence used, using the seed attached to the
    experiment to regenerate the used bit sequences. If the seed setting was swept, bit sequences are different for
    each seed.

    Args:
        slot_name: Name of the parameter describing the number of the measurement and thus the position of the bit
        n_measures: Total number of measurements, and thus, bits.
        analyze_result: Full analyze result so far, containing dataset and settings

    Returns:
        The regenerated bits. Also added to the dataset.

    """
    dataset = analyze_result.dataset
    settings = analyze_result.settings

    if ROOT_SEED.name not in dataset:
        seed = settings.stages.circuit_generation.circuit.root_seed.value
        bit_array = dataset[slot_name] * 0 * dataset[BIT_SEQUENCE.name]

        for i, seq in enumerate(dataset[BIT_SEQUENCE.name].values):
            bit_array[:, i] = get_bits(seed, seq, n_measures)

    else:
        seed = dataset[ROOT_SEED.name]
        bit_array = dataset[slot_name] * 0 * dataset[BIT_SEQUENCE.name] * seed

        for j, spot_seed in enumerate(seed.values):
            for i, seq in enumerate(dataset[BIT_SEQUENCE.name].values):
                bit_array[:, i, j] = get_bits(spot_seed, seq, n_measures)

    annotate(bit_array, BITS)
    analyze_result.add_arrays(bit_array)
    return bit_array


def get_thresholding_fitter(
    classifier: str = "LDA",
) -> Callable[[np.ndarray, np.ndarray, np.ndarray, Sequence[str] | None], FitResults]:
    """Get a function compatible with :func:`.multifit_along_coordinates` which finds the threshold of readout data.

    Calculates the center, phase and threshold of 2d single shot readout data. Uses PCA or LDA classifier.

    Args:
        classifier: "PCA" or "LDA"

    Returns:
        Function compatible with :func:`.multifit_along_coordinates`.

    """

    def _get_center_and_threshold(repetitions, is_pi_pulse_on, data, cloned_arguments: Sequence[str] | None = None):  # noqa: ANN001, ANN202
        """Produce center, phase and threshold of 2d SSRO data.

        Args:
            repetitions: 1d array of indices of data. Values irrelevant
            is_pi_pulse_on: 1d array which should contain just False, True. True means the state was prepared to 1.
            data: 2d SSRO data. The first dimension should be 2.
            cloned_arguments: Need to be here for compatibility with :func:`.multifit_along_coordinates`, but passing
                anything other than None or empty list will break this function!

        Returns:
            Mapping of names of fitted values, "angle", "center_real", "center_imag" and "threshold" to their values,
                and then given SSRO data back as the second return (compatibility).

        """
        fake_array = xr.DataArray(
            data=data,
            coords={"repetitions": repetitions, "is_pi_pulse_on": is_pi_pulse_on},
            dims=["is_pi_pulse_on", "repetitions"],
        )
        data_g, data_e, (center, rot) = format_g_and_e_data(fake_array, classifier=classifier)
        threshold = find_threshold(data_g, data_e)
        if np.mean(data_g) > np.mean(data_e):
            rot = rot + np.pi
        return {
            "angle": rot,
            "center_real": np.real(center),
            "center_imag": np.imag(center),
            "threshold": threshold,
        }, data

    return _get_center_and_threshold


def threshold_repeated_single_shot_data(
    slot_name: str, single_shot_data: xr.DataArray, bit_array: xr.DataArray
) -> xr.DataArray:
    """Convert the single shot data to thresholded data by finding the threshold.

    Goes through the random bit sequences and separates them into those starting with nothing and starting with a pi
    pulse. Looks at the first readout, and groups the data according to what state was prepared before it. Performs
    the SSRO analysis on such selected data, finding the readout phase and threshold to use to classify all the other
    data. Parallelizes over extra sweep - each extra sweep point will have a different readout threshold and phase,
    making sure the readout classification is optimal.

    Args:
        slot_name: Name under which the measure number can be found.
        single_shot_data: Single shot readout data for the qubit.
        bit_array: Random bit sequences.

    Returns:
        Thresholded data - same dimensions as ``single_shot_data``, but only contains 1s and 0s.

    """
    first_bit = bit_array.sel({slot_name: 0}, drop=True)

    arrays = []
    totals = []
    for i in range(2):
        selected = (
            single_shot_data.sel({slot_name: 0}, drop=True)
            .where(first_bit == i)
            .dropna(BIT_SEQUENCE.name)
            .stack(reps=(BIT_SEQUENCE.name, "repetitions"))
            .reset_index("reps", drop=True)
        )
        total = selected["reps"].shape[0]
        reshaped = selected.assign_coords({"reps": np.arange(total)})
        arrays.append(reshaped)
        totals.append(total)

    min_total = min(*totals)
    arrays = [array.isel(reps=slice(0, min_total)) for array in arrays]
    is_pi_pulse_on = Parameter("is_pi_pulse_on").build_data_array(np.array([False, True]))
    ssro_data = xr.concat(arrays, is_pi_pulse_on)

    _, angle, center_real, center_imag, threshold = multifit_along_coordinates(  # type: ignore[call-overload]
        data_array=ssro_data,
        main_coord="reps",
        supp_coord="is_pi_pulse_on",
        func=get_thresholding_fitter(),
        returns=["angle", "center_real", "center_imag", "threshold"],
    )
    contrast = single_shot_data - (center_real + 1j * center_imag)
    contrast = contrast * np.exp(-1j * angle)
    thresholded = (contrast.real > threshold) * 1.0
    return thresholded


def global_correlation_response(slot: np.ndarray, infidelity: float, global_constant: float) -> np.ndarray:
    """A Markovian correlation model.

    This model is based on an assumption that the state of the qubit after repeated readouts can be described by
    a Markov process. Each readout operation has a chance of flipping the state to some other value.
    The global ``(corr == 0)`` correlation is the correlation between the total number of flips from the beginning of
    the experiment and the measured bit. The local ``(corr == 1)`` correlation is between the previous bit and the
    next bit, taking into account the presence (or lack thereof) a bit flip.

    The model predicts the global correlation contains only one exponential decay, with base ``1 - 2 * qnd error -
    leakage``, and the local only the exponential decay with base ``1 - leakage - seepage``. The leakage and seepage
    rates also influence the offset of the local correlation rate as it levels out.

    The other terms emerge from calculations of the expected values of each process.

    Args:
        slot: Index of measurement
        infidelity: Readout infidelity, and likely just overlap error
        global_constant: Transition matrix eigenvalue associated with global correlation.

    Returns:
        A decaying data array.

    """
    return (1 / 2 - infidelity) * (1 - global_constant) ** (slot + 1) + 1 / 2


def local_correlation_response_flat(slot: np.ndarray, sineater: float) -> np.ndarray:
    """Flat response.

    Args:
        slot: Index of measurement
        sineater: Value of the flat response

    Returns:
        Flat response.

    """
    return np.ones_like(slot) * sineater


def local_correlation_response_single(slot: np.ndarray, leakage: float, seepage: float, sineater: float) -> np.ndarray:
    """A Markovian correlation model.

    This model is based on an assumption that the state of the qubit after repeated readouts can be described by a
    Markov process. Each readout operation has a chance of flipping the state to some other value. The local
    correlation is between the previous bit and the next bit, taking into account the presence (or lack thereof) a
    bit flip.

    Assuming a single leakage state, the model predicts the local correlation to exponentially decay with base ``1 -
    leakage - seepage``. The leakage and seepage rates also influence the offset of the local correlation rate as it
    levels out.

    The population of the leakage state contributes to the local correlation with a factor 1/2, and the population of
    the computational subspace contributes with some constant close to 1, which we call ``sineater`` here, as it eats
    all the other sources of error, which include:
    - readout assignment errors P(1|g) and P(0|e)
    - probability of reading the leakage state as 0 or 1
    - in-subspace flip probabilities for both states
    This last factor is fitted and then thrown away, as no useful information can be extracted from it easily.

    Args:
        slot: Index of measurement
        leakage: Leakage rate of the readout
        seepage: Seepage rate of the readout
        sineater: Sineater free parameter containing all the other garbage.

    Returns:
        A decaying data array.

    """
    return (
        leakage / 2 + seepage * sineater + (sineater * leakage - leakage / 2) * (-leakage - seepage + 1) ** slot
    ) / (leakage + seepage)


def local_correlation_response_double(
    slot: np.ndarray, leakage_0: float, leakage_1: float, seepage_0: float, seepage_1: float, sineater: float
) -> np.ndarray:
    """A Markovian correlation model for a 4x4 transition matrix.

    This model is based on an assumption that the state of the qubit after repeated readouts can be described by
    a Markov process. Each readout operation has a chance of flipping the state to some other value.
    The global ``(corr == 0)`` correlation is the correlation between the total number of flips from the beginning of
    the experiment and the measured bit. The local ``(corr == 1)`` correlation is between the previous bit and the
    next bit, taking into account the presence (or lack thereof) a bit flip.

    Assuming two relevant leakage states, which do not communicate with each other, the model predicts local correlation
    follow a sum of two exponential decays depending on 4 total parameters.

    The population of the leakage state contributes to the local correlation with a factor 1/2, and the population of
    the computational subspace contributes with some constant close to 1, which we call ``sineater`` here, as it eats
    all the other sources of error, which include:
    - readout assignment errors P(1|g) and P(0|e)
    - probability of reading the leakage state as 0 or 1
    - in-subspace flip probabilities for both states
    This last factor is fitted and then thrown away, as no useful information can be extracted from it easily.

    The assumption that the leakage states do not communicate is needed to keep the total number of parameters to 5.
    With any more than that, fitting a double exponential becomes very prone to error, because the model is
    overdetermined. This model should mostly be used to confirm, using model selection, that a single exponential is
    enough to explain the data, if it is. Otherwise, this model will of course yield a total leakage rate.

    Args:
        slot: Index of measurement
        leakage_0: Leakage rate of the readout to the first leakage state
        seepage_0: Seepage rate of the readout from the first leakage state
        leakage_1: Leakage rate of the readout to the second leakage state
        seepage_1: Seepage rate of the readout from the second leakage state
        sineater: Sineater free parameter containing all the other garbage.

    Returns:
        A decaying data array.

    """
    transition_matrix = np.array(
        [
            [1 - leakage_0 - leakage_1, seepage_0, seepage_1],
            [leakage_0, 1 - seepage_0, 0],
            [leakage_1, 0, 1 - seepage_1],
        ]
    )
    state = np.array([1, 0, 0])
    observation_vector = np.array([sineater, 1 / 2, 1 / 2])

    # assume slot is an array of ints / int compatible floats
    max_slot = int(max(slot))
    local_corr = []
    for _ in range(max_slot + 1):
        local_corr.append(observation_vector @ state)
        state = transition_matrix @ state

    # check which slots were there in the array and return in the same order
    return np.array([local_corr[int(idx)] for idx in slot])


class GlobalCorrModel(lmfit.Model):
    """Model for fitting a :func:`global_correlation_response` to global correlation data."""

    # Full derivation on wiki https://wiki.iqm.fi/display/IQM/250123+Even+more+math.

    __doc__ = lmfit.models.COMMON_INIT_DOC

    def __init__(self, *args, independent_vars=None, **kwargs):  # noqa: ANN001
        if independent_vars is None:
            independent_vars = ["slot"]
        super().__init__(global_correlation_response, *args, independent_vars=independent_vars, **kwargs)

        self.set_param_hint(name="infidelity", value=0.00001, min=0.0, max=1.0)
        self.set_param_hint(name="global_constant", value=0.01, min=0.0, max=1.0)

    def guess(self, data: np.ndarray, slot: np.ndarray, *args, **kws):  # noqa: ANN201, D417
        """Initial guess for the model.

        Args:
            data: numpy array to fit
            slot: Slot coordinate.

        """
        n0_global = get_estimated_exponent(slot, data)
        infidelity_guess = 1 - data[0]
        global_guess = 1 - np.exp(-1 / n0_global)

        params_map = {
            "infidelity": infidelity_guess,
            "global_constant": global_guess,
        }
        params_to_add = {}
        temp_params = self.make_params()
        for p, val in temp_params.items():
            if val.vary:
                params_to_add[p] = params_map[p]

        params = self.make_params(**params_to_add)

        return lmfit.models.update_param_vals(params, self.prefix, **kws)


class LocalCorrModelFlat(lmfit.Model):
    """Model for fitting a :func:`local_correlation_response_flat` to local correlation data."""

    # Full derivation on wiki https://wiki.iqm.fi/display/IQM/250123+Even+more+math.

    __doc__ = lmfit.models.COMMON_INIT_DOC

    def __init__(self, *args, independent_vars=None, **kwargs):  # noqa: ANN001
        if independent_vars is None:
            independent_vars = ["slot"]
        super().__init__(local_correlation_response_flat, *args, independent_vars=independent_vars, **kwargs)

        self.set_param_hint(name="sineater", value=0.99, min=0.0, max=1.0)
        self.set_param_hint(name="leakage_total", value=0.0, vary=False)
        self.set_param_hint(name="seepage_total", value=0.0, vary=False)
        self.set_param_hint(name="local_offset", expr="sineater")

    def guess(self, data: np.ndarray, slot: np.ndarray, *args, **kws):  # noqa: ANN201, D417
        """Initial guess for the model.

        Args:
            data: numpy array to fit
            slot: Slot coordinate.

        """
        sineater_guess = np.mean(data)

        params_map = {
            "sineater": sineater_guess,
        }
        params_to_add = {}
        temp_params = self.make_params()
        for p, val in temp_params.items():
            if val.vary:
                params_to_add[p] = params_map[p]

        params = self.make_params(**params_to_add)

        return lmfit.models.update_param_vals(params, self.prefix, **kws)


class LocalCorrModelSingle(lmfit.Model):
    """Model for fitting a :func:`local_correlation_response_single` to local correlation data."""

    __doc__ = lmfit.models.COMMON_INIT_DOC

    def __init__(self, *args, independent_vars=None, **kwargs):  # noqa: ANN001
        if independent_vars is None:
            independent_vars = ["slot"]
        super().__init__(local_correlation_response_single, *args, independent_vars=independent_vars, **kwargs)

        self.set_param_hint(name="leakage", value=0.01, min=0.0, max=1.0)
        self.set_param_hint(name="seepage", value=0.01, min=0.0, max=1.0)
        self.set_param_hint(name="sineater", value=0.99, min=0.0, max=1.0)
        self.set_param_hint(name="leakage_total", expr="leakage")
        self.set_param_hint(name="seepage_total", expr="seepage")
        self.set_param_hint(name="local_offset", expr="(sineater*seepage + 1/2 * leakage)/(leakage + seepage)")

    def guess(self, data: np.ndarray, slot: np.ndarray, *args, **kws):  # noqa: ANN201, D417
        """Initial guess for the model.

        Args:
            data: numpy array to fit
            slot: Slot coordinate.

        """
        n0_local = get_estimated_exponent(slot, data)
        sineater_guess = data[0]
        local_guess = 1 - np.exp(-1 / n0_local)
        offset_guess = data[-1]

        with np.errstate(divide="raise", invalid="raise"):
            try:
                leakage_guess = max(
                    (local_guess * sineater_guess - offset_guess * local_guess) / (sineater_guess - 1 / 2), 0.005
                )
                seepage_guess = max(local_guess - leakage_guess, 0.005)
            except FloatingPointError:  # catch nan, e.g. 0/0
                leakage_guess, seepage_guess = 0.005, 0.005

        params_map = {
            "leakage": leakage_guess,
            "seepage": seepage_guess,
            "sineater": sineater_guess,
        }
        params_to_add = {}
        temp_params = self.make_params()
        for p, val in temp_params.items():
            if val.vary:
                params_to_add[p] = params_map[p]

        params = self.make_params(**params_to_add)

        return lmfit.models.update_param_vals(params, self.prefix, **kws)


class LocalCorrModelDouble(lmfit.Model):
    """Model for fitting a :func:`local_correlation_response_double` to local correlation data."""

    __doc__ = lmfit.models.COMMON_INIT_DOC

    def __init__(self, *args, independent_vars=None, **kwargs):  # noqa: ANN001
        if independent_vars is None:
            independent_vars = ["slot"]
        super().__init__(local_correlation_response_double, *args, independent_vars=independent_vars, **kwargs)

        self.set_param_hint(name="leakage_0", value=0.01, min=0.0, max=1.0)
        self.set_param_hint(name="seepage_0", value=0.01, min=0.0, max=1.0)
        self.set_param_hint(name="leakage_1", value=0.01, min=0.0, max=1.0)
        self.set_param_hint(name="seepage_1", value=0.01, min=0.0, max=1.0)
        self.set_param_hint(name="sineater", value=0.99, min=0.0, max=1.0)
        self.set_param_hint(name="leakage_total", expr="leakage_0 + leakage_1")
        self.set_param_hint(name="seepage_total", expr="seepage_0 + seepage_1")
        delta_expr = (
            "leakage_0**2 + 2 * leakage_0 * leakage_1 + 2 * leakage_0 * seepage_0 -"
            " 2 * leakage_0 * seepage_1 + leakage_1**2 - 2 * leakage_1 * seepage_0 +"
            " 2 * leakage_1 * seepage_1 + seepage_0**2 - 2 * seepage_0 * seepage_1 + seepage_1**2"
        )
        self.set_param_hint(name="delta", expr=delta_expr, min=0.0)
        local_offset_expr = (
            "(sineater*seepage_0*seepage_1 + leakage_0*seepage_1/2 + leakage_1*seepage_0/2)/"
            "(leakage_0*seepage_1 + leakage_1*seepage_0 + seepage_0*seepage_1)"
        )
        self.set_param_hint(name="local_offset", expr=local_offset_expr)

    def guess(self, data: np.ndarray, slot: np.ndarray, *args, **kws):  # noqa: ANN201, D417
        """Initial guess for the model.

        Args:
            data: numpy array to fit
            slot: Slot coordinate.

        """
        n0_local = get_estimated_exponent(slot, data)
        sineater_guess = data[0]
        local_guess = 1 - np.exp(-1 / n0_local)
        offset_guess = data[-1]

        with np.errstate(divide="raise", invalid="raise"):
            try:
                leakage_guess = max(
                    (local_guess * sineater_guess - offset_guess * local_guess) / (sineater_guess - 1 / 2), 0.005
                )
                seepage_guess = max(local_guess - leakage_guess, 0.005)
            except FloatingPointError:  # catch nan, e.g. 0/0
                leakage_guess, seepage_guess = 0.005, 0.005

        # phenomenological
        params_map = {
            "leakage_0": leakage_guess,
            "seepage_0": 5 * seepage_guess,
            "leakage_1": leakage_guess / 5,
            "seepage_1": seepage_guess / 2,
            "sineater": sineater_guess,
        }
        params_to_add = {}
        temp_params = self.make_params()
        for p, val in temp_params.items():
            if val.vary:
                params_to_add[p] = params_map[p]

        params = self.make_params(**params_to_add)

        return lmfit.models.update_param_vals(params, self.prefix, **kws)


def _fit_correlation(slot_name: str, correlation_array: xr.DataArray):  # noqa: ANN202
    """Perform the fitting of the correlation data separately."""
    model_global = GlobalCorrModel()

    fitter_global = msf.Fitter()
    fitter_global.add_model(model_global)

    fitter_options = {"max_nfev": 1500, "method": "least_sq", "nan_policy": "raise"}
    fit_result_global = fitter_global.fit(
        correlation_array.sel({CORRELATION_TYPE.name: 0}),
        slot=slot_name,
        fitter_options=fitter_options,
        add_plot_to_dataset=False,
    )

    model_local_flat = LocalCorrModelFlat()
    model_local_single = LocalCorrModelSingle()
    model_local_double = LocalCorrModelDouble()

    fitter_local = msf.Fitter()
    fitter_local.add_model(model_local_flat)
    fitter_local.add_model(model_local_single)
    fitter_local.add_model(model_local_double)

    fit_result_local = fitter_local.fit(
        correlation_array.sel({CORRELATION_TYPE.name: 1}).isel({slot_name: correlation_array[slot_name] > 0}),
        slot=slot_name,
        fitter_options=fitter_options,
        add_plot_to_dataset=False,
        select_by_bic=True,
    )

    return fit_result_global, fit_result_local


def _annotate_and_add_arrays(
    group: tuple[str],
    correlation_array: xr.DataArray,
    fit_result_global: xr.Dataset,
    fit_result_local: xr.Dataset,
    result: AnalyzeResult,
) -> tuple[xr.DataArray, ...]:
    """Annotates and adds all the relevant arrays to the analyze result."""
    best_fit = xr.concat([fit_result_global.best_fit, fit_result_local.best_fit], result.dataset[CORRELATION_TYPE.name])
    annotate(best_fit, f"{group[0]}_" + CORRELATION.name + "_fit")

    global_constant = annotate(fit_result_global.global_constant, f"{group[0]}_global_constant")
    leakage = annotate(fit_result_local.leakage_total, f"{group[0]}_leakage")
    seepage = annotate(fit_result_local.seepage_total, f"{group[0]}_seepage")
    local_offset = annotate(fit_result_local.local_offset, f"{group[0]}_local_offset")

    global_constant_stderr = annotate(fit_result_global.global_constant_stderr, f"{group[0]}_global_constant_stderr")
    leakage_stderr = annotate(fit_result_local.leakage_stderr, f"{group[0]}_leakage_stderr")
    seepage_stderr = annotate(fit_result_local.seepage_stderr, f"{group[0]}_seepage_stderr")
    local_offset_stderr = annotate(fit_result_local.local_offset_stderr, f"{group[0]}_local_offset_stderr")

    qndness = 1 - global_constant / 2 - leakage / 2
    annotate(qndness, f"{group[0]}_qndness")

    qndness_stderr: xr.DataArray = 1 / 2 * np.sqrt(global_constant_stderr**2 + leakage_stderr**2)  # type: ignore[assignment]
    annotate(qndness_stderr, f"{group[0]}_qndness_stderr")

    best_fit = best_fit.transpose(*correlation_array.dims)

    result.add_arrays(
        best_fit,
        global_constant,
        leakage,
        seepage,
        local_offset,
        qndness,
        global_constant_stderr,
        leakage_stderr,
        seepage_stderr,
        local_offset_stderr,
        qndness_stderr,
    )
    return (
        global_constant,
        leakage,
        seepage,
        local_offset,
        qndness,
        global_constant_stderr,
        leakage_stderr,
        seepage_stderr,
        local_offset_stderr,
        qndness_stderr,
    )


def analyze_readout_correlations_single_qubit(
    group: tuple[str],
    run_result: RunResult,
    settings: SettingNode,
    circuit_index: int,
) -> AnalyzeResult:
    """Analyze readout randomized benchmarking for single qubit.

    First, computes the global and local correlation arrays by reconstructing the bit sequences from the seed using an
    identically initialized random number generator.

    Then, fits the model to the data. If there were no additional sweeps, plots a single plot and saves observations.
    In case of one additional sweep, plots a qnd error, leakage error and seepage rate vs the additional sweep.

    Args:
        group: tuple of single qubit
        run_result: Result of the run
        settings: All the settings.
        circuit_index: Which data slice to use.

    Returns:
        Result of the analysis.

    """
    result = AnalyzeResult(run_result)
    measure_gate_name = get_measure_gate_name(run_result.run_definition.options)  # type: ignore[index]
    dataset = result.dataset
    slot_name = f"{group[0]}_readout_slot"

    n_measures = settings.stages.circuit_generation.circuit.n_measures.value
    bit_array = _get_bit_array(slot_name, n_measures, result)

    if run_result.run_definition.options["readout_mode"] == ReadoutMode.SINGLE_SHOT_THRESHOLD.value:  # type: ignore[index]
        raw_data = dataset[f"{group[0]}_state_single_shot"]
        if len(raw_data.dims) > 3:
            additional_dims = list(set(raw_data.dims).difference({slot_name, BIT_SEQUENCE.name, "repetitions"}))
            logger.warning(
                "The experiment was run in %s readout mode, and it has additional sweeps: %s."
                " If any of these look like they would modify the readout phase and threshold, consider"
                " using %s readout mode instead.",
                ReadoutMode.SINGLE_SHOT_THRESHOLD.value,
                additional_dims,
                ReadoutMode.SINGLE_SHOT.value,
            )
    elif run_result.run_definition.options["readout_mode"] == ReadoutMode.SINGLE_SHOT.value:  # type: ignore[index]
        raw_data = threshold_repeated_single_shot_data(slot_name, dataset[f"{group[0]}_readout_single_shot"], bit_array)
    else:
        raise ValueError(
            f"This experiment support only {ReadoutMode.SINGLE_SHOT_THRESHOLD.value}"
            f" and {ReadoutMode.SINGLE_SHOT.value} readout modes."
        )

    expected = bit_array.cumsum(slot_name) % 2

    global_correlation_array = (raw_data == expected).mean("repetitions").mean(BIT_SEQUENCE.name)

    shifted = (
        raw_data.isel(
            {slot_name: np.array([n_measures - 1] + list(np.linspace(0, n_measures - 2, n_measures - 1))).astype(int)}
        )
        * (dataset[slot_name] != n_measures - 1)
    ).values

    local_correlation_array = ((raw_data + shifted + bit_array + 1) % 2).mean("repetitions").mean(BIT_SEQUENCE.name)

    correlation_type = CORRELATION_TYPE.build_data_array(np.array([0, 1]))
    correlation_array = xr.concat([global_correlation_array, local_correlation_array], correlation_type)

    annotate(correlation_array, CORRELATION, group[0])

    result.add_arrays(correlation_array)

    fit_result_global, fit_result_local = _fit_correlation(slot_name, correlation_array)

    (
        global_constant,
        leakage,
        seepage,
        local_offset,
        qndness,
        global_constant_stderr,
        leakage_stderr,
        seepage_stderr,
        local_offset_stderr,
        qndness_stderr,
    ) = _annotate_and_add_arrays(group, correlation_array, fit_result_global, fit_result_local, result)

    if not global_constant.dims:
        result.plots[group[0] + "_decay"] = PlotDefinition(
            partial(plot_with_circuit_index, plot_readout_randomized_correlations, circuit_index),
            {
                "qubit": group[0],
            },
        )
        implementation = get_default_implementation_name(group[0], settings, measure_gate_name)
        result.add_observation_with_qon(
            qon=QONGateMetric(
                method="rrc",
                gate=measure_gate_name,
                implementation=implementation,
                locus_str=group[0],
                metric="qndness",
            ),
            value=qndness.item(),
            unit="",
            validation_rules=[RangeValidationRule(0, 1)],
            uncertainty=qndness_stderr.item(),
        )
        result.add_observation_with_qon(
            qon=QONGateMetric(
                method="rrc",
                gate=measure_gate_name,
                implementation=implementation,
                locus_str=group[0],
                metric="leakage",
            ),
            value=leakage.item(),
            unit="",
            validation_rules=[RangeValidationRule(0, 1)],
            uncertainty=leakage_stderr.item(),
        )
        result.add_observation_with_qon(
            qon=QONGateMetric(
                method="rrc",
                gate=measure_gate_name,
                implementation=implementation,
                locus_str=group[0],
                metric="seepage",
            ),
            value=seepage.item(),
            unit="",
            validation_rules=[RangeValidationRule(0, 1)],
            uncertainty=seepage_stderr.item(),
        )
        result.add_observation_with_qon(
            qon=QONGateMetric(
                method="rrc",
                gate=measure_gate_name,
                implementation=implementation,
                locus_str=group[0],
                metric="local_correlation_steady_state",
            ),
            value=local_offset.item(),
            unit="",
            validation_rules=[RangeValidationRule(0, 1)],
            uncertainty=local_offset_stderr.item(),
        )

    elif len(global_constant.dims) == 1:
        min_leakage_idx = np.argmin(leakage.values)
        result.plots[group[0] + "_derived"] = PlotDefinition(
            partial(plot_with_circuit_index, plot_readout_rc_with_extra_sweep, circuit_index),
            {
                "qubit": group[0],
                "extra_sweep": global_constant.dims[0],
            },
        )
        result.plots[group[0] + "_decay"] = PlotDefinition(
            partial(plot_with_circuit_index, plot_readout_randomized_correlations, circuit_index),
            {
                "qubit": group[0],
                "isel_dict": {global_constant.dims[0]: min_leakage_idx},
            },
        )
    return result


@wrap_mpl_plot
def plot_readout_randomized_correlations(
    run_result: RunResult,
    qubit: str,
    isel_dict: dict[str, int] | None = None,
) -> Figure:
    """Plot QND error, leakage and seepage with extra sweep.

    Args:
        run_result: The run result containing the full dataset and run data.
        qubit: which qubit to plot
        isel_dict: Optional dictionary to select data

    Returns:
        A matplotlib Figure object that contains the plot of the conditional phase with a fit

    """
    dataset = run_result.dataset
    slot_data = dataset[f"{qubit}_readout_slot"]
    isel_dict = isel_dict or {}
    sel_data = dataset[f"{qubit}_{CORRELATION.name}"].isel(isel_dict)
    sel_fit = dataset[f"{qubit}_{CORRELATION.name}_fit"].isel(isel_dict)
    global_corr = sel_data.isel({CORRELATION_TYPE.name: 0})
    local_corr = sel_data.isel({CORRELATION_TYPE.name: 1}).where(slot_data > 0)
    global_fit = sel_fit.isel({CORRELATION_TYPE.name: 0})
    local_fit = sel_fit.isel({CORRELATION_TYPE.name: 1}).where(slot_data > 0)

    qndness = dataset[f"{qubit}_qndness"].isel(isel_dict)
    leakage = dataset[f"{qubit}_leakage"].isel(isel_dict)
    local_offset = dataset[f"{qubit}_local_offset"].isel(isel_dict)

    qndness_stderr = dataset[f"{qubit}_qndness_stderr"].isel(isel_dict)
    leakage_stderr = dataset[f"{qubit}_leakage_stderr"].isel(isel_dict)
    local_offset_stderr = dataset[f"{qubit}_local_offset_stderr"].isel(isel_dict)

    title = (
        f"{qubit} qndness={float(qndness.data):.4f} +/- {float(qndness_stderr.data):.4f},"
        f" leakage={float(leakage.data):.4f} +/- {float(leakage_stderr.data):.4f},"
        f" local_offset={float(local_offset.data):.4f} +/- {float(local_offset_stderr.data):.4f},"
        f"\n {run_result.run_definition.run_id}"
    )

    fig, axis = plt.subplots(1, 1, constrained_layout=True)
    global_corr.plot(marker="o", fillstyle="none", linewidth=0, color="C0", label="Global correlation data")  # type: ignore[call-arg]
    local_corr.plot(marker="o", fillstyle="none", linewidth=0, color="C1", label="Local correlation data")  # type: ignore[call-arg]
    global_fit.plot(color="C0", label="Global correlation fit")  # type: ignore[call-arg]
    local_fit.plot(color="C1", label="Local correlation fit")  # type: ignore[call-arg]
    axis.set_ylabel("Correlation")
    axis.legend()
    axis.set_title(title)
    return fig


@wrap_mpl_plot
def plot_readout_rc_with_extra_sweep(  # noqa: D417
    run_result: RunResult,
    qubit: str,
    extra_sweep: str,
    plot_qnd: bool = True,
    plot_leakage: bool = True,
    plot_seepage: bool = False,
    plot_local_offset: bool = False,
    logscale: bool = True,
    **kwargs,
) -> Figure:
    """Plot QND error, leakage and seepage with extra sweep.

    Args:
        run_result: The run result containing the full dataset and run data.
        qubit: which qubit to plot
        extra_sweep: coordinate name for extra sweep
        plot_qnd: If True, plots QND error
        plot_leakage: If True, plots leakage error
        plot_seepage: If True, plots seepage rate
        plot_local_offset: If True, plots local offset
        logscale: If True, uses logarithmic scale

    Returns:
        A matplotlib Figure object that contains the plot of the conditional phase with a fit

    """
    dataset = run_result.dataset
    qnd_error = 1 - dataset[f"{qubit}_qndness"]
    leakage = dataset[f"{qubit}_leakage"]
    seepage = dataset[f"{qubit}_seepage"]
    local_offset = dataset[f"{qubit}_local_offset"]

    qnd_error_stderr = dataset[f"{qubit}_qndness_stderr"]
    leakage_stderr = dataset[f"{qubit}_leakage_stderr"]
    seepage_stderr = dataset[f"{qubit}_seepage_stderr"]
    local_offset_stderr = dataset[f"{qubit}_local_offset_stderr"]

    fig, axis = plt.subplots(1, 1, constrained_layout=True)
    if logscale:
        axis.set_yscale("log")
    if plot_qnd:
        axis.errorbar(
            dataset[extra_sweep].values,
            qnd_error.values,
            yerr=qnd_error_stderr.values,
            ls="",
            capsize=3,
            marker="o",
            label="QND Error",
            **kwargs,
        )
    if plot_leakage:
        axis.errorbar(
            dataset[extra_sweep].values,
            leakage.values,
            yerr=leakage_stderr.values,
            ls="",
            capsize=3,
            marker="o",
            label="Leakage",
            **kwargs,
        )
    if plot_seepage:
        axis.errorbar(
            dataset[extra_sweep].values,
            seepage.values,
            yerr=seepage_stderr.values,
            ls="",
            capsize=3,
            marker="o",
            label="Seepage",
            **kwargs,
        )
    if plot_local_offset:
        axis.errorbar(
            dataset[extra_sweep].values,
            local_offset.values,
            yerr=local_offset_stderr.values,
            ls="",
            capsize=3,
            marker="o",
            label="Local offset",
            **kwargs,
        )
    axis.set_ylabel("Error [a.u]")
    axis.set_xlabel(run_result.dataset[extra_sweep].parameter.label)
    axis.legend()
    axis.set_title(
        f"{run_result.run_definition.experiment_label} for {qubit}, run_id = {str(run_result.run_definition.run_id)}"
    )
    return fig


class ReadoutRCOptions(ExperimentOptions):
    """Options for ReadoutRandomizedCorrelations experiment."""

    seed: int | None = None
    """Seed for initializing the random number generator that is used to construct the bit flip sequences.
    If set ``None``, a random value will be generated."""

    number_of_sequences: int = 512
    """Number of different bit sequences to use."""

    n_measures: int = 50
    """Number of measurement operations to perform."""

    measure_gate_name: str = "measure"
    """Name of the measurement used in the circuit."""


class ReadoutRandomizedCorrelations(Experiment):
    """Experiment for determining the QND, leakage and seepage errors of the measure operation.

    The experiment is primarily based on the Readout-Induced Leakage Benchmarking :cite:`Hazra2025` technique. The
    measure operations are interleaved with a sequence of random bit flips, i.e. after each measurement, the state is
    randomly flipped or not, using an X gate. The measured bits are collected from each measurement and analyzed
    against the bit string describing the positions of X gates.

    The data are analyzed in two ways. First, for each bitstring, the global expectation value is calculated for each
    measurement. As the qubit starts in the ground state, the expectation value is 0 if there were an even number of
    flips until the measurement, and 1 if there were odd. Here we assume the error in the X gate is negligible.

    Second, the local expectation value is calculated for each measurement except for the first. The bit measured
    in the previous measurement is combined with the bit representing the presence of the X gate between them. If both
    are the same, we expect 0, if they are different, we expect 1.

    We define :math:`p` as the average probability the state flips from 0 to 1 or 1 to 0, :math:`L` as the
    probability the state flips from 0 or 1 to a higher, leakage state, and :math:`S` as the probability some higher
    state flips back into 0 or 1.

    Then, the global correlation is given by an exponential decay, :math:`A (1 - 2p - L)^n + 1/2`, where :math:`n` is
    the number of measurements and :math:`A` is a constant factor involving :math:`p`, :math:`L` and readout
    signal-to-noise ratio (detailed in the model). The local correlation is on the other hand given by :math:`C (1-
    L- S)^n + D`, where :math:`C` and :math:`D` are similarly complicated factors.

    We define the QNDness in accordance with the aforementioned paper :cite:`Hazra2025`, as 1 - p - L, that is the
    average probability the state does not flip anywhere. Because the base of the decay in the global correlation is
    :math:`1 - 2p - L`, in general both fits are needed to extract QNDness.

    The
    """

    name = "readout_randomized_correlations"
    options: ReadoutRCOptions
    default_options = ReadoutRCOptions(
        readout_mode=ReadoutMode.SINGLE_SHOT_THRESHOLD,  # type: ignore[arg-type]
        readout_programming_mode=ReadoutProgrammingMode.CUSTOM,  # type: ignore[arg-type]
        repetitions=32,
    )
    default_label = "Readout Randomized Correlations"
    parallel_group = ParallelGroup.SINGLES

    default_circuit_generation_function = staticmethod(readout_repetition_circuit)
    default_sweep_generation_function = staticmethod(get_single_qubit_sweeps)  # type: ignore[assignment]
    default_analyze_function = staticmethod(analyze_readout_correlations_single_qubit)

    def get_default_circuit_settings(self) -> list[Setting]:
        """Returns the default circuit settings for a Readout Destruction Amplification experiment."""
        root_seed = self.options.seed or randbits(32)  # type: ignore[attr-defined]
        return [
            Setting(ROOT_SEED, root_seed),
            Setting(BIT_SEQUENCE, 0),
            Setting(Parameter("n_measures", "Number of measurements"), self.options.n_measures),  # type: ignore[attr-defined]
            MEASURE_GATE_NAME.set(self.options.measure_gate_name),  # type: ignore[attr-defined]
        ]
