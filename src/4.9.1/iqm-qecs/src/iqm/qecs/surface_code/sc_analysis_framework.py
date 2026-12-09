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

"""Logical memory experiment of the surface code patch."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from lmfit.model import ModelResult
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import sinter
import stim

from iqm.qecs.decoders import Decoder, DecoderType, resolve_decoder
from iqm.qecs.error_model.noise_model import NoiseModel, resolve_noise_model
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.detectors import compute_detector_correlations
from iqm.qecs.experiments.analysis_helpers.fitting import stability_fit
from iqm.qecs.experiments.analysis_helpers.post_process import (
    compile_decoders,
    decode,
    get_detections_and_observables,
)
from iqm.qecs.experiments.analysis_helpers.stim_plots import plot_detector_correlations
from iqm.qecs.parameters import ResultArrays
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.surface_code.circuit.noise_model import generate_noise_model
from iqm.qecs.surface_code.circuit.stim_circuit import generate_noisy_circuits
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.framework import (
    SurfaceExperimentType,
    ancilla_detection_probability,
    get_ler_from_experiment,
    logical_error_rate,
    logical_memory_fit,
    simple_logical_memory_fit,
    surface_measurements,
)
from iqm.qecs.surface_code.utils.plots import (
    get_ancilla_labels,
    plot_detection_probabilities,
    plot_logical_memory_result,
    plot_stability_result,
    plot_stabilizer_product,
)


class SurfaceCodeAnalysisFramework(ABC):
    """Logical experiment framework for the surface code.

    Supports surface code experiments which sweep the number of QEC cycles.

    Args:
        surface_framework: Surface code experiment to analyze, whose circuits the decoders are built from.

    """

    def __init__(self, surface_framework: SurfaceFramework) -> None:
        """Initializes the framework."""
        self.surface_framework = surface_framework
        self.experiment = surface_framework.experiment
        self.stim_circuits: dict[int, stim.Circuit] = {}
        self.error_rate: float = 0.0
        self.detection_events: dict[int, np.ndarray] = {}
        self.observable_flips: dict[int, np.ndarray] = {}
        self.error_probability: list[float] = []
        self.error_probability_stderr: list[float] = []
        self.fitted_error_probability: np.ndarray = np.array([])
        self.fitted_simple_error_probability: np.ndarray = np.array([])
        self.fitted_error_probability_err: np.ndarray = np.array([])
        self.fitted_simple_error_probability_err: np.ndarray = np.array([])
        self.fitted_simple_ler: float = 0.0
        self.fitted_simple_ler_stderr: float = 0.0
        self.relevant_index_for_error_rate: int = -1
        self.cycles: list[int] = []
        self.detection_probability: np.ndarray[Any, np.dtype[Any]] = np.array([])
        self.correlation_matrix: np.ndarray[Any, np.dtype[Any]] = np.array([])
        self.fit_result: ModelResult | None = None
        self.constant_fit_result: ModelResult | None = None
        self.dbl_exp_fit_result: ModelResult | None = None

    @classmethod
    def for_surface_framework(
        cls, surface_framework: SurfaceFramework
    ) -> SurfaceCodeMemoryFramework | SurfaceCodeStabilityFramework:
        """Create the analysis framework of the experiment of ``surface_framework``.

        Initializes :class:`SurfaceCodeMemoryFramework` for the "memory" experiment, and
        :class:`SurfaceCodeStabilityFramework` otherwise.

        Args:
            surface_framework: Surface code experiment to analyze.

        Returns:
            The analysis framework matching the experiment type.

        """
        if surface_framework.experiment == SurfaceExperimentType.MEMORY:
            return SurfaceCodeMemoryFramework(surface_framework)
        return SurfaceCodeStabilityFramework(surface_framework)

    def analyze(
        self,
        results: ResultArrays,
        layout: CircuitLayout,
        reset_ancilla: bool,
        decoder: Decoder | DecoderType | str | None = None,
        *,
        error_metrics: ErrorMetrics | None = None,
        noise_model: NoiseModel | None = None,
    ) -> None:
        """Analysis function of the logical surface code experiment.

        Calculate the detection events and observable values for each repetition. Finally, fit the logical errors
        depending on the experiment type, see :meth:`fit`.

        Args:
            results: Experimental or simulation results, ancilla and data qubit results per QEC cycle count, see
                :data:`~iqm.qecs.parameters.ResultArrays`.
            layout: Defining how framework qubit indices are mapped onto the physical qubit topology for optimal
                    execution.
            reset_ancilla: True, if ancilla is being reset after each QEC cycle.
            decoder: Decoder, or its name, resolved with :func:`~iqm.qecs.decoders.resolve_decoder`. Defaults to
                pymatching.
            error_metrics: Error metrics to build the decoding noise model from. Exclusive with ``noise_model``.
            noise_model: Noise model to decode with. Exclusive with ``error_metrics``.

        Raises:
            ValueError: If both or neither of ``error_metrics`` and ``noise_model`` are given.

        """
        self.cycles = list(results.keys())
        self.error_probability = []
        self.error_probability_stderr = []
        resolved_decoder = resolve_decoder(decoder)

        ##### Generate Stim circuit #####
        self.stim_circuits = generate_noisy_circuits(
            self.surface_framework,
            resolve_noise_model(error_metrics, noise_model, generate_noise_model),
            layout,
            results.keys(),
            reset_ancilla=reset_ancilla,
        )

        # Decode and logical rate
        for num_cycles, (ancilla_results, data_results) in results.items():
            num_of_shots = data_results.shape[1]
            if not num_of_shots:
                raise ValueError(f"The results for {num_cycles} cycles contain no shots.")
            stim_circuit = self.stim_circuits[num_cycles]
            detection_events, observable_flips = get_detections_and_observables(
                surface_measurements(ancilla_results, data_results), stim_circuit.compile_m2d_converter()
            )
            logical_errors = decode(
                detection_events,
                observable_flips,
                compiled_decoders=compile_decoders(stim_circuit, [resolved_decoder]),
            )
            self.detection_events[num_cycles] = detection_events.T
            self.observable_flips[num_cycles] = observable_flips[:, 0]

            num_hits = int(np.sum(logical_errors))
            binomial_fit = sinter.fit_binomial(
                num_shots=num_of_shots,
                num_hits=num_hits,
                max_likelihood_factor=1e3,
            )

            logical_error = num_hits / num_of_shots
            logical_error_stderr = (binomial_fit.high - binomial_fit.low) / 2
            self.error_probability.append(logical_error)
            self.error_probability_stderr.append(logical_error_stderr)

            if self.cycles[-1] == num_cycles:
                self.correlation_matrix = compute_detector_correlations(detection_events)
                num_ancilla, cycle_count, _ = ancilla_results.shape
                self.detection_probability = ancilla_detection_probability(
                    stim_circuit, detection_events, num_ancilla, cycle_count
                )

        self.fit()

    @abstractmethod
    def fit(self) -> None:
        """Perform any additional fitting to the extracted logical error probabilities."""

    def plot_all(self, layout_map: dict[str, str] | None = None) -> list[Figure]:
        """Plot the detection probability.

        To be fair this probably could be an abstract method too, but having a plotting function is not necessarily
        required.

        Args:
            layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.

        Returns:
            Matplotlib figure.

        """
        fig = plot_detection_probabilities(
            self.surface_framework, detection_probability=self.detection_probability, layout_map=layout_map
        )
        plt.tight_layout()
        return [fig]

    def export_stim_circuits(self, export_result_path: str) -> None:
        """Export stim circuits to a file.

        Args:
            export_result_path : path of folder

        """
        for qec_round in list(self.stim_circuits.keys()):
            with open(
                export_result_path + f"/Stim_circuit_round_{qec_round}.stim",
                "w",
                encoding="utf8",
            ) as file:
                self.stim_circuits[qec_round].to_file(file)


class SurfaceCodeMemoryFramework(SurfaceCodeAnalysisFramework):
    """Logical memory experiment framework for the surface code.

    Args:
        surface_framework: Surface code memory experiment to analyze.

    Raises:
        ValueError: If ``surface_framework`` is not a memory experiment.

    """

    def __init__(self, surface_framework: SurfaceFramework) -> None:
        """Initializes the framework."""
        super().__init__(surface_framework)
        if self.surface_framework.experiment != SurfaceExperimentType.MEMORY:
            raise ValueError(
                f"Invalid experiment: {self.surface_framework.experiment}, the memory framework only supports memory."
            )
        self.fidelity: list[float] = []
        self.fitted_fidelity: list[float] = []
        self.experimental_ler: list[float] = []
        self.experimental_ler_stderr: list[float] = []
        self.fitted_ler: list[float] = []

        self.fit_params: list[float] = []
        self.fit_result: ModelResult | None = None
        self.constant_fit_result: ModelResult | None = None

    def fit(self) -> None:
        r"""Fit the error probabilities with exponential models to obtain logical error rate per cycle.

        Two fits are used. The first is a simple exponential fit:

        .. math::

            \varepsilon(n) = (\varepsilon(2) - \frac12) \exp(- r(n-2)) + \frac12

        The second is a more complicated Gompertz model :cite:`Miao2023Overcoming`.

        The results are stored in attributes of the framework.
        """
        results = logical_memory_fit(self.error_probability, self.error_probability_stderr, self.cycles)
        self.experimental_ler, self.experimental_ler_stderr = get_ler_from_experiment(
            self.error_probability, self.error_probability_stderr
        )

        error_rate, error_rate_stderr, results_constant = simple_logical_memory_fit(
            self.error_probability, self.error_probability_stderr, self.cycles
        )

        # Find index of the cycle count closest to the 2*d.
        self.relevant_index_for_error_rate = min(
            range(len(self.cycles)),
            key=lambda i: abs(self.cycles[i] - 2 * self.surface_framework.distance),
        )
        self.fitted_simple_ler = error_rate
        self.fitted_simple_ler_stderr = error_rate_stderr
        self.fitted_error_probability = results.eval(x=self.cycles)
        self.fitted_error_probability_err = results.eval_uncertainty(x=self.cycles)
        self.fitted_simple_error_probability = np.array(
            [0.5 * (1 - np.exp(log_fidelity)) for log_fidelity in results_constant.eval(x=np.array(self.cycles))]
        )
        self.fit_params = [
            results.best_values["const_a"],
            results.best_values["const_b"],
            results.best_values["const_c"],
        ]
        self.fitted_ler = [
            logical_error_rate(
                cycle_num,
                results.best_values["const_a"],
                results.best_values["const_b"],
                results.best_values["const_c"],
            )
            for cycle_num in self.cycles
        ]
        self.fit_result = results
        self.constant_fit_result = results_constant

    def plot_all(self, layout_map: dict[str, str] | None = None) -> list[Figure]:
        """Plot detection probabilities, detector correlations and the logical memory result.

        The logical memory result shows the logical error probability and logical error rate as a function of QEC
        cycle count.

        Args:
            layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.

        Returns:
            List of matplotlib figures.

        """
        det_prob_fig = plot_detection_probabilities(
            self.surface_framework, detection_probability=self.detection_probability, layout_map=layout_map
        )
        corr_mat_fig = plot_detector_correlations(
            self.stim_circuits[self.cycles[-1]],
            self.correlation_matrix,
            qubit_names=get_ancilla_labels(self.surface_framework.number_ancilla(), layout_map),
        )
        log_memory_fig = plot_logical_memory_result(
            self.cycles,
            self.fitted_simple_ler,
            self.error_probability,
            self.error_probability_stderr,
            self.fitted_error_probability,
            self.fitted_simple_error_probability,
            self.fit_params,
            self.experimental_ler,
            self.experimental_ler_stderr,
            self.fitted_ler,
            self.relevant_index_for_error_rate,
        )

        plt.tight_layout()
        return [det_prob_fig, corr_mat_fig, log_memory_fig]


class SurfaceCodeStabilityFramework(SurfaceCodeAnalysisFramework):
    """Logical stability experiment framework for the surface code, based on :cite:`Gidney2022stability`.

    Args:
        surface_framework: Surface code stability experiment to analyze.

    Raises:
        ValueError: If ``surface_framework`` is not a stability experiment.

    """

    def __init__(self, surface_framework: SurfaceFramework) -> None:
        """Initializes the framework."""
        super().__init__(surface_framework)
        if self.surface_framework.experiment not in (
            SurfaceExperimentType.STABILITY_Z,
            SurfaceExperimentType.STABILITY_X,
            SurfaceExperimentType.HALF_STABILITY_Z,
            SurfaceExperimentType.HALF_STABILITY_X,
        ):
            raise ValueError(
                f"Invalid experiment: {self.surface_framework.experiment},"
                f" the stability framework only supports stability."
            )
        self.flip_probability: dict[str, np.ndarray[Any, np.dtype[np.float64]]] = {}
        self.fitted_ler1: float = 0.0
        self.fitted_ler1_stderr: float = 0.0
        self.fitted_a1: float = 0.0
        self.fitted_a1_stderr: float = 0.0
        self.fitted_ler2: float = 0.0
        self.fitted_ler2_stderr: float = 0.0
        self.fitted_a2: float = 0.0
        self.fitted_a2_stderr: float = 0.0

    def fit(self) -> None:
        r"""Fit the error probabilities to obtain the suppression rate per cycle.

        The error probability is fit with a double exponential decay, extending the single exponential decay of
        Gidney :cite:`Gidney2022stability` by a slower second component:

        .. math::

            \varepsilon(n) = a_1 r_1^{-n} + a_2 r_2^{-n}

        with :math:`a_1 = 1` fixed. The suppression rate per cycle is defined as:

        .. math::

            \Gamma = \exp\left(-\left.\frac{d}{dn} \ln \varepsilon(n) \right|_{n=2}\right)

        corresponding to the factor by which the error probability is suppressed for the first few cycles. It equals
        :math:`r_1` when the first component dominates.

        The results are stored in attributes of the framework: ``fitted_ler1``/``fitted_ler2`` hold
        :math:`r_1`/:math:`r_2`, ``fitted_a1``/``fitted_a2`` hold :math:`a_1`/:math:`a_2`.
        """
        model_double_exp = stability_fit(self.error_probability, self.error_probability_stderr, self.cycles)

        cyc = np.array(self.cycles)

        self.fitted_ler1 = model_double_exp.params["rate1"].value
        self.fitted_ler1_stderr = model_double_exp.params["rate1"].stderr
        self.fitted_a1 = model_double_exp.params["a1"].value
        self.fitted_a1_stderr = model_double_exp.params["a1"].stderr
        self.fitted_ler2 = model_double_exp.params["rate2"].value
        self.fitted_ler2_stderr = model_double_exp.params["rate2"].stderr
        self.fitted_a2 = model_double_exp.params["a2"].value
        self.fitted_a2_stderr = model_double_exp.params["a2"].stderr
        self.fitted_error_probability = model_double_exp.eval(x=cyc)
        self.fitted_error_probability_err = model_double_exp.eval_uncertainty(x=cyc)
        self.fit_result = model_double_exp

    def plot_all(self, layout_map: dict[str, str] | None = None) -> list[Figure]:
        """Plot detection probabilities, detector correlations, stabilizer product and the stability result.

        The stability result shows the logical error probability as a function of QEC cycle count with the double
        exponential fit of :meth:`fit`.

        Args:
            layout_map: Map from framework qubit label (``A_<i>`` or ``D_<i>``) to physical qubit name.

        Returns:
            List of matplotlib figures.

        """
        det_prob_fig = plot_detection_probabilities(
            self.surface_framework, detection_probability=self.detection_probability, layout_map=layout_map
        )
        corr_mat_fig = plot_detector_correlations(
            self.stim_circuits[self.cycles[-1]],
            self.correlation_matrix,
            qubit_names=get_ancilla_labels(self.surface_framework.number_ancilla(), layout_map),
        )
        stab_product_fig = plot_stabilizer_product(self.flip_probability)

        stability_result_fig = plot_stability_result(
            self.cycles,
            self.error_probability,
            self.error_probability_stderr,
            self.fitted_ler1,
            self.fitted_ler1_stderr,
            self.fitted_a1,
            self.fitted_a1_stderr,
            self.fitted_ler2,
            self.fitted_ler2_stderr,
            self.fitted_a2,
            self.fitted_a2_stderr,
            self.fitted_error_probability,
            self.fitted_error_probability_err,
        )

        plt.tight_layout()
        return [det_prob_fig, corr_mat_fig, stab_product_fig, stability_result_fig]

    def analyze(
        self,
        results: ResultArrays,
        layout: CircuitLayout,
        reset_ancilla: bool,
        decoder: Decoder | DecoderType | str | None = None,
        *,
        error_metrics: ErrorMetrics | None = None,
        noise_model: NoiseModel | None = None,
    ) -> None:
        """Analyze as :meth:`SurfaceCodeAnalysisFramework.analyze`, and get the stabilizer product flip probability.

        The flip probability is per QEC cycle, taken from the results with the most QEC cycles.

        Args:
            results: Experimental or simulation results, ancilla and data qubit results per QEC cycle count, see
                :data:`~iqm.qecs.parameters.ResultArrays`.
            layout: Defining how framework qubit indices are mapped onto the physical qubit topology for optimal
                    execution.
            reset_ancilla: True, if ancilla is being reset after each QEC cycle.
            decoder: Decoder, or its name, resolved with :func:`~iqm.qecs.decoders.resolve_decoder`. Defaults to
                pymatching.
            error_metrics: Error metrics to build the decoding noise model from. Exclusive with ``noise_model``.
            noise_model: Noise model to decode with. Exclusive with ``error_metrics``.

        Raises:
            ValueError: If both or neither of ``error_metrics`` and ``noise_model`` are given.

        """
        ancilla_results, _ = results[list(results)[-1]]
        _, self.flip_probability = self.surface_framework.get_stabilizer_product(
            ancilla_results=ancilla_results,
            reset_ancilla=reset_ancilla,
            observable_cycle=-1,
        )
        super().analyze(
            results,
            layout,
            reset_ancilla,
            decoder,
            error_metrics=error_metrics,
            noise_model=noise_model,
        )
