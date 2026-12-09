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

"""Stim simulation of the surface code experiments."""

from typing import Any, Literal

import numpy as np
import stim

from iqm.qecs.error_model.noise_model import NoiseModel, resolve_noise_model
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.detectors import compute_detector_correlations
from iqm.qecs.experiments.analysis_helpers.stim_plots import plot_detector_correlations
from iqm.qecs.parameters import ResultArrays
from iqm.qecs.qpu import CircuitLayout
from iqm.qecs.surface_code.circuit.noise_model import generate_noise_model
from iqm.qecs.surface_code.circuit.stim_circuit import generate_circuit, generate_noisy_circuits
from iqm.qecs.surface_code.sc_analysis_framework import SurfaceCodeAnalysisFramework
from iqm.qecs.surface_code.sc_framework import SurfaceFramework
from iqm.qecs.surface_code.utils.analysis import get_layout_map
from iqm.qecs.surface_code.utils.framework import (
    SurfaceExperimentType,
    SurfaceStabilizerType,
    ancilla_detection_probability,
    split_surface_measurements,
)
from iqm.qecs.surface_code.utils.plots import (
    get_ancilla_labels,
    plot_detection_probabilities,
)


def _code_to_physical(layout: CircuitLayout | None, framework: SurfaceFramework) -> dict[str, str] | None:
    """Physical qubit of each ``A_i`` and ``D_i`` qubit of ``framework``, None before a simulation sets ``layout``."""
    return None if layout is None else get_layout_map(layout.component_names, framework)


class StimSurfaceCode:
    """Stim simulation of a single surface code experiment.

    Args:
        distance: Distance of the surface code.
        initial_state: Ideal logical state after the first QEC cycle.
        stabilizer_type: Stabilizer type of the surface code.
        experiment: Surface code experiment to simulate, "memory" or one of the stability variants: "stability_z",
            "stability_x", "half_stability_z", or "half_stability_x".

    """

    def __init__(
        self,
        distance: int,
        initial_state: Literal["0", "1", "+", "-"] = "0",
        stabilizer_type: str | SurfaceStabilizerType = SurfaceStabilizerType.CSS,
        experiment: str | SurfaceExperimentType | None = SurfaceExperimentType.MEMORY,
    ) -> None:
        """Initializes the simulator."""
        self.framework = SurfaceFramework(
            distance=distance,
            initial_state=initial_state,
            stabilizer_type=stabilizer_type,
            experiment=experiment,
        )
        self.distance: int = distance
        self.layout: CircuitLayout | None = None
        self.num_of_shots: int = 1000
        self.total_round: int = 2
        self.simulated_sample: np.ndarray | None = None
        self.circuit: stim.Circuit | None = None
        self.result: tuple[np.ndarray, np.ndarray] = (
            np.array([], dtype=bool),
            np.array([], dtype=bool),
        )

    def run(
        self,
        total_round: int,
        layout: CircuitLayout,
        reset_ancilla: bool = True,
        num_of_shots: int = 1000,
        sampler_seed: int | None = None,
        observable_cycle: int = -1,
        *,
        error_metrics: ErrorMetrics | None = None,
        noise_model: NoiseModel | None = None,
    ) -> None:
        """Run ``stim`` simulation of the surface code circuit.

        Args:
            total_round: Number of total QEC cycle.
            layout: Defining how framework qubit indices are mapped onto the physical qubit topology for optimal
                            execution.
            reset_ancilla: True, if ancilla is being reset after each QEC cycle.
            num_of_shots: Number of repetition of the same experiment.
            sampler_seed: Optionally, seed the stim sampler to make the results more deterministic. They may still vary
                across stim versions and machines.
            observable_cycle: Cycle at which to observe the stabilizer product.
            error_metrics: Error metrics to build the noise model from. Exclusive with ``noise_model``.
            noise_model: Noise model to add to the circuit. Exclusive with ``error_metrics``.

        Raises:
            ValueError: If both or neither of ``error_metrics`` and ``noise_model`` are given.

        """
        self.total_round = int(total_round)
        self.num_of_shots = num_of_shots
        self.layout = layout

        if layout.is_empty():
            raise ValueError("You need a valid layout for simulation.")
        circuit = generate_circuit(
            self.framework, total_round, reset_ancilla=reset_ancilla, observable_cycle=observable_cycle
        )
        full_circuit = resolve_noise_model(error_metrics, noise_model, generate_noise_model).add_noise(circuit, layout)

        self.circuit = full_circuit
        sampler = full_circuit.compile_sampler(seed=sampler_seed)
        self.simulated_sample = sampler.sample(shots=self.num_of_shots)
        self.result = split_surface_measurements(
            self.simulated_sample, self.framework.number_ancilla(), len(self.framework.data_index_to_coords)
        )

    def plot_all(self) -> None:
        """Plot the detection probability per QEC cycle and the detector correlations of the simulation.

        Raises:
            ValueError: If the simulation has not been run yet.

        """
        if self.circuit is None or self.simulated_sample is None:
            raise ValueError("No simulated circuit to plot, run the simulation first.")
        detection_events = self.circuit.compile_m2d_converter().convert(
            measurements=self.simulated_sample, append_observables=False
        )
        num_ancilla, cycle_count, _ = self.result[0].shape
        layout_map = _code_to_physical(self.layout, self.framework)

        plot_detection_probabilities(
            self.framework,
            detection_probability=ancilla_detection_probability(
                self.circuit, detection_events, num_ancilla, cycle_count
            ),
            layout_map=layout_map,
        )
        plot_detector_correlations(
            self.circuit,
            compute_detector_correlations(detection_events),
            node_ordering="time-first",
            qubit_names=get_ancilla_labels(self.framework.number_ancilla(), layout_map),
        )

    def get_result(self) -> tuple[np.ndarray, np.ndarray]:
        """Get simulation result.

        Returns:
            A tuple containing the ancilla results of the shape (num_ancilla, cycle_count, repetitions),
            and data qubit results of the shape (num_data, repetitions).

        """
        return self.result

    def create_meta(self) -> dict:
        """Construct a metadata dictionary from all relevant runtime details.

        Returns:
            Dictionary containing experiment metadata.

        """
        meta_data = {
            "circuit_type": "stim",
            "circuit_mapping": _code_to_physical(self.layout, self.framework),
            "stabilizer_string": self.framework.get_ancilla_to_stabilizer_map(),
            "total_round": self.total_round,
            "num_of_shots": self.num_of_shots,
            "distance": self.distance,
        }

        return meta_data


class StimSurfaceCodeMemory:
    """Stim experiment for surface code logical memory simulation.

    Args:
        distance: Distance of the surface code.
        initial_state: Ideal logical state after the first QEC cycle.
        stabilizer_type: Stabilizer type of the surface code.
        experiment: Surface code experiment to simulate, "memory" or one of the stability variants: "stability_z",
            "stability_x", "half_stability_z", or "half_stability_x".

    """

    def __init__(
        self,
        distance: int,
        initial_state: Literal["0", "1", "+", "-"] = "0",
        stabilizer_type: str | SurfaceStabilizerType = SurfaceStabilizerType.CSS,
        experiment: str | SurfaceExperimentType | None = SurfaceExperimentType.MEMORY,
    ) -> None:
        """Initializes the simulator."""
        self.surface_framework = SurfaceFramework(
            distance=distance,
            initial_state=initial_state,
            stabilizer_type=stabilizer_type,
            experiment=experiment,
        )
        """The surface code experiment the circuits are sampled from."""
        self.distance: int = distance
        self.initial_state: str = initial_state
        self.analysis_framework = SurfaceCodeAnalysisFramework.for_surface_framework(self.surface_framework)
        """Decodes the sampled results, with the circuits of ``surface_framework``."""
        self.experiment = self.analysis_framework.experiment
        self.simulation_result: ResultArrays = {}
        self.cycles: list[int] = []
        self.layout: CircuitLayout | None = None
        self.reset_ancilla: bool | None = None
        self.num_of_shots: int = 1000
        """Number of shots sampled per cycle count in the last :meth:`run`."""

    def run(
        self,
        total_round: int,
        layout: CircuitLayout,
        reset_ancilla: bool = True,
        num_of_shots: int = 1000,
        sampler_seed: int | None = None,
        *,
        error_metrics: ErrorMetrics | None = None,
        noise_model: NoiseModel | None = None,
    ) -> None:
        """Run logical memory simulation in stim.

        Args:
            total_round: Largest number of QEC cycles. The simulation sweeps the QEC cycle counts 2 to
                ``total_round``.
            layout:
                Defining how framework qubit indices are mapped onto the physical qubit topology for optimal execution.
            reset_ancilla: True, if ancilla is being reset after each QEC cycle.
            num_of_shots: Number of repetition of the same experiment.
            sampler_seed: Optionally, seed the stim sampler to make the results more deterministic. They may still vary
                across stim versions and machines.
            error_metrics: Error metrics to build the noise model from. Exclusive with ``noise_model``.
            noise_model: Noise model to add to the circuit. Exclusive with ``error_metrics``.

        Raises:
            ValueError: If ``layout`` is empty, or if both or neither of ``error_metrics`` and ``noise_model`` are
                given.

        """
        if layout.is_empty():
            raise ValueError("You need a valid layout for simulation.")
        cycles = list(range(2, total_round + 1))
        circuits = generate_noisy_circuits(
            self.surface_framework,
            resolve_noise_model(error_metrics, noise_model, generate_noise_model),
            layout,
            cycles,
            reset_ancilla=reset_ancilla,
        )
        num_ancilla = self.surface_framework.number_ancilla()
        num_data = len(self.surface_framework.data_index_to_coords)
        self.simulation_result = {
            cycle_count: split_surface_measurements(
                circuit.compile_sampler(seed=sampler_seed).sample(shots=num_of_shots), num_ancilla, num_data
            )
            for cycle_count, circuit in circuits.items()
        }
        self.layout = layout
        self.reset_ancilla = reset_ancilla
        self.num_of_shots = num_of_shots
        self.cycles = cycles

    def get_results(self) -> ResultArrays:
        """Get simulation result.

        Returns:
            A dictionary with QEC cycle count as the keys and results as values.

        """
        return self.simulation_result

    def analyze(self, *, error_metrics: ErrorMetrics | None = None, noise_model: NoiseModel | None = None) -> None:
        """Analyze the simulation results.

        Args:
            error_metrics: Error metrics to build the decoding noise model from. Exclusive with ``noise_model``.
            noise_model: Noise model to decode with. Exclusive with ``error_metrics``.

        Raises:
            ValueError: If the simulation has not been run yet, or if both or neither of ``error_metrics`` and
                ``noise_model`` are given.

        """
        if self.simulation_result is None or self.layout is None or self.reset_ancilla is None:
            raise ValueError(
                "None value encountered in the arguments, analysis is not possible. "
                f"Current Args: {self.layout}, {self.reset_ancilla}, {self.simulation_result}"
            )
        self.analysis_framework.analyze(
            results=self.simulation_result,
            layout=self.layout,
            reset_ancilla=self.reset_ancilla,
            error_metrics=error_metrics,
            noise_model=noise_model,
        )

    def plot_all(self) -> None:
        """Plot simulation results with the analysis framework.

        The figures are drawn but not returned.
        """
        self.analysis_framework.plot_all(layout_map=_code_to_physical(self.layout, self.surface_framework))

    def create_meta(self) -> dict[str, Any]:
        """Construct a metadata dictionary from all relevant runtime details.

        Returns:
            Dictionary containing experiment metadata.

        """
        meta_data = {
            "circuit_type": "stim",
            "circuit_mapping": _code_to_physical(self.layout, self.surface_framework),
            "stabilizer_string": self.surface_framework.get_ancilla_to_stabilizer_map(),
            "cycles": self.cycles,
            "num_of_shots": self.num_of_shots,
            "distance": self.distance,
        }

        return meta_data


class StimSurfaceCodeStability(StimSurfaceCodeMemory):
    """Stim experiment for surface code logical stability simulation.

    Args:
        distance: Distance of the surface code.
        initial_state: Ideal logical state after the first QEC cycle.
        experiment: Type of stability experiment.

    """

    def __init__(
        self,
        distance: int,
        initial_state: Literal["0", "1", "+", "-"] = "+",
        experiment: SurfaceExperimentType = SurfaceExperimentType.STABILITY_Z,
    ) -> None:
        """Initializes the simulator."""
        super().__init__(distance=distance, initial_state=initial_state, experiment=experiment)
