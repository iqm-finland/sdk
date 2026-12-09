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

"""Simulate mock data with Stim."""

import numpy as np
import stim

from exa.common.qcm_data import ChipTopology
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.calibration import get_run_noise_model
from iqm.qecs.experiments.analysis_helpers.noisy_circuit import get_noisy_circuit
from iqm.station_control.interface.models import RunDefinition, SweepResults


def simulate_with_stim(circuit: stim.Circuit, repetitions: int) -> np.ndarray:
    """Sample measurements from the circuit with stim.

    Args:
        circuit: Circuit to simulate.
        repetitions: Number of repetitions/shots.

    Returns:
        Sampled measurements.

    """
    sampler = circuit.compile_sampler()
    samples = sampler.sample(repetitions)
    return samples


def simulate_for_group(
    group: tuple[str, ...], run_definition: RunDefinition, noise_model: NoiseModel, simulator: str = "stim"
) -> dict[str, list[np.ndarray]]:
    """Simulate measurements for one qubit group.

    Args:
        group: Single qubit group.
        run_definition: Full run definition.
        noise_model: Noise of the circuits, see :func:`.get_noisy_circuit`.
        simulator: Which simulator to use, by default "stim".

    Returns:
        Mapping of return parameters to a list with one entry per soft-sweep point, each a 2D array of shape
        ``(measurements, repetitions)``, where ``measurements`` counts the measurements of that qubit over all
        circuits (hard-sweep spots) in order.

    Raises:
        ValueError: If the return parameters of the run definition are not ``{qubit}__readout.result``.
        NotImplementedError: If ``simulator`` is not ``"stim"``.

    """
    soft_sweeps = run_definition.sweep_definition.sweeps
    total_soft_sweep_points = 1

    # assume soft sweeps don't change the stim circuit
    for sweep in soft_sweeps:
        total_soft_sweep_points *= len(sweep[0].data)

    settings = run_definition.sweep_definition.settings
    repetitions = settings.controllers.options.playlist_repeats.value

    group_return_params = {qubit: f"{qubit}__readout.result" for qubit in group}

    # we are guessing these names for now so check if we guessed correctly
    if not all(param in run_definition.sweep_definition.return_parameters for param in group_return_params.values()):
        raise ValueError(f"Incorrect return parameters for {group}.")

    # dict.from_keys somehow makes too few mutable objects
    samples_ordered = {param: [np.array([])] * total_soft_sweep_points for param in group_return_params.values()}

    for sweep_spot in run_definition.additional_run_properties["noiseless_circuit"]:
        circuit = get_noisy_circuit(run_definition, sweep_spot, group, noise_model)

        if simulator == "stim":
            samples = simulate_with_stim(circuit, repetitions * total_soft_sweep_points)
        else:
            raise NotImplementedError(f"Simulator {simulator} not implemented.")

        meas_index = 0
        for inst in circuit:
            if inst.name in ("M", "MR"):
                qubits = [group[target.qubit_value] for target in inst.targets_copy()]
                for qubit in qubits:
                    qubit_samples = samples[:, meas_index].copy().reshape(total_soft_sweep_points, repetitions)
                    for jdx in range(total_soft_sweep_points):
                        old_vals = samples_ordered[group_return_params[qubit]][jdx]
                        if old_vals.size == 0:
                            new_vals = qubit_samples[None, jdx, :]
                        else:
                            new_vals = np.concatenate([old_vals, qubit_samples[None, jdx, :]])
                        samples_ordered[group_return_params[qubit]][jdx] = new_vals
                    meas_index += 1

    return samples_ordered


def _merge_simulations(
    first: dict[str, list[np.ndarray]], second: dict[str, list[np.ndarray]]
) -> dict[str, list[np.ndarray]]:
    """Merge two simulation results."""
    new = first.copy()

    for key, results in second.items():
        if key not in new:
            new[key] = results
        else:
            for idx, soft_sweep in enumerate(first[key]):
                new_array = np.concatenate([soft_sweep, results[idx]])
                new[key][idx] = new_array

    return new


def simulate_all_groups(
    run_definition: RunDefinition,
    chip_topology: ChipTopology,
    simulator: str = "stim",
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
) -> SweepResults:
    """Simulate the measurements for all groups.

    Args:
        run_definition: Full run definition.
        chip_topology: Topology of the chip, for the calibration of each group, see
            :meth:`.ErrorMetrics.from_run_definition`.
        simulator: Which simulator to use, by default "stim".
        error_metrics: Error metrics to build the noise model of the circuits from, applied to every group.
            Exclusive with ``noise_model``. If neither is given, the noise
            model is built from the calibration in the settings of the run, see :func:`.get_run_noise_model`.
        noise_model: Noise model of the circuits, applied to every group. Exclusive with ``error_metrics``.

    Returns:
        Mapping of return parameters to a list of 1D arrays of length equal to total number of hard sweep points,
        including repetitions.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given.

    """
    groups = [tuple(group) for color in run_definition.additional_run_properties["components"] for group in color]

    all_simulations = [
        simulate_for_group(
            group,
            run_definition,
            get_run_noise_model(
                run_definition, group, chip_topology, error_metrics=error_metrics, noise_model=noise_model
            ),
            simulator,
        )
        for group in groups
    ]

    simulation_results = all_simulations[0]

    if len(all_simulations) > 1:
        for sim in all_simulations[1:]:
            simulation_results = _merge_simulations(simulation_results, sim)

    flat_simulation_results = {}

    for key, results in simulation_results.items():
        flat_results = [res.T.flatten().astype(float) for res in results]
        flat_simulation_results[key] = flat_results

    return flat_simulation_results
