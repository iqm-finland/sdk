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

"""Calibration and noise model of a run, from the settings of the run, for the noise of its circuits."""

from collections.abc import Sequence

from exa.common.qcm_data import ChipTopology
from iqm.qecs.error_model.noise_model import NoiseModel, resolve_noise_model
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.noisy_circuit import get_noise_model, stores_layer_durations
from iqm.station_control.interface.models import RunDefinition


def get_run_noise_model(
    run_definition: RunDefinition,
    group: Sequence[str],
    chip_topology: ChipTopology | None,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
) -> NoiseModel:
    """Get the noise model of a run, for one qubit group.

    Args:
        run_definition: Run definition of the run, carrying the settings and the compiled circuits.
        group: Physical qubits the circuits were executed on, in the order of the Stim qubit indices.
        chip_topology: Topology of the chip, see :meth:`.ErrorMetrics.from_run_definition`. Unused if
            ``error_metrics`` or ``noise_model`` is given.
        error_metrics: Error metrics to build the noise model from, with :func:`.get_noise_model`. Exclusive with
            ``noise_model``. If neither is given, the calibration comes from the settings of the run, see
            :meth:`.ErrorMetrics.from_run_definition`.
        noise_model: Noise model to use as is. Exclusive with ``error_metrics``.

    Returns:
        The noise model, to pass to :func:`.get_noisy_circuit`. Empty for a run recorded before the layer durations
        were stored, whose stored noisy circuits already carry the noise.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or if either is given for a run
            recorded before the layer durations were stored, whose stored noisy circuits cannot take it.

    """
    if not stores_layer_durations(run_definition):
        if error_metrics is not None or noise_model is not None:
            raise ValueError(
                "The run was recorded before the layer durations were stored and uses its stored noisy circuits, so "
                "it cannot take error_metrics or noise_model."
            )
        return NoiseModel([])
    if error_metrics is None and noise_model is None:
        error_metrics = ErrorMetrics.from_run_definition(run_definition, group, chip_topology)
    return resolve_noise_model(error_metrics, noise_model, get_noise_model)
