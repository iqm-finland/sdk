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

"""Run QEC experiment with Stim."""

from collections.abc import Sequence
from copy import deepcopy
import datetime
import logging
from typing import Any
import uuid

import numpy as np
import xarray as xr

from exa.common.data import SettingNode
from exa.common.qcm_data import ChipTopology
from exa.common.sweep import Sweeps
from exa.core import (
    AnalyzeResult,
    Experiment,
    ParallelGroup,
    PlotDefinition,
)
from exa.core.experiment.experiment import InputType
from exa.core.experiment.utils.sweep_utils import DefaultSweepOptions
from iqm.cpc.compiler.standard_stages import apply_move_gate_phase_corrections
from iqm.cpc.core.config import ComponentGrouping, Components
from iqm.cpc.core.run_result import RunResult
from iqm.qecs.compiler.passes.job_creation_passes import stim_circuits_to_run_definition
from iqm.qecs.compiler.stages import _DEFAULT_STIM_STAGES
from iqm.qecs.decoders import Decoder, DecoderType, get_decoder_instances
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.qpu_metrics import ErrorMetrics
from iqm.qecs.experiments.analysis_helpers.calibration import get_run_noise_model
from iqm.qecs.experiments.analysis_helpers.exa_plots import (
    exa_plot_detection_probabilities,
    exa_plot_logical_error_probabilities,
)
from iqm.qecs.experiments.analysis_helpers.post_process import (
    DETECTION_PROBABILITY,
    LOGICAL_ERRORS,
    OBSERVABLE_INDEX,
    RAGGED_OBSERVABLE_INDEX,
    add_detections_and_logical_errors,
    add_f_states,
    add_logical_error_probability,
    get_locus_prefix,
)
from iqm.qecs.experiments.settings_utils import (
    add_fidelities_to_settings,
    add_leakage_classifier,
    add_qec_error_model_observations,
)
from iqm.qecs.experiments.simulate_glue import simulate_all_groups
from iqm.qecs.parameters import DETECT_LEAKAGE, QECExperimentOptions
from iqm.station_control.interface.models.jobs_new import TimelineEntry

logger = logging.getLogger(__name__)


def analyze_exa_qec_experiment(  # noqa: PLR0913
    group: Sequence[str],
    run_result: RunResult,
    data_color: xr.Dataset,
    chip_topology: ChipTopology,
    decoders: Sequence[str | DecoderType] = (DecoderType.PYMATCHING,),
    custom_decoders: dict[str, Decoder] | None = None,
    confidence: float = 0.95,
    *,
    error_metrics: ErrorMetrics | None = None,
    noise_model: NoiseModel | None = None,
    post_select_leakage: bool = False,
) -> AnalyzeResult:
    """Basic analysis for the base class QEC Stim Experiment.

    Please write your own analysis if doing something specific, but feel free to copy or reuse code from here.

    Extract the Stim circuit corresponding to the given sweep spot from the run result. Order measured data according
    to the order in the Stim circuit. Then, use `stim.Circuit.compile_m2d_converter` to convert them to detection events
    and observable flip events. Use the provided decoder to decode with the Detector Error Model also compiled from the
    circuit via Stim.

    Add all the data to the dataset, that is, detection events, observable flips, logical errors, detection
    event fraction, logical error probability and its lower and upper confidence-interval half-widths from the
    posterior Beta distribution (see :func:`.logical_error_probability_stats`).

    Finally, if there has been a sweep of any kind, add logical error probability vs sweeps plot. Always add a plot of
    detection event fraction, matched to qubits via coords in the stim Circuit. If there have been sweeps, use the last
    circuit by default for plotting of detection event fraction.

    Args:
        group: Physical qubits.
        run_result: Full run result.
        data_color: Dataset with data corresponding only to the group selected.
        chip_topology: Topology of the chip, for the calibration of the run, see
            :meth:`.ErrorMetrics.from_run_definition`.
        decoders: Sequence of decoder name strings or :class:`~iqm.qecs.decoders.DecoderType`
            enum members. Names are resolved against ``custom_decoders`` first, then against built-in
            decoders (:class:`~iqm.qecs.decoders.DecoderType`).
            Defaults to ``(DecoderType.PYMATCHING,)``.  Each decoder is used for decoding and
            the results are stacked along a ``"decoder"`` dimension in the resulting dataset.
            Pass an empty sequence (e.g. ``[]``) to skip decoding entirely.
        custom_decoders: Optional dict mapping decoder name to :class:`~iqm.qecs.decoders.Decoder` instances
            providing custom decoder implementations.  A decoder name in ``decoders`` is first
            looked up as a key in this dict; if not found, it is resolved as a built-in decoder.
        confidence: Size of the confidence interval for the posterior distribution for the logical error probability
            given the data, used to calculate low and high error bars.
        error_metrics: Error metrics to build the noise model of the circuits from, applied to every group.
            Exclusive with ``noise_model``. If neither is given, the noise
            model is built from the calibration in the settings of the run, see :func:`.get_run_noise_model`.
        noise_model: Noise model of the circuits, applied to every group. Exclusive with ``error_metrics``.
        post_select_leakage: Whether to leave out every shot in which any qubit read the F state from the detection
            event fractions and logical error probabilities. Needs a run with ``detect_leakage`` on hardware.

    Returns:
        Full analyze result.

    Raises:
        ValueError: If both ``error_metrics`` and ``noise_model`` are given, or either for a run recorded before
            the layer durations were stored.

    """
    analyze_result = AnalyzeResult(run_result=run_result)

    prefix = get_locus_prefix(group, run_result)
    resolved_decoders = get_decoder_instances(decoders, custom_decoders)

    detect_leakage: bool = bool(run_result.run_definition.options.get(DETECT_LEAKAGE.name, False))
    simulated: bool = "simulator" in run_result.run_definition.additional_run_properties
    if detect_leakage and not simulated:
        data_color = add_f_states(group, run_result)

    noise_model = get_run_noise_model(
        run_result.run_definition, group, chip_topology, error_metrics=error_metrics, noise_model=noise_model
    )
    add_detections_and_logical_errors(
        tuple(group),
        run_result,
        data_color,
        resolved_decoders,
        prefix,
        analyze_result,
        noise_model,
        post_select_leakage,
    )
    add_logical_error_probability(analyze_result, prefix, confidence)

    analyze_result.plots[f"{prefix}_{DETECTION_PROBABILITY.name}"] = PlotDefinition(
        exa_plot_detection_probabilities, {"group": group, "locus_string": prefix}
    )

    errors = analyze_result.dataset.get(f"{prefix}_{LOGICAL_ERRORS.name}")
    if (
        errors is not None
        and RAGGED_OBSERVABLE_INDEX.name in errors.dims
        and len(errors[OBSERVABLE_INDEX.name].values) > len(np.unique(errors[OBSERVABLE_INDEX.name].values))
    ):
        # a sweep has been done, plot the logical error probabilities
        analyze_result.plots[f"{prefix}_{LOGICAL_ERRORS.name}"] = PlotDefinition(
            exa_plot_logical_error_probabilities, {"locus_string": prefix}
        )

    return analyze_result


class StimQECExperimentOptions(QECExperimentOptions):
    """Experiment options for StimQECExperiment."""

    reset_ancilla: bool = False
    """If set, the ancilla resets are kept as real resets. If not set, the compiler converts each reset into a
    conditional flip and folds it into the detectors and observables instead."""

    force_ragged_data: bool = True
    """Always produce ragged data, indexed by readout trigger, which the QEC post-processing expects."""


class StimQECExperiment(Experiment):
    """Experiment subclass serving as a base class for defining Experiments where the circuit generation function
    outputs quantum error correction experiment circuits in the Stim format.

    Compile all Stim circuits to TimeBox and then to Playlist, run the experiment. In post-processing and analysis,
    find the detector and observable flip events and decode.
    """

    name = "stim_qec_experiment"
    default_label = "Stim QEC Experiment"
    options: StimQECExperimentOptions
    """Experiment options in effect for this instance."""
    default_options = StimQECExperimentOptions()
    default_analyze_function = staticmethod(analyze_exa_qec_experiment)
    parallel_group = ParallelGroup.COLORED_GROUPS

    def update_settings(self, qubits: list[str], couplers: list[str], settings: SettingNode) -> None:
        """Add all the useful info to the circuit.

        Sets ``remove_reset`` in the stim compilation stage based on the ``reset_ancilla`` option.
        Sets ``dynamical_decoupling`` in the stim to timebox stage based on the option of the same name.
        Adds three-state classifier settings when ``detect_leakage`` is set.
        Sets ``terminal_measure_gate_name`` in the stim to timebox stage based on the
        ``used_measure_operations["terminal"]`` option.

        Args:
            qubits: Qubits of the experiment.
            couplers: Couplers of the experiment.
            settings: Settings tree to update, modified in place.

        """
        if self.options.detect_leakage:
            add_leakage_classifier(
                settings,
                qubits,
                self.options.classifier,
                self.options.readout_mode,
                self.options.used_measure_operations["terminal"],
            )
        add_qec_error_model_observations(settings, self.observation_handler, self.chip_topology, qubits)
        settings.stages.schedule_resolution.build_playlist_and_merge_contexts.ignore_input_components = True
        settings.stages.stim_stage.transpile_stim_to_iqm.remove_reset = not self.options.reset_ancilla
        settings.stages.stim_stage.stim_to_timebox.dynamical_decoupling = self.options.dynamical_decoupling
        settings.stages.stim_stage.stim_to_timebox.terminal_measure_gate_name = self.options.used_measure_operations[
            "terminal"
        ]

    def update_compilation_context(
        self, context: dict[str, Any], components: ComponentGrouping, settings: SettingNode
    ) -> None:
        """Add missing fidelities to ``settings``.

        Only add an entry when it isn't present. Calibration observation can be missing when user overrides a gate's
        default implementation and provides the settings tree manually to the experiment. Covers all qubits and
        couplers of the chip.

        Args:
            context: Compilation context, unused.
            components: Component grouping of the experiment, unused.
            settings: Settings tree to update, modified in place.

        """
        pairs: list[tuple[str, str]] = list(self.chip_topology.coupler_to_components.values())  # type: ignore[arg-type]
        qubits = list(self.chip_topology.qubits_sorted)
        add_fidelities_to_settings(settings, self.observation_handler, qubits, pairs)

    def setup_additional_init_properties(self) -> None:
        """Change the input_type and add needed stages.

        It is done here and not at the class definition, because we actually want the TimeBox set up for the compiler,
        as the stim passes output TimeBoxes directly.
        """
        self.input_type = InputType.CIRCUIT
        self.circuit_stages = deepcopy(_DEFAULT_STIM_STAGES)

        self.compiler.circuit_stages.extend(self.circuit_stages)
        if hasattr(self.compiler.stages.pulse_stages, "schedule_stage"):
            self.compiler.stages.pulse_stages.schedule_stage.add_passes(apply_move_gate_phase_corrections, index=0)
        if hasattr(self.compiler.final_stages, "job_creation"):
            self.compiler.final_stages.job_creation.add_passes(stim_circuits_to_run_definition)

    def process_run_components(
        self,
        components: ComponentGrouping,
        settings: SettingNode | None = None,
    ) -> tuple[ComponentGrouping, list[str] | dict[str, list[str]]]:
        """Process `components` and `subscribed_components` inputs given by the user into runnable components.

        Args:
            components: The components given as the run argument by the user.
            settings: Settings to set before sweeping. Defaults to `None` if settings are not needed to process run
                components.

        Returns:
            Processed run components and the subscribed_components.

        """
        if not components:
            components = ComponentGrouping(
                list(self.chip_topology.qubits) + list(self.chip_topology.computational_resonators)
            )

        return components, self.options.subscribed_components or components.flatten()

    def simulate(  # noqa: PLR0913
        self,
        components: Components | None = None,
        default_sweep_ranges: DefaultSweepOptions | None = None,
        sweeps: Sweeps | None = None,
        settings: SettingNode | None = None,
        run_id: uuid.UUID | None = None,
        context: dict[str, Any] | None = None,
        simulator: str = "stim",
        *,
        error_metrics: ErrorMetrics | None = None,
        noise_model: NoiseModel | None = None,
    ) -> Experiment:
        """Simulate the experiment to get results.

        The run result is appended to :attr:`run_results`.

        Args:
            components: The names of the "computational" components for the experiment. Typically, this means
                the qubits that are involved in the playlist generation, but in specific experiments this could be
                anything else as well (e.g. the couplers or some combination of the couplers and qubits).
                The components can be given as a flat list, a grouped list (list of tuples) or as an already
                partitioned list (i.e. "color groups") of lists of tuples.
            default_sweep_ranges: New ranges for the default sweeps. These values replace the `sweep.options` defined
                in the sweeps in `self.get_default_sweeps`.
            sweeps: Additional user-defined sweeps.
            settings: All settings to set before sweeping.
                By default, uses the return value of :meth:`get_settings` when called without arguments.
            run_id: Run ID. Added automatically if not specified.
            context: Optional custom Compiler context.
            simulator: Simulator to use, defaults to "stim". It needs to be able to accept "stim.Circuit" as input.
            error_metrics: Error metrics to build the noise model of the circuits from, applied to every group.
                Exclusive with ``noise_model``. If neither is given, the
                noise model is built from the calibration in the settings of the run, see :func:`.get_run_noise_model`.
            noise_model: Noise model of the circuits, applied to every group. Exclusive with ``error_metrics``.

        Returns:
            self.

        Raises:
            ValueError: If both ``error_metrics`` and ``noise_model`` are given.

        """
        # TODO Try running only some compiler stages when simulating.
        exp_definition = self.create(
            components=components,
            default_sweep_ranges=default_sweep_ranges,
            sweeps=sweeps,
            settings=settings,
            context=context,
        )
        run_definition = exp_definition.run_definition
        if run_definition.sweep_definition.sweeps:
            logger.warning(
                "Adding software sweeps to simulation does not modify the circuit, but simply creates "
                "the correct dataset structure, filling it with identically generated simulations."
            )
        begin_timestamp = datetime.datetime.now()
        logger.info("Simulation started at %s, simulator=%s", begin_timestamp, simulator)
        sweep_results = simulate_all_groups(
            run_definition, self.chip_topology, simulator, error_metrics=error_metrics, noise_model=noise_model
        )
        end_timestamp = datetime.datetime.now()
        logger.info(
            "Simulation finished at %s, runtime: %ss", end_timestamp, (end_timestamp - begin_timestamp).total_seconds()
        )

        run_definition.additional_run_properties["simulator"] = simulator
        simulator_source = f"qecs-{simulator}-simulator"
        run_result, _ = self.compiler.post_process(
            sweep_results,
            context={
                "job_timeline": (
                    TimelineEntry(source=simulator_source, status="begin", timestamp=begin_timestamp),
                    TimelineEntry(source=simulator_source, status="end", timestamp=end_timestamp),
                ),
                "run_definition": run_definition,
            },
        )
        self.run_results.append(run_result)
        return self
