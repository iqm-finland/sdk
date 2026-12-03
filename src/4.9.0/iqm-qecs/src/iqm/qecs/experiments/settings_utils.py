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

"""Handling compilation settings for the error model calculation."""

import dataclasses
import logging
from typing import cast

from exa.common.data import Parameter, Setting, SettingNode
from exa.common.errors import NotFoundError
from exa.common.qcm_data import ChipTopology
from exa.core.experiment_definitions import ReadoutMode
from exa.core.multistate_classifier import CLASSIFIERS, add_classifier_to_settings
from iqm.cpc.core.observation.observation_handler import ObservationHandler
from iqm.station_control.client.qon import (
    Locus,
    QONCharacterization,
    QONGateMetric,
    Suffixes,
    locus_str_to_locus,
    locus_to_locus_str,
)

logger = logging.getLogger(__name__)

_Qubit = str
"""Name of the qubit"""

_Gate = str
"""Gate name, e.g. ``"prx"``, ``"measure"``, ``"cz"``, ``"move"``."""

_GateImplementation = str
"""Gate implementation name, e.g. ``"constant"``, ``"fast_constant"``."""


@dataclasses.dataclass
class GateSpec:
    """GateSpec contains everything that :func:`add_fidelities_to_settings` requires to fetch an observation
    via QON and to map it to a Parameter in a SettingsTree.
    """

    name: _Gate
    """Gate name, e.g. ``"prx"``, ``"measure"``, ``"cz"``, ``"move"``."""

    metric: str
    """Metric name, both as the QON observation key's ``metric`` and the ``Parameter`` name stored
    in the settings tree, e.g. ``"fidelity"``, ``"qndness"``."""

    label: str
    """Human-readable ``Parameter`` label suffix, e.g. ``"PRX Fidelity"``."""

    metric_label: str
    """Human-readable metric name for the missing-observation warning, e.g. ``"PRX gate fidelities"``."""

    experiments: list[str]
    """EXA experiment name(s) to suggest running when an observation is missing."""

    method: str
    """Calibration method name used to build the QON observation key, e.g. ``"rb"``, ``"irb"``."""

    suffixes: Suffixes = dataclasses.field(default_factory=dict)
    """Extra QON key suffixes, if any (e.g. MOVE's ``n_interleaved_gates``)."""


DEFAULT_GATE_TABLE: tuple[GateSpec, ...] = (
    GateSpec(
        name="prx",
        method="rb",
        metric="fidelity",
        label="PRX Fidelity",
        metric_label="PRX gate fidelities",
        experiments=["RBXGate", "RBSXGate"],
        suffixes={"par": "d2"},
    ),
    GateSpec(
        name="measure",
        method="rrc",
        metric="qndness",
        label="QNDness",
        metric_label="QNDness observations",
        experiments=["ReadoutRandomizedCorrelations"],
    ),
    GateSpec(
        name="cz",
        method="irb",
        metric="fidelity",
        label="CZ Fidelity",
        metric_label="CZ gate fidelities",
        experiments=["IRBCZGate"],
        suffixes={"par": "d2"},
    ),
    GateSpec(
        name="move",
        method="irb",
        metric="fidelity",
        label="Double MOVE Fidelity",
        metric_label="MOVE gate fidelities",
        experiments=["IRBDoubleMOVE"],
        suffixes={"n_interleaved_gates": "2"},
    ),
)
"""Per-gate metadata used to fetch gate implementation specific fidelity
observations for the gates to add them to a settings tree consumed by `add_fidelities_to_settings`."""


def _format_missing(entries: set[tuple[Locus, _GateImplementation]]) -> str:
    """Groups ``(locus, implementation)`` pairs by implementation, so each implementation name is
    stated once, followed by every locus missing it.
    """
    grouped: dict[_GateImplementation, list[str]] = {}
    for locus, implementation in entries:
        grouped.setdefault(implementation, []).append(locus_to_locus_str(locus))
    return "; ".join(
        f"{sorted(loci)} (implementation={implementation})" for implementation, loci in sorted(grouped.items())
    )


def add_fidelities_to_settings(
    settings: SettingNode,
    handler: ObservationHandler,
    qubits: list[_Qubit],
    qubit_pairs: list[tuple[_Qubit, _Qubit]],
    default_implementation: bool = True,
    override: bool = False,
    gate_table: tuple[GateSpec, ...] = DEFAULT_GATE_TABLE,
) -> None:
    """Load fidelity observations of gate implementations into the setting tree.

    Stores them under ``characterization.gate_properties``, for every gate in ``gate_table`` (default
    :data:`DEFAULT_GATE_TABLE`) that's configured on this chip. Modifies ``settings`` in place.

    Args:
        settings: Full setting tree.
        handler: Observation handler with global loading rules.
        qubits: Only fetch single-qubit gate observations for loci within this set of qubits.
        qubit_pairs: Only fetch two-qubit gate observations for loci within this set of qubit pairs.
        default_implementation: If True, only fetch metrics for each locus's current default
            implementation. If False, fetch metrics for every implementation configured for each
            gate/locus.
        override: If True, overwrite any calibration entry already present in ``settings``. If
            False (default), only fill in entries that are missing.
        gate_table: A list of gate specifications to load gate implementation specific fidelity observations for.

    """
    allowed_loci = {frozenset((qubit,)) for qubit in qubits} | {frozenset(pair) for pair in qubit_pairs}

    # entries[gate]: (locus, implementation, qon_keys). qon_keys has one entry per distinct locus ordering.
    entries: dict[_Gate, list[tuple[Locus, _GateImplementation, list[str]]]] = {spec.name: [] for spec in gate_table}

    for gate in gate_table:
        for locus_path in settings.get_locus_node_paths_for(gate.name):
            _, implementation, locus_str = locus_path.split(".")
            locus = locus_str_to_locus(locus_str)
            if frozenset(locus) not in allowed_loci:
                continue
            if default_implementation and implementation != settings.get_default_implementation_name(gate.name, locus):
                continue

            # FIXME The locus order is not well defined, so try both QBi__QBj and QBj__QBi.
            orderings = list(dict.fromkeys([locus, locus[::-1]]))
            qon_keys = [
                str(
                    QONGateMetric(
                        method=gate.method,
                        gate=gate.name,
                        implementation=implementation,
                        locus_str=locus_to_locus_str(ordering),
                        metric=gate.metric,
                        suffixes=gate.suffixes,
                    )
                )
                for ordering in orderings
            ]
            entries[gate.name].append((locus, implementation, qon_keys))

    all_qon_keys = [key for gate_entries in entries.values() for entry in gate_entries for key in entry[2]]
    handler.add_observations(all_qon_keys, load=True)

    missing: dict[_Gate, set[tuple[Locus, _GateImplementation]]] = {spec.name: set() for spec in gate_table}
    settings_to_add: list[tuple[list[Setting], str]] = []
    for gate in gate_table:
        for locus, implementation, qon_keys in entries[gate.name]:
            path = f"characterization.gate_properties.{gate.name}.{implementation}.{locus_to_locus_str(locus)}"
            existing = settings.find_by_name(f"{path}.{gate.metric}")
            if override or not (existing and existing.value):
                # FIXME The locus order is not well defined, so try both QBi__QBj and QBj__QBi.
                value = next(
                    (v for qon_key in qon_keys if (v := handler.get_value(qon_key)) is not None),
                    1.0,
                )
                param = Parameter(name=gate.metric, label=f"{' '.join(locus)} {gate.label}")
                settings_to_add.append(([Setting(param, value)], path))
                if value >= 1.0:
                    missing[gate.name].add((locus, implementation))

    for settings_for_path, path in settings_to_add:
        settings.add_for_path(settings_for_path, path=path)

    for gate in gate_table:
        if not missing[gate.name]:
            continue
        logger.warning(
            f"Missing {gate.metric_label} for: {_format_missing(missing[gate.name])}. Please measure"
            f" them, using {' or '.join(f'`{experiment}`' for experiment in gate.experiments)}! For now, replacing"
            f" with 1.0 to avoid errors."
        )


def add_init_errors_to_settings(settings: SettingNode, handler: ObservationHandler, qubits: list[_Qubit]) -> None:
    """Store qubit initialization errors in the setting tree under ``characterization.model.{qubit}.init_error``.

    Loads the SSRO observation measured with the qubit's default ``measure`` implementation both as herald and as
    final measurement. Qubits without the observation get ``None``. Modifies ``settings`` in place.

    Args:
        settings: Full setting tree.
        handler: Observation handler with global loading rules.
        qubits: All qubits for which to get the initialization error.

    """
    obs_names: dict[_Qubit, str] = {}
    for qubit in qubits:
        if (
            existing := settings.find_by_name(f"characterization.model.{qubit}.init_error")
        ) and existing.value is not None:
            continue
        measure = f"measure.{settings.get_default_implementation_name('measure', (qubit,))}"
        obs_names[qubit] = str(
            QONCharacterization(
                component=qubit, quantity="init_error", suffixes={"herald": measure, "measure": measure}
            )
        )

    handler.add_observations(list(obs_names.values()), load=True)

    missing = []
    for qubit, obs_name in obs_names.items():
        value = handler.get_value(obs_name)
        if value is None:
            missing.append(qubit)
        param = Parameter(name="init_error", label=f"{qubit} Initialization Error")
        settings.add_for_path([Setting(param, value)], path=f"characterization.model.{qubit}")

    if missing:
        logger.warning(
            f"Qubits {missing} are missing init_error observations. Please measure them using the SSRO experiment"
            f" with heralding. For now, the error model assumes perfect initialization."
        )


def check_coherence_settings(settings: SettingNode, qubits: list[str]) -> None:
    """Check if all qubits have coherence times. If any are missing, assigns 40us T1 and 10us T2.

    Modifies ``settings`` in place.

    Args:
        settings: Full setting tree.
        qubits: All qubits for which to check the coherence times.

    """
    t1_missing = []
    t2_missing = []

    for qubit in qubits:
        if not settings.characterization.model[qubit].t1_time.value:
            t1_missing.append(qubit)
            settings.characterization.model[qubit].t1_time = 40e-6
        if not settings.characterization.model[qubit].t2_time.value:
            t2_missing.append(qubit)
            settings.characterization.model[qubit].t2_time = 10e-6

    if t1_missing:
        logger.warning(
            f"Qubits {t1_missing} are missing T1 observations. Please measure them! For now, replacing"
            f" with the default 40us to avoid errors."
        )
    if t2_missing:
        logger.warning(
            f"Qubits {t2_missing} are missing T2 observations. Please measure them! For now, replacing"
            f" with the default 10us to avoid errors."
        )


def check_gate_properties(settings: SettingNode, qubits: list[str]) -> None:
    """Check if all qubits have gate properties. If any are missing, assigns default values.

    Modifies ``settings`` in place.

    Args:
        settings: Full setting tree.
        qubits: All qubits for which to check the gate properties.

    """
    missing_measure = set()
    missing_measure_f = set()
    for qubit in qubits:
        try:
            measure_properties = settings.get_gate_properties_for_locus("measure", qubit)
        except NotFoundError:
            measure_properties = None

        if measure_properties is not None:
            g_error = cast(Setting, measure_properties["single_shot_01_error"]).value
            e_error = cast(Setting, measure_properties["single_shot_10_error"]).value
            if not g_error:
                missing_measure.add(qubit)
                measure_properties.single_shot_01_error = 0.01
            if not e_error:
                missing_measure.add(qubit)
                measure_properties.single_shot_10_error = 0.01

        try:
            measure_fidelity_properties = settings.get_gate_properties_for_locus("measure_fidelity", qubit)
        except NotFoundError:
            measure_fidelity_properties = None

        if measure_fidelity_properties is not None:
            g_error = cast(Setting, measure_fidelity_properties["single_shot_01_error"]).value
            e_error = cast(Setting, measure_fidelity_properties["single_shot_10_error"]).value
            if not g_error:
                missing_measure_f.add(qubit)
                measure_fidelity_properties.single_shot_01_error = 0.01
            if not e_error:
                missing_measure_f.add(qubit)
                measure_fidelity_properties.single_shot_10_error = 0.01

    if missing_measure:
        logger.warning(
            f"Qubits {list(missing_measure)} are missing 01 and/or 10 errors of the 'measure' operation. Please measure"
            f" them using the SSRO experiment with `options.used_measure_operations['terminal'] = 'measure'`."
            f" Replacing with the default 0.01 to avoid errors."
        )
    if missing_measure_f:
        logger.warning(
            f"Qubits {list(missing_measure_f)} are missing 01 and/or 10 errors of the 'measure_fidelity' operation."
            f" Please measure them using the SSRO experiment with "
            f"`options.used_measure_operations['terminal'] = 'measure_fidelity'`."
            f" Replacing with the default 0.01 to avoid errors."
        )


def add_qec_error_model_observations(
    settings: SettingNode,
    handler: ObservationHandler,
    chip_topology: ChipTopology,
    qubits: list[_Qubit],
) -> None:
    """Load every observation the QEC error model needs into the settings tree, filling gaps with defaults.

    Modifies ``settings`` in place.

    Args:
        settings: Full setting tree.
        handler: Observation handler with global loading rules.
        chip_topology: Topology of the chip.
        qubits: Qubits used by the experiment.

    """
    pairs: list[tuple[_Qubit, _Qubit]] = list(chip_topology.coupler_to_components.values())  # type: ignore[arg-type]
    add_fidelities_to_settings(settings, handler, qubits, pairs)
    add_init_errors_to_settings(settings, handler, qubits)
    check_coherence_settings(settings, qubits)
    check_gate_properties(settings, qubits)


def add_leakage_classifier(
    settings: SettingNode, qubits: list[_Qubit], classifier: str, readout_mode: str, measure_gate_name: str
) -> None:
    """Add the three-state classifier to the settings tree.

    Modifies ``settings`` in place.

    Args:
        settings: Full setting tree.
        qubits: Qubits to classify.
        classifier: Classifier name, a key of :data:`CLASSIFIERS`.
        readout_mode: The experiment's readout mode.
        measure_gate_name: The name of the measurement gate.

    Raises:
        ValueError: If ``measure_gate_name`` is not ``"measure"``, or ``readout_mode`` is neither
            ``"single_shot"`` nor ``"complex"``, so it yields no IQ data for the classifier.

    """
    if measure_gate_name != "measure":
        raise ValueError(f"Leakage detection requires the measure gate to be 'measure', got {measure_gate_name}. ")
    if readout_mode not in (ReadoutMode.SINGLE_SHOT.value, ReadoutMode.COMPLEX.value):
        raise ValueError(f"Leakage detection requires readout_mode 'single_shot' or 'complex', got {readout_mode}.")
    add_classifier_to_settings(settings, qubits, measure_gate_name, CLASSIFIERS[classifier])
