# Copyright 2022 IQM Quantum Computers Oyj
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

"""Circuit twirling API for readout error mitigation.

Provides :class:`TwirlingConfiguration` for controlling twirling behaviour and
:class:`CircuitTwirler` for the full twirl → submit → retrieve lifecycle.

Typical usage::

    from iqm.error_reduction_tools.twirling.twirling_api import CircuitTwirler, TwirlingConfiguration

    config = TwirlingConfiguration(readout_twirl_strategy="LOCAL", seed=42)
    twirler = CircuitTwirler(client, config=config)
    twirler.twirl(circuits).submit(shots=20_000)
    counts = twirler.retrieve_counts()

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
import json
import logging
import math
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID
import warnings

from iqm.error_reduction_tools.twirling.twirling_processors import untwirl_and_sum_counts
from iqm.iqm_client import RunJobTracker
import numpy as np
from qiskit.circuit import QuantumCircuit as QiskitQuantumCircuit
from qrisp import QuantumCircuit as QrispQuantumCircuit  # type: ignore[import-untyped]

from iqm.pulse import Circuit as PulseCircuit

from .twirling_modifiers import randomize_circuit
from ..readout_characterization.topologies import QPUTopology
from ..utils.circuit_utils import TwirledCircuit
from ..utils.job_utils import (
    compile_and_submit,
    deserialize_compiler_context,
    serialize_compiler_context,
    wait_for_results,
)
from ..utils.qiskit_utils import canonicalize_circuit, from_iqm_to_qiskit
from ..utils.readout_twirling_strings import generate_rot_strings
from ..utils.topology_utils import topology_from_qc, uses_move_gates

if TYPE_CHECKING:
    from uuid import UUID

    from iqm.iqm_client import IQMClient
    from iqm.qiskit_iqm.iqm_backend import IQMBackendBase

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class TwirlingConfiguration:
    """Configuration for circuit twirling."""

    readout_twirl_strategy: Literal["LOCAL", "MINIMAL", "HADAMARD", "NONE"] = "LOCAL"
    """Readout-twirling strategy.
    
    Supported values are ``"LOCAL"`` (4 strings, requires topology), ``"MINIMAL"`` (2 strings),
    ``"HADAMARD"`` (up to $2^n$ strings), and ``"NONE"`` to disable readout twirling entirely.
    When ``"NONE"`` is combined with ``circuit_twirling=True``, ``num_twirling_instances`` random
    circuit-twirled variants are generated instead.
    """

    seed: int | None = None
    """RNG seed for reproducibility. ``None`` means non-deterministic."""

    circuit_twirling: bool = True
    """Whether to apply Pauli twirling to two-qubit gates ("Poor Man's Pauli Twirling").
    
    When ``False``, the inserted Pauli rotations on single-qubit gates are suppressed;
    readout twirling (if any) still works.
    """

    num_twirling_instances: int = 20
    """Total number of randomized variants per input circuit when ``circuit_twirling=True``.
    
    This budget is split evenly across the readout-twirling rot-strings (whose count is
    fixed by ``readout_twirl_strategy``) so that every rot-string receives the same
    number of independent Pauli randomizations.

    Reconciliation rules (a warning is emitted whenever the effective count differs
    from the requested one):

    * If ``num_twirling_instances`` is a multiple of the number of rot-strings,
      it is used as-is.
    * If it is not a multiple, it is **rounded up** to the next multiple.
    * If it is **smaller** than the number of rot-strings, the number of rot-strings
      is used (one Pauli randomization per rot-string).

    When ``circuit_twirling=False`` this field is ignored: each rot-string is emitted
    exactly once. Default of 20 follows common Pauli-twirling practice (10–50 instances).
    """


# ---------------------------------------------------------------------------
# Circuit Twirler
# ---------------------------------------------------------------------------

_SUPPORTED_STRATEGIES = frozenset(["LOCAL", "MINIMAL", "HADAMARD", "NONE"])


class CircuitTwirler:
    """Manages the twirl → submit → retrieve lifecycle for readout-twirled circuits.

    Args:
        client: Client instance for connecting to an IQM quantum computer. Used for
            topology look-up (only required for the ``"LOCAL"`` readout-twirling
            strategy), compilation, and job submission.  May be ``None`` when
            the twirler is used purely as a circuit transformer — i.e. when
            calling only :meth:`twirl` (with a non-``LOCAL`` strategy) and
            :meth:`get_twirled_circuits` to drive submission externally.
            Required by :meth:`submit` and by the ``"LOCAL"`` strategy.
        config: Twirling configuration.  Defaults are sensible for most cases.
        compilation_options: Extra key-value pairs passed to the IQM
            compiler context when :meth:`submit` compiles circuits.
            Use this to activate compiler features such as dynamical
            decoupling.  For example::

                compilation_options={"DDStrategy": my_dd_strategy}

    Example — full lifecycle (requires client)::

        twirler = CircuitTwirler(client, config=TwirlingConfiguration(readout_twirl_strategy="LOCAL", seed=42))
        twirler.twirl(circuits).submit(shots=20_000)
        mitigated_counts = twirler.retrieve_counts()

    Example — circuit-twirling-only, no client needed::

        config = TwirlingConfiguration(readout_twirl_strategy="NONE", circuit_twirling=True)
        twirler = CircuitTwirler(config=config)
        randomized = twirler.twirl(circuits).get_twirled_circuits()

    """

    def __init__(
        self,
        client: IQMClient | None = None,
        config: TwirlingConfiguration | None = None,
        compilation_options: dict[str, Any] | None = None,
    ) -> None:
        self._client: IQMClient | None = client
        self._config: TwirlingConfiguration = config or TwirlingConfiguration()
        self._compilation_options: dict[str, Any] | None = compilation_options

        strategy = self._config.readout_twirl_strategy
        if strategy not in _SUPPORTED_STRATEGIES:
            raise ValueError(f"Unsupported twirling strategy '{strategy}'. Supported: {sorted(_SUPPORTED_STRATEGIES)}")

        # Internal state — populated lazily by the lifecycle methods.
        self._input_circuits: list[TwirledCircuit] | None = None
        self._randomized_circuits_per_input: list[list[TwirledCircuit]] | None = None
        self._qubit_to_bit_mappings: list[dict[str, int]] | None = None
        self._qubit_index_to_name_per_input: list[dict[int, str]] | None = None
        self._job: RunJobTracker | None = None
        self._shots_per_circuit: int = 0
        self._untwirled_counts: list[dict[str, float]] | None = None
        self._twirling_skipped: bool = False
        self._twirl_strategy: str | None = None
        # Set only by from_dict: the rotation strings of a run whose circuits are gone but
        # whose job can still be retrieved. See to_dict / from_dict.
        self._restored_rot_strings: list[list[str]] | None = None
        self._compiler_context: dict[str, Any] | None = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def twirl(  # noqa: PLR0912
        self,
        circuits: list[TwirledCircuit | QrispQuantumCircuit | QiskitQuantumCircuit | PulseCircuit],
        *,
        backend: IQMBackendBase | None = None,
    ) -> CircuitTwirler:
        """Convert input circuits to pulse form, generate rotation strings, and randomize.

        Args:
            circuits: Input circuits to twirl.
            backend: IQM Qiskit backend the qiskit and Qrisp circuits were transpiled for, used to name their
                qubits. Required for Qrisp circuits.

        Returns:
            ``self``, to allow method chaining.

        Raises:
            TypeError: If a circuit type is not supported.
            ValueError: If *circuits* is empty, or if a Qrisp circuit is given without a ``backend``.

        """
        if not circuits:
            raise ValueError("At least one circuit must be provided.")

        # Readout twirling is enabled iff the user picked an actual strategy.
        strategy = self._config.readout_twirl_strategy
        readout_on = strategy != "NONE"
        circuit_on = self._config.circuit_twirling

        # Reject the no-op combination early instead of silently submitting
        # N identical untwirled circuits.
        if not readout_on and not circuit_on:
            warnings.warn(
                "readout_twirl_strategy='NONE' with circuit_twirling=False leaves nothing to do; "
                "you could submit the original circuits directly instead.",
                stacklevel=2,
            )

        if self._config.num_twirling_instances < 1:
            raise ValueError(f"num_twirling_instances must be >= 1, got {self._config.num_twirling_instances}.")

        self._twirl_strategy = strategy

        pulse_circuits, qubit_index_to_name_per_input = self._convert_circuits(circuits, backend)
        self._input_circuits = pulse_circuits
        self._qubit_index_to_name_per_input = qubit_index_to_name_per_input

        # Extract qubit-to-bit mappings from each circuit.
        self._qubit_to_bit_mappings = [pc.qubit_to_clbit() for pc in pulse_circuits]

        # Get topology from the server (only needed for LOCAL).
        if strategy == "LOCAL":
            if self._client is None:
                raise ValueError(
                    "readout_twirl_strategy='LOCAL' requires a client to look up the QPU topology. "
                    "Either construct CircuitTwirler with a client, or pick a strategy that does not "
                    "need topology ('MINIMAL', 'HADAMARD', or 'NONE')."
                )
            topology = topology_from_qc(self._client)
        else:
            topology = None

        if strategy == "LOCAL" and topology is None:
            warnings.warn(
                "Cannot determine QPU topology for LOCAL twirling strategy. "
                "Falling back to standard REM without twirling.",
                stacklevel=2,
            )
            self._twirling_skipped = True
            self._randomized_circuits_per_input = [[pc] for pc in pulse_circuits]
            return self

        self._twirling_skipped = False

        # Check for MOVE-gate-based QPUs — cannot twirl, fall back.
        if self._client is not None and uses_move_gates(self._client):
            warnings.warn(
                "QPU uses MOVE gates (computational resonators detected). "
                "Twirling is not supported for MOVE-based QPUs. "
                "Falling back to standard REM without twirling.",
                stacklevel=2,
            )
            self._twirling_skipped = True
            self._randomized_circuits_per_input = [[pc] for pc in pulse_circuits]
            return self

        rng = np.random.default_rng(self._config.seed)

        all_randomized_per_input: list[list[TwirledCircuit]] = []

        requested_instances = self._config.num_twirling_instances

        for pc in pulse_circuits:
            rot_strings = readout_rot_strings(strategy, pc.measured_qubits, topology)
            all_randomized_per_input.append(
                twirl_circuit(pc, rot_strings, requested_instances, circuit_twirling=circuit_on, rng=rng)
            )

        self._randomized_circuits_per_input = all_randomized_per_input

        total = sum(len(group) for group in all_randomized_per_input)
        logger.info(
            "Twirled %d circuit(s) into %d randomized circuits.",
            len(pulse_circuits),
            total,
        )

        return self

    def submit(
        self,
        shots: int = 20_000,
        client: IQMClient | None = None,
        *,
        use_timeslot: bool = False,
        _iteration_id: UUID | None = None,
    ) -> CircuitTwirler:
        """Compile and submit all randomized circuits to the quantum computer for execution.

        ``shots`` refers to the number of shots *per input (target) circuit*. It is
        distributed evenly across that circuit's twirled instances, so the untwirled,
        aggregated counts for each input circuit are based on (approximately) ``shots``
        shots regardless of how many input circuits are submitted.

        Args:
            shots: Number of shots per input circuit, split across its twirled instances.
            client: Client for submitting the task to the quantum computer.
                If provided, it overrides the client
                supplied at construction time and is also stored on the
                instance for any subsequent calls (e.g. :meth:`retrieve_counts`).
                This makes it possible to construct a client-less
                ``CircuitTwirler`` purely as a circuit transformer and only
                bind a client at submission time.

                When the strategy used at :meth:`twirl` time was ``"LOCAL"``,
                the rotation strings are tied to the *exact* quantum computer that
                was used during :meth:`twirl`.  Using a different
                quantum computer here raises :class:`ValueError`; re-run
                :meth:`twirl` with the new QC first.
            use_timeslot: Whether to submit the job to the timeslot queue instead of the on-demand queue.
            _iteration_id: ID of an iteration to submit the job into, or ``None``. Mutually exclusive with
                ``use_timeslot=True``.

        Returns:
            ``self``, to allow method chaining.

        Raises:
            RuntimeError: If :meth:`twirl` has not been called yet, or if no
                client is available (neither at construction nor here).
            ValueError: If a different ``client`` instance is passed here while the
                ``"LOCAL"`` strategy was used at :meth:`twirl` time.

        """
        if self._randomized_circuits_per_input is None:
            raise RuntimeError("No circuits to submit. Call twirl() first.")

        if client is not None and client is not self._client:
            if self._twirl_strategy == "LOCAL" and self._client is not None:
                raise ValueError(
                    "Cannot change client at submit() time when twirl() used the 'LOCAL' "
                    "strategy: rotation strings are tied to the twirl-time QC's topology. "
                    "Re-run twirl() with the new client before submitting."
                )
            self._client = client

        if self._client is None:
            raise RuntimeError(
                "submit() requires a client, but CircuitTwirler was constructed without one "
                "and none was passed to submit(). Either pass `client=` to submit(), construct "
                "CircuitTwirler with a client, or use get_twirled_circuits() to drive "
                "submission externally."
            )

        # Flatten all randomized circuits into a single list for compilation,
        # mirroring the notebook pattern:
        #   compiler.compile(circuits=[c.to_circuit(f"twirled_{j}") for j, c in enumerate(all_circuits)])
        all_circuits = [circ for group in self._randomized_circuits_per_input for circ in group]
        immutable_circuits = [rc.to_circuit(name=f"twirled_{i}") for i, rc in enumerate(all_circuits)]

        group_sizes = [len(group) for group in self._randomized_circuits_per_input]
        instances_per_circuit = min(group_sizes) if group_sizes else 1
        if len(set(group_sizes)) > 1:
            warnings.warn(
                f"Input circuits produced different numbers of twirled instances ({sorted(set(group_sizes))}); "
                "sizing shots from the smallest group so every input circuit receives at least the requested "
                "shots. Some circuits will receive more than the requested shots.",
                stacklevel=2,
            )
        self._shots_per_circuit = max(1, math.ceil(shots / instances_per_circuit))

        self._job, self._compiler_context = compile_and_submit(
            self._client,
            immutable_circuits,
            self._shots_per_circuit,
            self._compilation_options,
            use_timeslot=use_timeslot,
            _iteration_id=_iteration_id,
        )

        logger.info(
            "Submitted %d circuits (%d shots each, %d total, ~%d shots per input circuit).",
            len(immutable_circuits),
            self._shots_per_circuit,
            self._shots_per_circuit * len(immutable_circuits),
            self._shots_per_circuit * instances_per_circuit,
        )
        return self

    def retrieve_counts(self) -> list[dict[str, float]]:
        """Wait for job completion, untwirl, and sum counts per input circuit.

        Uses :func:`~iqm.error_reduction_tools.twirling.twirling_processors.untwirl_and_sum_counts`
        (the same function used in the tutorial notebooks) to untwirl and
        aggregate the raw counts.

        Returns:
            One count dictionary per original input circuit.

        Raises:
            RuntimeError: If :meth:`submit` has not been called yet.

        """
        if self._job is None:
            raise RuntimeError("No job to retrieve. Call submit() first.")
        rot_groups = self._rot_string_groups()

        results = wait_for_results(self._job, self._shots_per_circuit)

        untwirled_per_circuit: list[dict[str, float]] = []
        flat_idx = 0

        for rot_string_list in rot_groups:
            raw_counts_list = []
            for _ in rot_string_list:
                raw_counts_list.append(results.get_counts(flat_idx))
                flat_idx += 1

            untwirled = untwirl_and_sum_counts(raw_counts_list, rot_string_list)
            untwirled_per_circuit.append(untwirled)

        self._untwirled_counts = untwirled_per_circuit
        return untwirled_per_circuit

    def _rot_string_groups(self) -> list[list[str]]:
        """Rotation strings per input circuit, from the twirled circuits or from a restore."""
        if self._randomized_circuits_per_input is not None:
            return [[rot_string_for(circ) for circ in group] for group in self._randomized_circuits_per_input]
        if self._restored_rot_strings is not None:
            return self._restored_rot_strings
        raise RuntimeError("Internal state is inconsistent. Call twirl() and submit() first.")

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------

    def get_twirled_circuits(
        self, return_qiskit: bool = False
    ) -> list[list[PulseCircuit]] | list[list[QiskitQuantumCircuit]]:
        """Return the randomized circuits produced by :meth:`twirl`.

        Args:
            return_qiskit: When ``True``, convert each circuit to a Qiskit
                :class:`~qiskit.circuit.QuantumCircuit` before returning.
                Defaults to ``False`` (returns :class:`~iqm.pulse.Circuit`).

        Returns:
            Nested list with one inner list of randomized variants per input
            circuit, in the same order as the circuits passed to :meth:`twirl`.

        Raises:
            RuntimeError: If :meth:`twirl` has not been called yet.

        """
        if self._randomized_circuits_per_input is None:
            raise RuntimeError("No twirled circuits available. Call twirl() first.")
        if return_qiskit:
            if self._qubit_index_to_name_per_input is None:
                raise RuntimeError("No twirled circuits available. Call twirl() first.")
            return [
                [from_iqm_to_qiskit(circ, self._qubit_index_to_name_per_input[i]) for circ in group]
                for i, group in enumerate(self._randomized_circuits_per_input)
            ]
        return [
            [circ.to_circuit(name=f"twirled_{i}_{j}") for j, circ in enumerate(group)]
            for i, group in enumerate(self._randomized_circuits_per_input)
        ]

    def get_twirled_circuits_flat(self, return_qiskit: bool = False) -> list[PulseCircuit] | list[QiskitQuantumCircuit]:
        """Return all randomized circuits as a single flat list.

        Args:
            return_qiskit: When ``True``, convert each circuit to a Qiskit
                :class:`~qiskit.circuit.QuantumCircuit` before returning.
                Defaults to ``False`` (returns :class:`~iqm.pulse.Circuit`).

        Returns:
            Flat list of all randomized circuits, matching the order used
            internally by :meth:`submit`.

        Raises:
            RuntimeError: If :meth:`twirl` has not been called yet.

        """
        return [circ for group in self.get_twirled_circuits(return_qiskit=return_qiskit) for circ in group]

    def get_rot_strings(self) -> list[list[str]]:
        """Return rotation strings produced by :meth:`twirl`.

        Returns:
            Nested list — one inner list per input circuit, each containing
            one rot string (e.g. ``"IXXI"``) per randomized variant.

        Raises:
            RuntimeError: If :meth:`twirl` has not been called yet.

        """
        if self._randomized_circuits_per_input is None and self._restored_rot_strings is None:
            raise RuntimeError("No rotation strings available. Call twirl() first.")
        return self._rot_string_groups()

    def get_qubit_to_bit_mapping(self) -> list[dict[str, int]]:
        """Return qubit-to-classical-bit mappings extracted during :meth:`twirl`.

        Returns:
            One mapping per input circuit: ``{qubit_name: classical_bit_index}``, read from the
            measurement keys so it matches the counts bitstrings.

        Raises:
            RuntimeError: If :meth:`twirl` has not been called yet.

        """
        if self._qubit_to_bit_mappings is None:
            raise RuntimeError("No mappings available. Call twirl() first.")
        return self._qubit_to_bit_mappings

    @property
    def readout_twirling_applied(self) -> bool:
        """Whether readout twirling was actually applied to the counts.

        ``True`` only if a non-``NONE`` strategy was requested *and* twirling was
        not skipped by a fallback (missing LOCAL topology, MOVE-gate QPU). This is
        the correct value to pass as ``twirled`` to
        :meth:`~iqm.error_reduction_tools.rem.mitigation.ReadoutErrorMitigation.mitigate_counts`:
        symmetrizing the confusion matrix is only appropriate when the counts were
        readout-twirled.

        Raises:
            RuntimeError: If :meth:`twirl` has not been called yet.

        """
        if self._twirl_strategy is None:
            raise RuntimeError("Twirling has not run yet. Call twirl() first.")
        return self._twirl_strategy != "NONE" and not self._twirling_skipped

    def get_job(self) -> object:
        """Return job from :meth:`submit`.

        Raises:
            RuntimeError: If :meth:`submit` has not been called yet.

        """
        if self._job is None:
            raise RuntimeError("No job available. Call submit() first.")
        return self._job

    def get_job_id(self) -> str:
        """Return the id of the job submitted by :meth:`submit`.

        Raises:
            RuntimeError: If :meth:`submit` has not been called yet.

        """
        if self._job is None:
            raise RuntimeError("No job available. Call submit() first.")
        return str(self._job.job_id)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize twirling state to a plain dictionary.

        Stores the rotation strings, the qubit-to-bit mappings, the configuration, whether twirling was
        skipped and, after :meth:`submit`, the job id and the shots per circuit. The circuits are not stored.
        """
        has_circuits = self._randomized_circuits_per_input is not None
        return {
            "rot_strings": (self.get_rot_strings() if has_circuits else self._restored_rot_strings),
            "qubit_to_bit_mappings": self._qubit_to_bit_mappings,
            "config": asdict(self._config),
            "job_id": None if self._job is None else str(self._job.job_id),
            "shots_per_circuit": self._shots_per_circuit,
            "compiler_context": serialize_compiler_context(self._compiler_context),
            "twirling_skipped": self._twirling_skipped,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], client: IQMClient) -> CircuitTwirler:
        """Reconstruct a :class:`CircuitTwirler` from a dictionary.

        The restored instance has no circuits, but :meth:`retrieve_counts` works on it if the original had
        been submitted.

        Args:
            data: Dictionary as returned by :meth:`to_dict`.
            client: Client for connecting to the quantum computer. Must point at the same
                quantum computer the job was submitted to.

        Returns:
            A :class:`CircuitTwirler` with restored state.

        """
        twirler = cls(client=client, config=TwirlingConfiguration(**data["config"]))
        twirler._qubit_to_bit_mappings = data["qubit_to_bit_mappings"]
        twirler._restored_rot_strings = data.get("rot_strings")
        twirler._shots_per_circuit = data.get("shots_per_circuit", 0)
        twirler._twirl_strategy = twirler._config.readout_twirl_strategy
        # A fallback (MOVE-gate QPU, or no topology for LOCAL) skips twirling but keeps the strategy set.
        twirler._twirling_skipped = bool(data.get("twirling_skipped", False))
        twirler._compiler_context = deserialize_compiler_context(data.get("compiler_context"))
        job_id = data.get("job_id")
        if job_id is not None:
            job = client.get_job(UUID(job_id))
            if not isinstance(job, RunJobTracker):
                raise TypeError(
                    f"Job {job_id} is a {type(job).__name__}, not a playlist run job. A CircuitTwirler "
                    "only ever submits playlist jobs, so this id belongs to something else."
                )
            if twirler._compiler_context is None:
                raise ValueError(
                    "This payload carries a job id but no compiler context, so its results could not be "
                    "post-processed. It was written by an older version. Re-submit the run."
                )
            # A tracker from get_job() has an empty context, and get_job() cannot take one.
            job._context.update(twirler._compiler_context)  # noqa: SLF001
            twirler._job = job
        return twirler

    def save_twirling_info(self, path: str) -> None:
        """Save twirling state to a JSON file.

        Args:
            path: Destination file path.

        """
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=4)
        logger.info("Saved twirling info to %s", path)

    @classmethod
    def load_twirling_info(cls, path: str, client: IQMClient) -> CircuitTwirler:
        """Load twirling state from a JSON file.

        Args:
            path: Path to a JSON file previously written by
                :meth:`save_twirling_info`.
            client: Client for connecting to the quantum computer.

        Returns:
            A :class:`CircuitTwirler` with restored state.

        """
        with open(path) as f:
            return cls.from_dict(json.load(f), client=client)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _convert_circuits(
        self, circuits: list, backend: IQMBackendBase | None = None
    ) -> tuple[list[TwirledCircuit], list[dict[int, str]]]:
        """Convert heterogeneous input circuits to :class:`TwirledCircuit`.

        Supports :class:`TwirledCircuit`, :class:`~iqm.pulse.Circuit`,
        :class:`~qiskit.circuit.QuantumCircuit`, and **any object that
        exposes a** ``to_qiskit()`` **method** returning a Qiskit
        :class:`~qiskit.circuit.QuantumCircuit`. A :class:`qrisp.QuantumCircuit` needs ``backend``.

        Conversion uses :func:`~iqm.error_reduction_tools.utils.qiskit_utils.canonicalize_circuit`, except for a
        :class:`TwirledCircuit`, which is kept as it is so that its ``rot_dict`` is not lost.
        """
        converted: list[TwirledCircuit] = []
        mappings: list[dict[int, str]] = []
        for circ in circuits:
            if isinstance(circ, TwirledCircuit):
                # Keep the rot_dict.
                converted.append(circ)
                sorted_qubits = sorted(circ.active_qubits)
                mappings.append(dict(enumerate(sorted_qubits)))
                continue
            canonical, qubit_index_to_name = canonicalize_circuit(circ, backend=backend)
            converted.append(TwirledCircuit(list(canonical.instructions)))
            mappings.append(qubit_index_to_name)
        return converted, mappings


def readout_rot_strings(
    strategy: str, measured_qubits: Sequence[str], topology: QPUTopology | None
) -> list[dict[str, str] | bool]:
    """Generate the readout-twirling rotations for a circuit's measured qubits.

    Args:
        strategy: One of ``"LOCAL"``, ``"MINIMAL"``, ``"HADAMARD"`` or ``"NONE"``.
        measured_qubits: Names of the measured qubits.
        topology: QPU topology. Required by ``"LOCAL"`` only.

    Returns:
        One entry per rotation: a mapping from qubit name to ``"I"`` or ``"X"``, or ``False`` for the single
        trivial rotation of ``"NONE"``.

    Raises:
        ValueError: If the strategy is not supported.

    """
    if strategy not in _SUPPORTED_STRATEGIES:
        raise ValueError(f"Unsupported twirling strategy '{strategy}'. Supported: {sorted(_SUPPORTED_STRATEGIES)}")
    if strategy == "NONE":
        return [False]
    return list(generate_rot_strings(qpu_topology=topology, active_qubits=list(measured_qubits), strategy=strategy))


def instances_per_rot_string(num_instances: int, num_rot_strings: int, circuit_twirling: bool) -> int:
    """Split a number of twirling instances evenly over the readout-twirling rotations.

    Warns when the split changes the total: fewer instances than rotations gives one per rotation, and a total that
    is not a multiple of the number of rotations is rounded up. Without circuit twirling every rotation is used once,
    since repeating it would produce identical circuits.

    Args:
        num_instances: Requested total number of instances.
        num_rot_strings: Number of readout-twirling rotations.
        circuit_twirling: Whether Pauli twirling randomizes the gates.

    Returns:
        The number of instances per rotation.

    Raises:
        ValueError: If ``num_instances`` is smaller than 1.

    """
    if num_instances < 1:
        raise ValueError(f"num_twirling_instances must be >= 1, got {num_instances}.")
    if not circuit_twirling:
        return 1
    if num_instances < num_rot_strings:
        warnings.warn(
            f"num_twirling_instances={num_instances} is smaller than the number of "
            f"readout-twirling rot-strings ({num_rot_strings}). "
            f"Using {num_rot_strings} instances instead so every rot-string is sampled at least once.",
            stacklevel=4,
        )
        return 1
    if num_instances % num_rot_strings != 0:
        per_rot = math.ceil(num_instances / num_rot_strings)
        warnings.warn(
            f"num_twirling_instances={num_instances} is not a multiple of the number "
            f"of readout-twirling rot-strings ({num_rot_strings}). "
            f"Rounding up to {per_rot * num_rot_strings} instances ({per_rot} per rot-string) "
            "to keep readout-basis sampling balanced.",
            stacklevel=4,
        )
        return per_rot
    return num_instances // num_rot_strings


def twirl_circuit(
    circuit: TwirledCircuit,
    rot_strings: Sequence[dict[str, str] | bool],
    num_instances: int,
    *,
    circuit_twirling: bool,
    rng: np.random.Generator,
) -> list[TwirledCircuit]:
    """Generate the twirled instances of one circuit.

    The instances are ordered with the rotations outermost and the independent Pauli randomizations innermost.

    Args:
        circuit: Circuit in the native gate set, with terminal measurements.
        rot_strings: Readout-twirling rotations, as returned by :func:`readout_rot_strings`.
        num_instances: Requested total number of instances, split by :func:`instances_per_rot_string`.
        circuit_twirling: Whether to apply Pauli twirling to the gates. Readout twirling applies either way.
        rng: Random number generator.

    Returns:
        The twirled instances. Each carries its readout rotation in ``rot_dict``.

    """
    per_rot = instances_per_rot_string(num_instances, len(rot_strings), circuit_twirling)
    # Probability 0 disables gate twirling but still lets readout twirling act on the last gate of each qubit.
    twirling_probabilities = None if circuit_twirling else 0.0
    return [
        randomize_circuit(circuit=circuit, rgen=rng, readout_twirling=rs, twirling_probabilities=twirling_probabilities)
        for rs in rot_strings
        for _ in range(per_rot)
    ]


def rot_string_for(circuit: TwirledCircuit) -> str:
    """Build the readout-twirling string of a circuit, ordered by classical bit index, ascending.

    Args:
        circuit: A twirled circuit.

    Returns:
        One ``"I"`` or ``"X"`` per measured qubit. All ``"I"`` when no readout twirling was applied.

    """
    mapping = circuit.qubit_to_clbit()
    if not circuit.rot_dict:
        return "I" * len(mapping)
    by_bit = sorted(mapping, key=lambda qubit: mapping[qubit])
    return "".join(circuit.rot_dict.get(qubit, "I") for qubit in by_bit)
