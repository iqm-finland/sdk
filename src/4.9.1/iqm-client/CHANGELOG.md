# Changelog

## Version 37.1.1 (2026-12-08)

### Bug fixes

- Prepare package for the next release. No functional changes.

## Version 37.1.0 (2026-11-17)

### Bug fixes

- On a connectivity that splits into several connected components, a circuit
  that needed routing could get a two-qubit gate on an uncoupled pair,
  producing a circuit that cannot run on the device. `plasma_layout` now
  places every group of qubits that interact through two-qubit gates within
  one component, laying out each component separately, and raises a
  `ValueError` if the groups do not fit. `plasma_route` raises a `ValueError`
  if a two-qubit gate acts on qubits in different components.
- Cirq's `IQMSampler` no longer creates an `IQMDevice` with disconnected
  connectivity graph and qubits without `measure` or `prx` gates.
- Fixed `create_iqm_pass_manager` and `transpile_to_iqm` placing routed qubits
  on ignored physical qubits when two or more `ignore_nodes` were given. The
  placeholder qubits for ignored nodes were re-inserted in descending order,
  so each insertion shifted the placeholders inserted before it. The output
  circuit could then use couplers that are not in the connectivity.

### Features

- `qiskit-iqm` transpilation and circuit (de)serialization uses native `rz`
  and `cc_rz` (classically conditioned rz) gates when preferable.
- `IQMServerStorage.create_observations` now creates observations via IQM
  Server's native `observations` endpoint, instead of always raising
  `NotImplementedError`.
- `IQMServerStorage.update_observations`,
  `IQMServerStorage.create_observation_set`,
  `IQMServerStorage.get_observation_set`,
  `IQMServerStorage.update_observation_set`,
  `IQMServerStorage.finalize_observation_set` now uses the native `observations`
  endpoint instead of the station-proxy path.
- `IQMServerStorage.query_observations`/`query_observation_sets` now use IQM
  Server's native observation query endpoints instead of proxying to Station
  Control. Only a single search field is supported per `query_observations`
  call.
- `IQMServerExecutor.submit_job` shares job_id and run_id for the submitted
  runs like Station Control executor does.
- Implemented `IQMServerStorage.get_run` using EXA object APIs.
- Implemented `IQMServerStorage.get_sweep_results` using EXA object APIs.
- Implemented `IQMServerStorage.query_runs` using EXA object APIs. Supported
  query parameters are `run_id`, `run_id__in`, `username`, `username__in`,
  `experiment_label`, `experiment_label__in`, `software_version_set_id`,
  `software_version_set_id__in` and `limit`. Other query parameters raise
  `NotImplementedError`.
- Implemented `IQMServerStorage.create_sequence_metadata` using EXA object APIs.
- Implemented `IQMServerStorage.save_sequence_result` using EXA object APIs. A
  final result finalizes the sequence object, so that it cannot be changed
  anymore.
- Implemented `IQMServerStorage.get_sequence_result` using EXA object APIs.
- Implemented `IQMServerStorage.query_sequence_metadatas` using EXA object APIs.
  Supported query parameters are `origin_id`, `origin_id__in`, `origin_uri`,
  `created_timestamp__range` and `limit`. Other query parameters raise
  `NotImplementedError`.
- Implemented `IQMServerExecutor.get_or_create_software_version_set` using EXA
  object APIs. The returned ID is a hash of the content of the set.
- `IQMBackend.run()` and `IQMBackend.retrieve_job()` accept a new `memory`
  argument, `True` by default. With `memory=False`, `IQMJob.result()` retrieves
  only the measurement counts instead of the per-shot measurement results,
  and `Result.get_memory()` is not available.
- `iqm-client` now has a helper function `sanitize_architecture` that restricts
  a given DQA to the largest part of the QPU that third-party transpilers can
  handle.
- The Qiskit, Cirq and Qrisp backends now build their internal device
  representations from a sanitized DQA to satisfy the assumptions of those
  libraries.
- The Qrisp `IQMBackend.dqa` attribute is now public, and holds the sanitized
  DQA used to build the coupling map and to convert circuits for easy reference.

## Version 37.0.0 (2026-11-03)

### Breaking changes

- `IQMServerStorage`'s query methods follow the `StorageInterface` changes
  described in `iqm-station-control-client`'s changelog: iterators instead of
  `ListWithMeta`, and `create_observations` returning `list[ObservationData]`.
- `IQMServerExecutor.get_or_create_software_version_set` now always returns `0`
  without calling any endpoints. This postpones refactoring that is
  needed to properly either support this feature or remove it.

### Bug fixes

- `DetectorExperiment.compute_LER` and `batched_compute_LER` now correctly
  handle experiments with more than one observable when using a hardware
  backend. Previously, observable/detector splitting assumed exactly one
  observable, corrupting the detection-events array for multi-observable
  circuits.
- `IQMServerClient` no longer produces a double slash in the request URL when
  the server's `proxy_path` has a leading slash, which could cause
  station-proxied requests (e.g. `IQMServerStorage.get_dut_fields`) to be
  sent to a non-existent URL.

### Features

- IQM Client now has the `iqm.iqm_client.IterationTracker` class which enables
  workflows utilizing *iterations* on IQM Server, enabling an user to
  reserve the quantum computer for their exclusive use for a variable amount
  of time, as well as the new methods
  `IQMClient.request_iteration`,
  `IQMClient.get_iterations`,
  `IQMClient.get_iteration`, and
  `IQMClient.end_iteration` for working with it.
  `IterationTracker.wait_until_active` can be used to wait until a requested
  iteration becomes active.
- `IQMServerExecutor` has corresponding new methods for working with iterations:
  `request_iteration`,
  `get_iterations`,
  `get_iteration`,
  `end_iteration`, and
  `get_iteration_jobs`.
- `IQMServerClient` now reuses one HTTP session (connection pool with
  keep-alive) for all requests instead of opening a new connection per request.
- Added `IQMServerClient.close()` to release the pooled connections.
- Added `IQMClient.close()` to release the pooled connections of the client.
- `IQMServerExecutor.close()` and `IQMServerStorage.close()` now close their
  client's HTTP session. `IQMClient.from_url` gives the executor and the storage
  separate `IQMServerClient` instances, each with its own HTTP session.
- `IQMServerExecutor.get_experiment_configuration` now fetches the EXA
  configuration YAML from the new
  `quantum-computers/{quantum_computer}/artifacts/exa-configuration` Core API
  artifact, instead of the previous `{proxy_path}/exa/configuration` endpoint.
- Define interfaces for `iqm-client`, `cirq-iqm`, and `qiskit-iqm`.

## Version 36.0.0 (2026-09-29)

### Breaking changes

- Removed the unused `overwrite_layout` parameter of
  `serialize_instructions`. The index of a qubit in the circuit is always
  used as its physical qubit index. This parameter should only have been used
  internally by the IQMNaiveMOVEPass.
- The `layout` parameter of `deserialize_instructions` now needs to be either None,
  or contain all the required QuantumRegisters.
- Final RZ gates are no longer dropped by default during transpilation.
  Previously the transpiler assumed it was the last step before execution, so
  that any RZ gate at the end of the circuit would precede a Z-basis
  measurement and have no observable effect on the shots. Qiskit's `Sampler`
  breaks this assumption: it transpiles the circuit first and only then appends
  measurements in an arbitrary basis. The transpiler can therefore no longer
  assume the final RZ gates are unobservable.
  The following defaults changed from `True` to `False`:
  - `transpile_to_IQM(..., remove_final_rzs=...)`
  - `IQMOptimizeSingleQubitGates(drop_final_rz=...)`
  - `optimize_single_qubit_gates(..., drop_final_rz=...)`
  - `MoveGateRoutingPlugin(drop_final_rz=...)` and
    `OnlyRZOptimizationPlugin(drop_final_rz=...)`

  Pass `remove_final_rzs=True` (or `drop_final_rz=True`) to restore the old
  behavior. Dropping the final RZ gates changes the unitary propagator of the
  circuit, but not its measurement outcomes in the Z basis.
- The `move_routing` and `only_rz_optimization` scheduling methods no longer
  drop the final RZ gates. Use `move_routing_drop_final_rzs` and
  `only_rz_optimization_drop_final_rzs` instead.
- `IQMClient.__init__` now takes executor and storage interface objects as input.
  The old-style initialization can be done using `IQMClient.from_url`.
- `IQMClient.submit_run_request` has been removed,
  use `IQMClient.submit_circuit_job` instead.
- `IQMClient.create_run_request` has been removed,
  use `IQMClient.create_circuit_job_definition` instead.
- `IQMSampler.create_run_request` has been removed,
  use `IQMSampler.create_circuit_job_definition` instead.
- `IQMBackend.create_run_request` has been removed,
  use `IQMBackend.create_circuit_job_definition` instead.
- - `IQMClient.get_job` doesn't return `CircuitJob` anymore. Instead,
  it returns a new `JobTracker` instance.
- `executor.get_or_create_software_version_set` now does
  nothing. The previous implementation already failed
  to link software version sets to jobs.

### Bug fixes

- Remove the duplicate copy of `ExistingMoveHandlingOptions` from
  `iqm.qiskit_iqm.pulse_level_utils`; it is now re-exported from
  `iqm.iqm_client.transpile`, so both import paths share one class.
- Fixed a bug where the Qiskit circuit to IQM circuit translation would
  sometimes map a gate to the wrong qubit.
- Fixed a bug where printing a Qiskit circuit would label the lines with
  the wrong logical to physical qubit mapping.
- Fixed a bug where the transpiled circuits did not have the correct
  initial qubit mapping set, resulting in swapped columns the matrix
  `Operator.from_circuit(circuit)`.
- Fix `sweep_job_to_qiskit` to not expect exact shots with
  heralding, and to raise an error if the job hasn't finished yet.
- Qiskit transpiler requires all the qubits in the Target to have PRX available.
  Now we filter out any qubits that don't.
- Chaining layout passes of `iqm.qrisp_iqm.passes` (e.g. Qrisp's
  `manual_layout` followed by `plasma_layout`) raised `ValueError: Qubit name
  ... already exists`, because every pass numbered the idle qubits it appends
  from zero. The numbering now continues from the qubits added by earlier
  passes, and the appended qubits are named `padding_qb_<n>` instead of
  `amended_qb_<n>`.
- `plasma_layout` and `vf2pp_layout` discarded a circuit's existing layout
  and re-placed it even when that layout was already valid, typically when
  some qubits are idle. Both passes now leave the circuit unchanged if its
  current qubit order is a valid placement on the topology, so a layout set by
  an earlier pass is preserved.
- `vf2pp_layout` raised `IndexError` or placed qubits on the wrong physical
  qubits when the transpiler connectivity skipped a qubit index, e.g.
  `[(0, 1), (3, 4)]`.
- `plasma_layout` built its random number generator in the pass factory, so the
  generator advanced on every invocation and a re-used pass (or `PassManager`
  from `create_iqm_pass_manager`) produced a different layout on each
  `run`. The generator is now re-seeded inside the pass, making repeated runs
  of the same pass reproducible.
- `IQMServerExecutor.get_experiment_configuration` correctly unpacks the
  `experiment` block from the configuration YAML returned by the server.

### Features

- Added transpiler plugins covering every combination of `drop_final_rz`,
  `ignore_barriers` and `existing_move_handling`, registered as the scheduling
  methods `move_routing[_drop_final_rzs][_ignore_barriers][_keep|_remove|_trust]`
  and `only_rz_optimization[_drop_final_rzs][_ignore_barriers]`.
  As a result `transpile_to_IQM` no longer raises `ValueError` for combinations
  of `remove_final_rzs`, `ignore_barriers` and `existing_moves_handling` that
  previously had no matching plugin.
- The scheduling methods `move_routing_exact_global_phase`,
  `move_routing_rz_optimization_ignores_barriers`,
  `only_rz_optimization_exact_global_phase` and
  `only_rz_optimization_exact_global_phase_ignore_barriers` are now deprecated
  aliases, kept for backwards compatibility. Use `move_routing`,
  `move_routing_ignore_barriers`, `only_rz_optimization` and
  `only_rz_optimization_ignore_barriers` respectively.
- `IQMClient` uses the new `ExaRuntime` object, and implementations implementing
  the new `ExecutorInterface` and `StorageInterface` interfaces to communicate with
  the backend. Old `StationControlInterface` and `StationControlClient` aren't used
  anymore.
  - `IQMClient` has implementations of `IQMServerExecutor` and `IQMServerStorage`
    for these new interfaces, communicating with IQM Server backend.
- `ExecutorInterface.submit_job` returns a new `JobTracker` instance, which is used
  to track the execution of the job. `JobTracker` is an abstract base class
  implemented by `CircuitJobTracker` and `RunJobTracker`.
- Pulse level access, formerly available through the `iqm-pulla` dist package,
  is now included in `iqm-client`.
  `IQMClient` has new methods replacing the former `Pulla` client:
  - `IQMClient.get_standard_compiler`
  - `IQMClient.get_chip_label`
  - `IQMClient.get_chip_topology`
  - `IQMClient.get_calibration_set_stash`
  - `IQMClient.submit_playlist`
- `iqm.qiskit_iqm.pulse_level_utils` contains various utility functions for
  converting Qiskit QuantumCircuits into pulse level jobs.
- `iqm.iqm_client.qir_utils` has utility functions for converting QIR modules
  into IQM circuits.
- `iqm.qiskit_iqm.qir_utils.generate_qiskit_qir_qubit_mapping` provides a
  workaround for a `qiskit-qir` bug.
- `RunRequest` has been renamed to `CircuitJobDefinition` for consistent naming.
  The old name `RunRequest` still works via an alias for backwards compatibility,
  but will be removed in future releases.
- Add a `seed` option to `create_iqm_pass_manager` and `transpile_to_iqm`,
  forwarded to both the layout and the routing pass.
- `IQMServerStorage.get_observation_set_observations`, `get_calibration_set`,
  and `get_calibration_set_quality_metric_set` now return full
  `ObservationData` objects, matching the updated `StorageInterface`
  contract. Server responses that already carry the full observation shape
  are parsed directly; older, `ObservationLite`-shaped responses are upgraded
  on the fly, with placeholder `dut_label`/`source`/`tags` values for fields
  the response doesn't provide.
- `IQMServerExecutor` and `IQMServerStorage` now scope all IQM Server API
  requests under the target quantum computer, e.g. `station/{quantum_computer}/...`,
  since a single IQM Server instance can host more than one quantum computer.
- `IQMServerStorage.create_observations` now raises `NotImplementedError`,
  since `IQMServerExecutor` does not yet proxy job submission and there is no
  station-control job to link the observations to.
- `IQMServerClient` now reads `proxy_path` from the `GET /quantum-computers`
  response and uses it, via the new `IQMServerClient.proxy_path` property, in
  place of the previously hardcoded `station/{quantum_computer}` prefix for
  all station-proxied requests made by `IQMServerStorage` and
  `IQMServerExecutor`.
- If the server predates `proxy_path`, the client falls back to the legacy
  `station/{quantum_computer}` path for forwards compatibility.
- If `proxy_path` is `null` (station proxy access is disabled or not
  permitted for the quantum computer), accessing `IQMServerClient.proxy_path`
  raises `ClientConfigurationError` with a helpful message instead of a
  request being sent.
- `IQMServerStorage.get_chip_design_record` now fetches the chip design record
  from the station when the DUT label matches the station's chip, and falls back
  to the configured QCM data client otherwise, or if the station returns not
  found. Raises `NotFoundError` if no fallback is configured.
- `IQMServerClient` now creates a QCM data client from the
  `CHIP_DESIGN_RECORD_FALLBACK_URL` environment variable, if set. This is used
  as the fallback source for chip design records.
- Bumps minimum NumPy version to 2.2 after 2.1 has reached its EOL.

## Version 35.0.0 (2026-07-07)

### Breaking changes

- `IQMClient.__init__` no longer accepts deprecated URL formats:
  - URLs containing the quantum computer name (e.g.,
    `https://resonance.meetiqm.com/garnet`) — use server base URL and pass
    the quantum computer name via `quantum_computer` parameter
  - URLs with the `:timeslot` suffix — use `use_timeslot=True` parameter
    when submitting a job instead
  - `https://cocos.resonance.meetiqm.com` URLs — use `https://resonance.iqm.tech`
    instead
- `IQMClient` now raises an error for insecure HTTP requests to remote
  hosts. Use `https://` URLs instead.

### Bug fixes

- Switch from pinned `requests` dependency to range.
- Domain changed from meetiqm.com to iqm.tech
- Switch from pinned dependencies to ranges for the bare package installation.

### Features

- Improved security in _IQMServerClient by stripping authorization
  headers on plain HTTP calls and blocking automatic redirects for
  mutating requests. The client will now actively warn or raise errors
  instead of proceeding silently.
- Add `quantum_computer_name` property to `IQMClient` and use it to initialize
    `IQMBackend.name`.
- Allow IQMClient init parameters `iqm_server_url` and `quantum_computer` to
  be given as environment variables IQM_SERVER_URL and IQM_QUANTUM_COMPUTER.
- Add optional dependency groups with pinned versions to `iqm-client`:
  - `pin-iqm`: pins inter-IQM package dependencies to the exact versions that
    are tested and released together.
  - `pin-all`: like `pin-iqm`, but additionally pins all transitive third-party
    dependencies to exact locked versions.
  - `cirq-pin-iqm`: includes `cirq` extra dependencies with inter-IQM packages
    pinned to co-released versions.
  - `cirq-pin-all`: like `cirq-pin-iqm`, but additionally pins all transitive
    third-party dependencies.
  - `cli-pin-iqm`: includes `cli` extra dependencies with inter-IQM packages
    pinned to co-released versions.
  - `cli-pin-all`: like `cli-pin-iqm`, but additionally pins all transitive
    third-party dependencies.
  - `qiskit-pin-iqm`: includes `qiskit` extra dependencies with inter-IQM
    packages pinned to co-released versions.
  - `qiskit-pin-all`: like `qiskit-pin-iqm`, but additionally pins all
    transitive third-party dependencies.
- IQMClient init parameters `iqm_server_url` and `quantum_computer` have
  priority over environment variables IQM_SERVER_URL and IQM_QUANTUM_COMPUTER.
- Added the `iqm.qrisp_iqm` package, which allows executing Qrisp circuits on IQM
  quantum computers. Requires the `iqm-client[qrisp]` extra.
- Added the `iqm.qrisp_iqm.passes` module, which provides several passes for
  Qrisp's `PassManager` system. Among them a VF2++ layout pass (`vf2pp_layout`),
  a SABRE based routing and layout pass (`plasma_route` , `plasma_layout`).
- Added the `iqm.qrisp.qec` module, which streamlines setting up and
  executing QEC experiments on IQM hardware.
- Pin `pydantic` dependency minor version to `2.12` to avoid a breaking change
  in serialization logic.

## Version 34.0.0

### Breaking changes

- Removed the obsolete old quantum architecture models:
  `QuantumArchitectureSpecification`, `QuantumArchitecture`.
- `.IQMClient.about` now provides the versions of IQM OS, IQM Server and
  Station Control on the QC the client is connected to.
  It no longer provides the versions of all the Python dist packages
  Station Control uses.

### Bug fixes

- `.IQMBackendBase` is now only aware of qubits with the "measure"
  operation available, since this is required by the Qiskit transpiler.
  All other qubits are filtered away from the DQA before it is used.
- Use correct argument `qubit_index_to_name` when calling `.IQMBackend.run` in
    Qiskit user guide.
- Make QASM parser work with cirq-core 1.5
- `IQMJob.result` now correctly retrieves results also for jobs that already
  are in a terminal state.

### Features

- Allow passing quantum computer name to `qiskit_iqm` examples.
- Docs updated.
- The `_IQMServerClient` class is now included in the API docs.
- Added `.IQMClient._debug_info`, which collects useful information to
  include in bug reports and customer support requests.
- `iqm-client` integration guide updated.

## Version 33.0.0 (2025-11-19)

### Breaking changes

- `.IQMClient` now connects to IQM Server instead of directly to Station Control service.
  - The `url` init parameter for `.IQMClient` is replaced by `iqm_server_url`.
    In addition the class can take the `quantum_computer` parameter to connect to a specific
    quantum computer on a server with several. If your IQM Server instance only has one quantum computer,
    you can leave this parameter to its default value.
  - The `timeout_secs` parameter is removed for all `.IQMClient` methods, value from the
    `IQM_CLIENT_REQUESTS_TIMEOUT` environment variable is used instead (default 120 seconds).
  - `IQMClient.get_quality_metric_set` and `IQMClient.get_calibration_set` now return
    slightly different data models with more complete observation data.
  - Circuit and job related models have been moved to `iqm.station_control.interface.models`
    from IQM client models, to avoid code duplication and use the same models in all SW
    components. Imports have to be updated.
  - `IQMClient.submit_circuits` no longer has the parameter `custom_settings`. Use Pulla if
    you need this functionalty.
  - `IQMClient.submit_circuits` and `IQMClient.submit_run_request` now return a
    `.CircuitJob` object instead of the plain job ID.  The job object contains the job ID,
    and provides methods for monitoring the job's state and retrieving its results.
  - `IQMClient.get_run` is replaced by `IQMClient.get_job`, which returns a
    `.CircuitJob` object. The job results can be queried using `CircuitJob.result`.
  - `IQMClient.get_run_status` is removed, you can check the job object for its status using
    `CircuitJob.update`.
  - `IQMClient.wait_for_compilation` and `IQMClient.wait_for_results` are removed,
    use `CircuitJob.wait_for_completion` instead.
  - `IQMClient.get_run_counts` is replaced by `IQMClient.get_job_measurement_counts`.
  - `IQMClient.abort_job` is replaced by `IQMClient.cancel_job`.
- The `iqm.iqm_server_client.authentication` module including `TokenManager` has been moved to
  `iqm.station_control.client.authentication`, and its API has slightly changed.

### Features

- `IQMClient.submit_circuits` and `IQMClient.submit_run_request` have a new parameter,
  `use_timeslot`, which indicates if the job should be submitted to a timeslot queue or the
  shared on-demand queue.
- Minimal changes to support Qiskit v2.0 and v2.1.
- Deprecation warning for Qiskit versions < 2.0.
- Bugfix in the transpile example to select qubits from the largest connected subgraph of the backend so that the code works when running against a disconnected graph.
- Identified potential bug with semantic equivalence of transpiled circuits when using the IQMNaiveMovePass. Tests are temporarily marked as expected to fail.

## Version 32.1.0 (2025-10-13)

### Features

- Add support for the `with circuit.if_test()` construction for classical control in Qiskit.
- Deprecate the `c_if` method in favor of the new `if_test` method for classical control in Qiskit.
- Bugfix: Fixed the transpiler bug causing classical conditionals to be ignored in certain cases.
- Using one of our transpiler plugins that do not apply MoveGate routing, no longer raises an error when the target backend is not set in the transpiler. e.g. `transpile(circuit, scheduling_method="only_rz_optimization", basis_gates=['r','cz', 'if_else'])`.

## Version 32.0.0 (2025-10-09)

### Breaking changes

- Remove the Cortex CLI authentication utility. See the updated user guides.
- Remove `iqm.qiskit_iqm.examples.resonance_example`.

## Version 31.8.0 (2025-10-06)

### Features

- Add `dut_label` to `StaticQuantumArchitecture`.
- Update dependencies.

## Version 31.7.0 (2025-10-03)

### Bug fixes

- Skip following mypy imports to iqm-data-definitions until errors are fixed.

## Version 31.6.0 (2025-10-01)

### Features

- Clarify the docs on IQM server URLS and facade backends.

## Version 31.5.0 (2025-09-30)

### Features

- Update dependency on station-control-client

## Version 31.4.0 (2025-09-19)

### Bug fixes

- Fix networkx import statement for cirq

## Version 31.3.0 (2025-09-17)

### Features

- Remove old way of authenticating

## Version 31.2.0 (2025-09-12)

### Features

- Update dependency on exa-common

## Version 31.1.0 (2025-09-12)

### Features

- Update dependency on station-control-client

## Version 31.0.0 (2025-09-11)

### Breaking changes

- Use `iqm.pulse.Circuit` and `iqm.pulse.CircuitOperation` as the new
  circuit and instruction formats. The old `Circuit`, `Instruction` and `NativeOperation` models defined in
  `iqm.iqm_client.models` are removed.
- The quantum operation parameters `angle_t` and `phase_t` (in units of full turns) are no longer supported.
  Use `angle` and `phase` (in units of radians) instead.
- `iqm.cirq_iqm.serialize.instruction_to_operation` renamed to `iqm.cirq_iqm.serialize.circuit_operation_to_operation`.
- `iqm.cirq_iqm.serialize.map_operation` renamed to `iqm.cirq_iqm.serialize.operation_to_circuit_operation`.

## Version 30.2.0 (2025-09-03)

### Features

- Enable ruff rule for missing annotations and mark exemptions.

## Version 30.1.0 (2025-08-28)

### Bug fixes

- fix initialization of backends on resonance

## Version 30.0.0 (2025-08-20)

### Features

- Add the experimental `IQMClient.get_calibration_quality_metrics` method to retrieve calibration set
  and related quality metrics from the server.
- Select calibration and quality metric data are now available in `IQMTarget`,
  `IQMBackend`, and `IQMBackendBase` for transpilation and querying.
  This data includes the gate durations.
- `transpile_to_IQM` no longer has the `target` parameter, the transpilation target is always
  obtained from `backend`.
- `IQMTarget` moved into its own module.
- `IQMFacadeBackend` can be given the name of the `IQMFakeBackend` instance to use.

### Breaking changes

- `generate_initial_layout` takes an `IQMTarget` as an input argument instead of `IQMBackend`.

## Version 29.14.0 (2025-08-20)

### Bug fixes

- Add explicit cross-component requirements

## Version 29.13.0 (2025-08-19)

### Bug fixes

- Fix `iqm-client[cirq]` installation for all supported Python versions.

## Version 29.12.0 (2025-08-08)

### Features

- Minimal changes needed to support Qiskit version 1.3 and version 1.4.

## Version 29.11.0 (2025-08-07)

### Features

- Added `IQMClient._get_calibration_quality_metrics` for obtaining quality metric and calibration information.

## Version 29.10.0 (2025-07-31)

### Features

- Support QIR programs in iqm-client

## Version 29.9.0 (2025-07-29)

### Features

- Remove cocos from IQM_SERVER_URL

## Version 29.8.0 (2025-07-23)

### Features

- An update to IQMFacadeBackend such that all available IQMFakeBackends are usable for simulation, rather than
  just IQMFakeAdonis.

## Version 29.7.0 (2025-07-15)

### Bug fixes

- Fix Resonance example links in Qiskit user guide

## Version 29.6.0 (2025-07-15)

### Bug fixes

- Fix broken link in Qiskit user guide.

## Version 29.5.0 (2025-07-09)

### Features

- Enable mypy type checking in CI and add temporary type ignores to the source code.

## Version 29.4.0 (2025-07-07)

### Features

- Bugfix: Fixed the iqm-client cirq documentation such that the instruction is to route circuits before decomposing.

## Version 29.3.0 (2025-07-02)

### Bug fixes

- Fix type errors raised by mypy.

## Version 29.2.0 (2025-06-30)

### Features

- Bugfix: Fixed case where the transpiler would sometimes replace Parameters in the circuit with another Parameter.

## Version 29.1.0 (2025-06-30)

### Bug fixes

- Add job id to APITimeoutError

## Version 29.0.0 (2025-06-13)

### Features

- Major `IQMClient` refactoring. Many methods now use `StationControlClient` internally to retrieve the data,
  instead of using direct HTTP requests to REST API. This work is going to continue in the future, and the end goal
  is to remove all HTTP logic from `IQMClient` and handle HTTP requests/responses only in `StationControlClient`.

### Breaking changes

- Remove `APIVariant` from `IQMClient`, it will support only one version at any given time from now on.
  Upgrade/downgrade software if you want to use different versions of `IQMClient`.
- You may have to pass a different `url` to `IQMClient` than before:
  - If you previously used `APIVariant.V1`, you typically need to change `/cocos` to `/station` in the URL.
  - If you previously used `APIVariant.V2`, you typically need to add `/station` to the URL.
  - If you previously used `APIVariant.RESONANCE_COCOS_V1`, no changes are needed to the URL.
- Support for `timeout_secs` parameter has been dropped from some methods (`get_static_quantum_architecture`,
  `get_quality_metric_set`, `get_calibration_set`, `get_dynamic_quantum_architecture`, `get_feedback_groups`).
  `IQMClient` uses `StationControlClient` to retrieve the data now instead of HTTP requests directly, and we have no
  plans to support different request timeout for each endpoint separately in `StationControlClient`. Instead, all
  endpoints uses the same timeout which is currently set to default 120 seconds.

## Version 28.0.0 (2025-06-12)

### Breaking changes

- Updated `iqm_client.models.Status` to conform with changed station-control-client job statuses.

## Version 27.1.0 (2025-06-09)

### Bug fixes

- Added a backwards compatibility fix for Resonance.
- Made Resonance integration tests mandatory again.

## Version 27.0.0 (2025-06-02)

### Features

- Revert some changes.

## Version 26.0.0 (2025-05-30)

### Features

- Altered `iqm_client.models.status` to cover changed station-control-client job statuses.

## Version 25.5.0 (2025-05-30)

### Features

- Bump NumPy to 1.26.4.

## Version 25.4.0 (2025-05-30)

### Bug fixes

- Improve auth error message

## Version 25.3.0 (2025-05-28)

### Features

- Use new error log artifact format when obtaining job error message from station using V2 API.

## Version 25.2.0 (2025-05-23)

### Features

- `IQMClient.submit_run_request` uses UTF-8 encoding for the JSON payload.

## Version 25.1.0 (2025-05-21)

### Features

- Fix cocos path in ruff isort to run isort for cocos correctly.

## Version 25.0.0 (2025-05-16)

### Features

- Extended `iqm_client.models.status` to cover new station-control job statuses.
- Updated to work with station-control version 42.0. Earlier versions of station-control will not work.

### Breaking changes

- `iqm_client.models.Status.PENDING_EXECUTION` changed from "pending execution" to "pending_execution".
- `iqm_client.models.status.PENDING_COMPILATION` changed from "pending compilation" to "pending_compilation".

## Version 24.3.0 (2025-05-14)

Feature

- Allow the `.IQMMoveLayout` transpiler to handle gates that are not in the native gateset, done by skipping the marking
  of Circuit Qubits as either qubit or resonator when the gate is not natively supported.

## Version 24.2.0 (2025-05-12)

### Features

- Update dependency on exa-common

## Version 24.1.1 (2025-05-12)

- Test patch versioning, no functional changes.

## Version 24.1.0 (2025-04-17)

### Features

- Support the `cirq.R` reset operation in `cirq_iqm`.

## Version 24.0.0 (2025-04-17)

### Features

- Add `timeout` argument and flag to `IQMJob.result`.

### Breaking changes

- Remove `timeout_seconds` from `IQMJob` and `IQMBackend.run`.

## Version 23.8.0 (2025-04-11)

### Bug fixes

- Fix broken link in docs to Cirq user guide

## Version 23.7.0 (2025-04-11)

### Bug fixes

- Update license

## Version 23.6.0 (2025-04-10)

### Features

- fix flaky e2e tests

## Version 23.5.0 (2025-04-09)

### Bug fixes

- Add STATIC_QUANTUM_ARCHITECTURE to RESONANCE_COCOS_V1 api

## Version 23.4.0 (2025-04-09)

### Bug fixes

- Fix missing api docs for `iqm.qiskit_iqm` and `iqm.cirq_iqm`.

## Version 23.3.0 (2025-04-09)

### Bug fixes

- Fix links in readme to be compatible with PyPI publishing.

## Version 23.2.0 (2025-04-09)

### Features

- `iqm.cortex_cli` is moved inside `iqm-client` to a new submodule `iqm.iqm_client.cli`. The corresponding `cli`
  extra dependency can be installed as `iqm-client[cli]`.

## Version 23.1.0 (2025-04-07)

### Features

- Fix package version in published docs footers.

## Version 23.0.0 (2025-04-04)

### Features

- Replaced the old quantum architecture in `IQMBackendBase`.

## Version 22.16.0 (2025-04-03)

Feature

- Enable PEP 604 in linting rules.

## Version 22.15.0 (2025-04-03)

### Features

- Add versioning for station control API.

## Version 22.14.0 (2025-04-02)

### Features

- Update the documentation footer to display the package version.

## Version 22.13.0 (2025-04-02)

### Features

- Add `cirq_iqm` to `iqm-client` distribution package as an optional feature.

## Version 22.12.0 (2025-03-31)

### Features

- `IQMClient.get_static_quantum_architecture` added.
- `iqm.qiskit_iqm.fake_backends.IQMFakeBackend` uses the static quantum architecture.

## Version 22.11.0 (2025-03-25)

### Features

- Improve `qiskit_iqm` installation instructions and update links to `qiskit_iqm` documentation.

## Version 22.10.0 (2025-03-24)

### Features

- Add `qiskit_iqm` to `iqm-client` distribution package as an optional feature.

## Version 22.9.0 (2025-03-17)

### Features

- Restore Python 3.10 support

## Version 22.8.0 (2025-03-10)

### Features

- IQMClient tolerates unrecognized job statuses from the server to ensure forward compatibility.

## Version 22.7.0 (2025-03-07)

### Features

- `Instruction.args` now has a default value (an empty dict) for convenience.

### Bug fixes

- `transpile_insert_moves` now handles `barrier` instructions properly.

## Version 22.6.0 (2025-03-07)

### Features

- Improve docstrings.
- Remove boilerplate code in `IQMClient` endpoint requests, make the error behavior more uniform.
- Speed up the unit tests by mocking `sleep` calls, do not send out actual HTTP requests.

## Version 22.5.0 (2025-03-05)

### Features

- Bump version for an updated repo organization. No functional changes.
- Drop support for Python 3.10.

## Version 22.4 (2025-02-25)

- Python 3.10 support is deprecated and will be removed in the future.
  `#173 <https://github.com/iqm-finland/iqm-client/pull/173>`_

## Version 22.3 (2025-02-24)

- Add the native `reset` operation. `#170 <https://github.com/iqm-finland/iqm-client/pull/170>`_

## Version 22.2 (2025-02-20)

- Improve the documentation of the `delay` operation.
- Improve the performance of `.transpile_insert_moves`.
  `#168 <https://github.com/iqm-finland/iqm-client/pull/168>`_

## Version 22.1 (2025-02-18)

- The V1 API is deprecated and will be removed in a future release. Please use the V2 API instead. `#167 <https://github.com/iqm-finland/iqm-client/pull/167>`_

## Version 22.0 (2025-02-14)

- Refactor the transpilation code, make its details private, improve the docs.
  `#156 <https://github.com/iqm-finland/iqm-client/pull/156>`_
- By default `.transpile_insert_moves` now keeps any existing MOVE gates in the circuit.
  `#156 <https://github.com/iqm-finland/iqm-client/pull/156>`_
- Add the `delay` operation.  `#156 <https://github.com/iqm-finland/iqm-client/pull/156>`_

## Version 20.17 (2025-02-14)

- Fix DQA deserialization when `override_default_implementations` is not empty.
  `#166 <https://github.com/iqm-finland/iqm-client/pull/166>`_

## Version 20.16 (2025-02-07)

- Define `DDStrategy` as Pydantic `BaseModel` `#153 <https://github.com/iqm-finland/iqm-client/pull/153>`_
- Add unit tests to test `RunRequest` with dynamical decoupling `#153 <https://github.com/iqm-finland/iqm-client/pull/153>`_

## Version 20.15 (2025-02-03)

- Relax version ranges of `numpy`, `packaging`. `#165 <https://github.com/iqm-finland/iqm-client/pull/165>`_

## Version 20.14 (2025-01-28)

- Add `get_feedback_groups` method. `#162 <https://github.com/iqm-finland/iqm-client/pull/162>`_

## Version 20.13 (2025-01-13)

- Fix package publishing from ci, no functional changes. `#160 <https://github.com/iqm-finland/iqm-client/pull/160>`_

## Version 20.12 (2025-01-13)

- Drop support for Python 3.9. `#159 <https://github.com/iqm-finland/iqm-client/pull/159>`_
- Add optional security-scanned lockfile. `#159 <https://github.com/iqm-finland/iqm-client/pull/159>`_

## Version 20.11 (2025-01-03)

- Add `RESONANCE_COCOS_V1` API variant option for Resonance Cocos API v1. `#158 <https://github.com/iqm-finland/iqm-client/pull/158>`_
- Add `get_run_counts` method. `#158 <https://github.com/iqm-finland/iqm-client/pull/158>`_
- Add `get_supported_client_libraries` method. `#158 <https://github.com/iqm-finland/iqm-client/pull/158>`_

## Version 20.10 (2024-12-17)

- Fix Sphinx documentation build warnings `#155 <https://github.com/iqm-finland/iqm-client/pull/155>`_
- Enable Sphinx documentation build option to treat warnings as errors `#155 <https://github.com/iqm-finland/iqm-client/pull/155>`_

## Version 20.9 (2024-12-14)

- Added Python 3.12 support `#154 <https://github.com/iqm-finland/iqm-client/pull/154>`_
- Python 3.9 support is deprecated and will be removed in the future

## Version 20.8 (2024-11-29)

- Add `dd_mode` and `dd_strategy` to `CircuitCompilationOptions` and `RunRequest` `#152 <https://github.com/iqm-finland/iqm-client/pull/152>`_

## Version 20.7 (2024-11-26)

- Fix typo of `QUALITY` in `src/iqm/iqm_client/api.py` `#149 <https://github.com/iqm-finland/iqm-client/pull/149>`_

## Version 20.6 (2024-11-21)

- Improve version compatibility check to avoid it preventing usage of the client in any situation. `#150 <https://github.com/iqm-finland/iqm-client/pull/150>`_

## Version 20.5 (2024-11-19)

- Fixed client version compatibility check. `#148 <https://github.com/iqm-finland/iqm-client/pull/148>`_

## Version 20.4 (2024-11-18)

- `active_reset_cycles` added to `CircuitCompilationOptions` (in 20.2 it was only added to `RunRequest` making it
  difficult to use).

## Version 20.3 (2024-11-15)

- Add warning when initializing client with server that has incompatible version. `#145 <https://github.com/iqm-finland/iqm-client/pull/145>`_
- Improve error message when an endpoint returns a 404 error due to the server version not supporting the endpoint. `#145 <https://github.com/iqm-finland/iqm-client/pull/145>`_

## Version 20.2 (2024-11-15)

- Add `active_reset_cycles` circuit execution option, used for deciding between reset-by-wait and active reset (and how
  active reset cycles). `#146 <https://github.com/iqm-finland/iqm-client/pull/146>`_

## Version 20.1 (2024-10-30)

- Disable attestations on `gh-action-pypi-publish` to fix failing PyPI publishing `#143 <https://github.com/iqm-finland/iqm-client/pull/143>`_

## Version 20.0 (2024-10-30)

- Use dynamic quantum architecture for transpilation and validation. `#140 <https://github.com/iqm-finland/iqm-client/pull/140>`_
- Bugfix: `cc_prx` params fixed. `#140 <https://github.com/iqm-finland/iqm-client/pull/140>`_

## Version 19.0 (2024-12-16)

- Allow mid-circuit measurements and classically controlled PRX gates.
  `#136 <https://github.com/iqm-finland/iqm-client/pull/136>`_
- Deprecated native operations names `phased_rx` and `measurement` removed,
  use `prx` and `measure` instead.
  `#136 <https://github.com/iqm-finland/iqm-client/pull/136>`_

## Version 18.8 (2024-10-17)

- Fix MOVE gate validation for qubit mappings containing only some of the architecture qubits `#137 <https://github.com/iqm-finland/iqm-client/pull/137>`_

## Version 18.7 (2024-10-16)

- Fix list of endpoints supported by the V1 API. `#138 <https://github.com/iqm-finland/iqm-client/pull/138>`_

## Version 18.6 (2024-10-16)

- Add IQM Server API versioning support. `#135 <https://github.com/iqm-finland/iqm-client/pull/135>`_

## Version 18.5 (2024-10-15)

- Added `isort` formatting to the tox configuration, so it is automatically run when running
  `tox -e format`. `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_
- Bugfix: Fix the issue where the `CircuitCompilationOptions` was not used in local circuit
  validation when using the `submit_circuit` method. Improved testing to catch the bug.
  `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_
- Bugfix: MOVE gate validation now also works with more than one resonator. `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_
- More specific validation and transpilation errors. `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_
- Docs updated: mid-circuit measurements are allowed on stations with `cocos >= 30.2`. `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_
- Integration guide updated. `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_
- Circuit validation: All measurement keys must be unique. `#130 <https://github.com/iqm-finland/iqm-client/pull/130>`_

## Version 18.4 (2024-10-04)

- Do not verify external auth token expiration. This fixes IQM Resonance authentication. `#134 <https://github.com/iqm-finland/iqm-client/pull/134>`_

## Version 18.3 (2024-10-01)

- Remove unnecessary build files when publishing documentation. `#133 <https://github.com/iqm-finland/iqm-client/pull/133>`_

## Version 18.2 (2024-10-01)

- Add mitigation for failed authentication sessions. `#132 <https://github.com/iqm-finland/iqm-client/pull/132>`_

## Version 18.1 (2024-09-19)

- Add `IQMClient.get_dynamic_quantum_architecture`. `#131 <https://github.com/iqm-finland/iqm-client/pull/131>`_

## Version 18.0 (2024-10-16)

- Added the naive MOVE transpilation method for unified transpilation behavior for different external APIs. `#124 <https://github.com/iqm-finland/iqm-client/pull/124>`_
- Added class for compilation options `CircuitCompilationOptions` to allow for more fine-grained control over the compilation process. (breaking change)

  - `IQMClient.submit_circuit` now takes a `CircuitCompilationOptions` parameter instead of `max_circuit_duration_over_t2` and `heralding_mode`.
  - Moved the existing `max_circuit_duration_over_t2` parameter to `CircuitCompilationOptions`.
  - Moved the existing `heralding_mode` parameter to `CircuitCompilationOptions`.
  - Introduced new option `move_gate_validation` to turn off MOVE gate validation during compilation (ADVANCED).
  - Introduced new option `move_gate_frame_tracking` to turn off frame tracking for the MOVE gate (ADVANCED).
  - New options can only be used on stations with `CoCoS` version 29.9 or later that support the MOVE gate instruction. Otherwise, the options will be ignored.

## Version 17.8 (2024-08-26)

- Allow inspecting a run request before submitting it for execution. `#129 <https://github.com/iqm-finland/iqm-client/pull/129>`_

## Version 17.7 (2024-06-11)

- Update documentation. `#128 <https://github.com/iqm-finland/iqm-client/pull/128>`_

## Version 17.6 (2024-05-21)

- Move all data models to `iqm.iqm_client.models`. `#125 <https://github.com/iqm-finland/iqm-client/pull/125>`_
- Refactor user authentication and check authentication parameters for conflicts. `#125 <https://github.com/iqm-finland/iqm-client/pull/125>`_

## Version 17.5 (2024-05-06)

- Show full response error in all cases of receiving a HTTP 4xx error response. `#123 <https://github.com/iqm-finland/iqm-client/pull/123>`_

## Version 17.4 (2024-04-26)

- Raise ClientConfigurationError and display the details of the error upon receiving a HTTP 400 error response. `#120 <https://github.com/iqm-finland/iqm-client/pull/120>`_

## Version 17.3 (2024-04-24)

- Add new job states to support job delete operation in the backend. `#119 <https://github.com/iqm-finland/iqm-client/pull/119>`_

## Version 17.2 (2024-03-18)

- Use GitHub Action as a Trusted Publisher to publish packages to PyPI. `#116 <https://github.com/iqm-finland/iqm-client/pull/116>`_

## Version 17.1 (2024-03-08)

- Support both extended and simple quantum architecture specification. `#117 <https://github.com/iqm-finland/iqm-client/pull/117>`_

## Version 17.0 (2024-03-07)

- Extend quantum architecture specification to allow different loci for each operation. `#112 <https://github.com/iqm-finland/iqm-client/pull/112>`_
- Allow the `move` instruction natively.
- Validate instructions loci based on quantum architecture.
- Auto-rename deprecated instruction names to current names.

## Version 16.1 (2024-02-26)

- Remove multiversion documentation. `#115 <https://github.com/iqm-finland/iqm-client/pull/115>`_

## Version 16.0 (2024-02-07)

- Remove `circuit_duration_check` parameter from `RunRequest`. `#114 <https://github.com/iqm-finland/iqm-client/pull/114>`_
- Add `max_circuit_duration_over_t2` parameter to `RunRequest` to control circuit disqualification threshold. `#114 <https://github.com/iqm-finland/iqm-client/pull/114>`_

## Version 15.4 (2024-01-30)

- Add testing with python 3.11. `#113 <https://github.com/iqm-finland/iqm-client/pull/113>`_

## Version 15.3 (2024-01-12)

- Make network request timeouts reconfigurable for `abort_job`, `get_quantum_architecture`, `get_run`, and `get_run_status` via keyword argument `timeout_secs`. `#110 <https://github.com/iqm-finland/iqm-client/pull/110>`_
- Make network request timeouts reconfigurable globally via environment variable `IQM_CLIENT_REQUESTS_TIMEOUT`. `#110 <https://github.com/iqm-finland/iqm-client/pull/110>`_

## Version 15.2 (2023-12-20)

- Allow construction of `Circuit.instructions`  from a `tuple` of `dict`. `#109 <https://github.com/iqm-finland/iqm-client/pull/109>`_

## Version 15.1 (2023-12-19)

- Bump `pydantic` version to `2.4.2`. `#108 <https://github.com/iqm-finland/iqm-client/pull/108>`_

## Version 15.0 (2023-12-15)

- Update project setup to use `pyproject.toml`. `#107 <https://github.com/iqm-finland/iqm-client/pull/107>`_
- New instruction names: `phased_rx` -> `prx`, `measurement` -> `measure` (the old names are deprecated
  but still supported). `#107 <https://github.com/iqm-finland/iqm-client/pull/107>`_

## Version 14.7 (2023-12-07)

- Add API token support. `#102 <https://github.com/iqm-finland/iqm-client/pull/102>`_

## Version 14.6 (2023-11-17)

- Add CoCoS version to job metadata. `#104 <https://github.com/iqm-finland/iqm-client/pull/104>`_

## Version 14.5 (2023-11-15)

- Add platform version and python version to user agent. `#103 <https://github.com/iqm-finland/iqm-client/pull/103>`_

## Version 14.4 (2023-11-14)

- Require number of shots to be greater than zero. `#101 <https://github.com/iqm-finland/iqm-client/pull/101>`_

## Version 14.3 (2023-11-08)

- Update integration guide. `#99 <https://github.com/iqm-finland/iqm-client/pull/99>`_

## Version 14.2 (2023-11-08)

- Use `get_run_status` instead of `get_run` to check job status in `wait_for_compilation` and `wait_for_results`. `#100 <https://github.com/iqm-finland/iqm-client/pull/100>`_

## Version 14.1 (2023-10-19)

- Use latest version of `sphinx-multiversion-contrib` to fix documentation version sorting. `#98 <https://github.com/iqm-finland/iqm-client/pull/98>`_

## Version 14.0 (2023-09-15)

- Move `iqm_client` package to `iqm` namespace. `#96 <https://github.com/iqm-finland/iqm-client/pull/96>`_

## Version 13.4 (2023-09-11)

- Update integration guide. `#95 <https://github.com/iqm-finland/iqm-client/pull/95>`_

## Version 13.3 (2023-08-30)

- Improve tests. `#94 <https://github.com/iqm-finland/iqm-client/pull/94>`_

## Version 13.2 (2023-08-25)

- Use ISO 8601 format timestamps in RunResult metadata. `#93 <https://github.com/iqm-finland/iqm-client/pull/93>`_

## Version 13.1 (2023-08-11)

- Add execution timestamps in RunResult metadata. `#92 <https://github.com/iqm-finland/iqm-client/pull/92>`_

## Version 13.0 (2023-07-03)

- Add ability to abort jobs. `#89 <https://github.com/iqm-finland/iqm-client/pull/89>`_

## Version 12.5 (2023-05-25)

- Add parameter `heralding` to `RunRequest`. `#87 <https://github.com/iqm-finland/iqm-client/pull/87>`_

## Version 12.4 (2023-05-25)

- Add parameter `circuit_duration_check` allowing to control server-side maximum circuit duration check. `#85 <https://github.com/iqm-finland/iqm-client/pull/85>`_

## Version 12.3 (2023-05-03)

- Generate license information for dependencies on every release `#84 <https://github.com/iqm-finland/iqm-client/pull/84>`_

## Version 12.2 (2023-04-21)

- Revert moving Pydantic model definitions into `models.py` file. `#81 <https://github.com/iqm-finland/iqm-client/pull/81>`_

## Version 12.1 (2023-04-20)

- Add function `validate_circuit` to validate a submitted circuit for input argument correctness. `#80 <https://github.com/iqm-finland/iqm-client/pull/80>`_

## Version 12.0 (2023-04-18)

- Split `PENDING` job status into `PENDING_COMPILATION` and `PENDING_EXECUTION` `#79 <https://github.com/iqm-finland/iqm-client/pull/79>`_
- Add `wait_for_compilation` method. `#79 <https://github.com/iqm-finland/iqm-client/pull/79>`_

## Version 11.8 (2023-03-28)

- Bugfix: multiversion documentation has incomplete lists to available documentation versions `#76 <https://github.com/iqm-finland/iqm-client/pull/76>`_

## Version 11.7 (2023-03-10)

- Add utility function `to_json_dict` to convert a dict to a JSON dict. `#77 <https://github.com/iqm-finland/iqm-client/pull/77>`_

## Version 11.6 (2023-02-23)

- Improve error reporting on unexpected server responses. `#74 <https://github.com/iqm-finland/iqm-client/pull/74>`_

## Version 11.5 (2023-02-23)

- Improve multiversion docs builds. `#75 <https://github.com/iqm-finland/iqm-client/pull/75>`_

## Version 11.4 (2023-02-10)

- Add user agent header to requests. `#72 <https://github.com/iqm-finland/iqm-client/pull/72>`_

## Version 11.3 (2023-02-09)

- Fix multiversion docs publication. `#73 <https://github.com/iqm-finland/iqm-client/pull/73>`_

## Version 11.2 (2023-02-06)

- Reduce docs size. `#71 <https://github.com/iqm-finland/iqm-client/pull/71>`_

## Version 11.1 (2023-01-26)

- Fix docs version sort. `#70 <https://github.com/iqm-finland/iqm-client/pull/70>`_

## Version 11.0 (2023-01-20)

- Change type of `calibration_set_id` to be opaque UUID. `#69 <https://github.com/iqm-finland/iqm-client/pull/69>`_

## Version 10.3 (2023-01-04)

- Remove `description` from pydantic model fields. `#68 <https://github.com/iqm-finland/iqm-client/pull/68>`_

## Version 10.2 (2022-12-29)

- Add optional `implementation` field to `Instruction`. `#67 <https://github.com/iqm-finland/iqm-client/pull/67>`_

## Version 10.1 (2022-12-28)

- Raise an error while fetching quantum architecture if authentication is not provided. `#66 <https://github.com/iqm-finland/iqm-client/pull/66>`_

## Version 10.0 (2022-12-28)

- `RunResult.metadata.request` now contains a copy of the original request. `#65 <https://github.com/iqm-finland/iqm-client/pull/65>`_

## Version 9.8 (2022-12-20)

- Bugfix: `Circuit.metadata` Pydantic field needs default value. `#64 <https://github.com/iqm-finland/iqm-client/pull/64>`_

## Version 9.7 (2022-12-20)

- Add optional `metadata` field to `Circuit`. `#63 <https://github.com/iqm-finland/iqm-client/pull/63>`_

## Version 9.6 (2022-12-14)

- Reduce wait interval between requests to the IQM Server and make it configurable with the `IQM_CLIENT_SECONDS_BETWEEN_CALLS` environment var. `#62 <https://github.com/iqm-finland/iqm-client/pull/66>`_

## Version 9.5 (2022-12-05)

- Retry requests to the IQM Server if the server is busy. `#61 <https://github.com/iqm-finland/iqm-client/pull/61>`_

## Version 9.4 (2022-11-30)

- Add integration guide. `#60 <https://github.com/iqm-finland/iqm-client/pull/60>`_

## Version 9.3 (2022-11-23)

- Support OpenTelemetry trace propagation. `#59 <https://github.com/iqm-finland/iqm-client/pull/59>`_

## Version 9.2 (2022-11-17)

- New external token is now obtained from tokens file if old token expired. `#58 <https://github.com/iqm-finland/iqm-client/pull/58>`_

## Version 9.1 (2022-10-20)

- Update documentation. `#57 <https://github.com/iqm-finland/iqm-client/pull/57>`_

## Version 9.0 (2022-10-19)

- The method `IQMClient.get_quantum_architecture` now return the architecture specification instead of the top level object. `#56 <https://github.com/iqm-finland/iqm-client/pull/56>`_

## Version 8.4 (2022-10-17)

- Update documentation of Metadata. `#54 <https://github.com/iqm-finland/iqm-client/pull/54>`_

## Version 8.3 (2022-10-17)

- Improved error message when `qubit_mapping` does not cover all qubits in a circuit. `#53 <https://github.com/iqm-finland/iqm-client/pull/53>`_
- Better type definitions and code cleanup. `#53 <https://github.com/iqm-finland/iqm-client/pull/53>`, *`#52 <https://github.com/iqm-finland/iqm-client/pull/52>`*

## Version 8.2 (2022-10-10)

- Add method `IQMClient.get_quantum_architecture`. `#51 <https://github.com/iqm-finland/iqm-client/pull/51>`_

## Version 8.1 (2022-09-30)

- Change `Circuit.instructions` and `Instruction.qubits` from list to tuple. `#49 <https://github.com/iqm-finland/iqm-client/pull/49>`_

## Version 8.0 (2022-09-28)

- Remove settings from RunRequest, add custom_settings. `#48 <https://github.com/iqm-finland/iqm-client/pull/48>`_

## Version 7.3 (2022-09-28)

- Increase job result poll interval while waiting for circuit execution. `#47 <https://github.com/iqm-finland/iqm-client/pull/47>`_

## Version 7.2 (2022-09-08)

- Add description of calibration set ID of RunResult metadata in the documentation. `#45 <https://github.com/iqm-finland/iqm-client/pull/45>`_

## Version 7.1 (2022-09-08)

- Increase timeout of requests. `#43 <https://github.com/iqm-finland/iqm-client/pull/43>`_

## Version 7.0 (2022-09-02)

- Add calibration set ID to RunResult metadata. `#42 <https://github.com/iqm-finland/iqm-client/pull/42>`_

## Version 6.2 (2022-08-29)

- Enable mypy checks. `#41 <https://github.com/iqm-finland/iqm-client/pull/41>`_
- Update source code according to new checks in pylint v2.15.0. `#41 <https://github.com/iqm-finland/iqm-client/pull/41>`_

## Version 6.1 (2022-08-16)

- Add optional `calibration_set_id` parameter to `IQMClient.submit_circuit`. `#40 <https://github.com/iqm-finland/iqm-client/pull/40>`_

## Version 6.0 (2022-08-12)

- `IQMClient.close` renamed to `IQMClient.close_auth_session` and raises an exception when asked to close an externally managed authentication session. `#39 <https://github.com/iqm-finland/iqm-client/pull/39>`_
- Try to automatically close the authentication session when the client is deleted. `#39 <https://github.com/iqm-finland/iqm-client/pull/39>`_
- Show CoCoS error on 401 response. `#39 <https://github.com/iqm-finland/iqm-client/pull/39>`_

## Version 5.0 (2022-08-09)

- `settings` are moved from the constructor of `IQMClient` to `IQMClient.submit_circuit`. `#31 <https://github.com/iqm-finland/iqm-client/pull/31>`_
- Changed the type of `qubit_mapping` argument of `IQMClient.submit_circuit` to `dict[str, str]`. `#31 <https://github.com/iqm-finland/iqm-client/pull/31>`_
- User can now import from iqm_client using `from iqm_client import x` instead of `from iqm_client.iqm_client import x`. `#31 <https://github.com/iqm-finland/iqm-client/pull/31>`_

## Version 4.3 (2022-08-03)

- Parse new field metadata for job result requests to the IQM quantum computer. `#37 <https://github.com/iqm-finland/iqm-client/pull/37>`_

## Version 4.2 (2022-07-20)

- Update documentation to include development version and certain released versions in a subdirectory. `#36 <https://github.com/iqm-finland/iqm-client/pull/36>`_

## Version 4.1 (2022-07-12)

- Add support for authentication without username/password, using externally managed tokens file. `#35 <https://github.com/iqm-finland/iqm-client/pull/35>`_

## Version 4.0 (2022-06-28)

- Implement functionality to submit a batch of circuits in one job. `#34 <https://github.com/iqm-finland/iqm-client/pull/34>`_

## Version 3.3 (2022-06-02)

- Make `settings` an optional parameter for `IQMClient`. `#30 <https://github.com/iqm-finland/iqm-client/pull/30>`_

## Version 3.2 (2022-06-02)

- Add function `get_run_status` to check status of execution without getting measurement results. `#29 <https://github.com/iqm-finland/iqm-client/pull/29>`_

## Version 3.1 (2022-11-17)

- Update documentation to mention barriers. `#28 <https://github.com/iqm-finland/iqm-client/pull/28>`_

## Version 3.0 (2022-05-17)

- Update HTTP endpoints for circuit execution and results retrieval. `#26 <https://github.com/iqm-finland/iqm-client/pull/26>`_
- Requires CoCoS 4.0

## Version 2.2 (2022-04-26)

- Publish JSON schema for the circuit run request sent to an IQM server. `#24 <https://github.com/iqm-finland/iqm-client/pull/24>`_

## Version 2.1 (2022-04-19)

- Add support for Python 3.10. `#23 <https://github.com/iqm-finland/iqm-client/pull/23>`_

## Version 2.0 (2022-03-25)

- Update user authentication to use access token. `#22 <https://github.com/iqm-finland/iqm-client/pull/22>`_
- Add token management to IQMClient. `#22 <https://github.com/iqm-finland/iqm-client/pull/22>`_

## Version 1.10 (2022-02-22)

- Make `qubit_mapping` an optional parameter in `IQMClient.submit_circuit`. `#21 <https://github.com/iqm-finland/iqm-client/pull/21>`_

## Version 1.9 (2022-02-22)

- Validate that the schema of IQM server URL is http or https. `#20 <https://github.com/iqm-finland/iqm-client/pull/20>`_

## Version 1.8 (2022-02-01)

- Add 'Expect: 100-Continue' header to the post request. `#18 <https://github.com/iqm-finland/iqm-client/pull/18>`_
- Bump pydantic dependency. `#13 <https://github.com/iqm-finland/iqm-client/pull/13>`_
- Minor updates in docs. `#13 <https://github.com/iqm-finland/iqm-client/pull/13>`_

## Version 1.7 (2022-01-25)

- Emit warnings in server response as python UserWarning. `#15 <https://github.com/iqm-finland/iqm-client/pull/15>`_

## Version 1.6 (2021-12-15)

- Configure automatic tagging and releasing. `#7 <https://github.com/iqm-finland/iqm-client/pull/7>`_

## Version 1.5 (2021-11-23)

- Implement HTTP Basic auth. `#9 <https://github.com/iqm-finland/iqm-client/pull/9>`_

## Version 1.4 (2021-11-05)

- Increase default timeout. `#8 <https://github.com/iqm-finland/iqm-client/pull/8>`_

## Version 1.3 (2021-10-20)

### Features

- Document the native instruction types. `#5 <https://github.com/iqm-finland/iqm-client/pull/5>`_

## Version 1.2 (2021-10-19)

Fixes

- Remove unneeded args field from Circuit. `#4 <https://github.com/iqm-finland/iqm-client/pull/4>`_

## Version 1.1 (2021-10-08)

Fixes

- Changed example instruction phased_rx to measurement. `#2 <https://github.com/iqm-finland/iqm-client/pull/2>`_

## Version 1.0 (2021-08-27)

### Features

- Split IQM client from the Cirq on IQM library
