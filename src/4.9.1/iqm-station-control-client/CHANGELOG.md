# Changelog

## Version 15.1.1 (2026-12-08)

### Bug fixes

- Prepare package for the next release. No functional changes.

## Version 15.1.0 (2026-11-17)

### Bug fixes

- Restricting a DQA to a subset of its QPU components no longer keeps gate
  implementations that have no loci left, nor `override_default_implementation`
  entries that point to an implementation which was removed.

### Features

- Add `StorageInterface.get_sweep_results`, which returns the sweep results of a
  stored run without executor dependency.
- `StationControlExecutor.get_job` returns the timeline of a completed run job,
  approximated from the timestamps of its run.
- `DynamicQuantumArchitecture.sanitize` returns restricted copies of the
  architecture that only contain the QPU components having the required
  single-qubit gates. A disconnected architecture is optionally split
  into its connected components, largest first.
- `DynamicQuantumArchitecture.simplify` converts an IQM Star architecture into
  the equivalent simplified architecture without computational resonators,
  and with fictional qubit-qubit gates replacing the qubit-resonator gates.
- Deprecated `ObservationSetData.observation_ids`, now optional instead of
  required: computing it is a real cost for a query/get result that not
  every backend can afford to pay. Use
  `StorageInterface.get_observation_set_observations` instead, which works the
  same way for every backend. Accessing the attribute now warns; constructing,
  serializing, or merely holding an instance does not. Nothing breaks:
  `StationControlStorage` keeps returning a real, working value for it.

## Version 15.0.0 (2026-11-03)

### Breaking changes

- `StorageInterface.query_runs`, `query_observations`, `query_observation_sets`,
  and `query_sequence_metadatas` now return a lazy `Iterator` instead of
  `ListWithMeta`; each implementation fetches pages internally as the iterator
  is consumed. The `offset` query parameter is no longer supported (passing it
  logs a `DeprecationWarning` and is otherwise ignored). `limit` still caps the
  total number of items returned, but not passing it (or passing 0 or a
  negative number) now means "return every matching item" instead of
  defaulting to 20: the caller shouldn't have to think about pagination to get
  a complete result.
- `StorageInterface.create_observations` now returns `list[ObservationData]`
  instead of `ListWithMeta[ObservationData]`; implementations log save errors
  as a warning instead of returning them via `.meta.errors`, and return
  whichever observations were actually saved. Callers needing an
  all-or-nothing guarantee must check the returned count themselves.
- The above is a Python API change only; no REST API changes are involved,
  and no server upgrade is required for it. Old clients keep working against
  new servers, and new clients keep working against old servers.

### Bug fixes

- `StationControlClient` no longer calls the server's `/about` endpoint and
  checks for client/server version compatibility on every construction. The
  check compared the client's own package version against the server's,
  which bumps for all kinds of unrelated reasons and made the warning
  unreliable, and it could log the same compatibility warning repeatedly in
  a process that constructs more than one client.
- `CircuitJobDefinition.shots` and `CircuitJobDefinition.active_reset_cycles`
  (`PostJobsRequest.shots` and `PostJobsRequest.active_reset_cycles`) now have
  an upper bound of 2**64 - 1 (max u64). Previously arbitrarily large values
  were accepted by validation but caused job serialization to crash later with
  `TypeError: Integer exceeds 64-bit range`, leaving the job stuck instead of
  failing cleanly.

### Features

- Added support for iterations, including new models in
  `iqm.station_control.interface.models.iteration`.
- `StationControlClient` now reuses one HTTP session (connection pool with
  keep-alive) for all requests instead of opening a new connection per request,
  which removes the repeated DNS lookup, TCP connect and TLS handshake cost.
- Added `StationControlClient.close()` to release the pooled connections.
- Added `StorageInterface.close()`, a no-op by default, mirroring
  `ExecutorInterface.close()`. `StationControlExecutor.close()` and
  `StationControlStorage.close()` now close their client's HTTP session.
- Job executors now render notebook-aware progress bars in Jupyter, matching the
  progress display already used elsewhere in the client.
- `ExecutorInterface` gained a `close()` lifecycle method (default no-op)
  for releasing resources an executor owns before it is replaced. Part of
  the fix for a bug where resetting the runtime could leave a previous
  in-process `StationEngine` running in the background.
  `StationControlExecutor.close()` is a no-op, since it owns no local
  resources.
- `ObservationFinder.get_gate_fidelity` now returns correct metric values
  for metrics with specific suffixes. `ObservationFinder` can handle dut_fields
  that only differ in the suffixes.

## Version 14.0.0 (2026-09-29)

### Breaking changes

- Remove old `StationControlClient` and `StationControlInterface` classes.
  They were already replaced by the new implementation earlier by
  `StationControlExecutor(ExecutorInterface)` and
  `StationControlStorage(StorageInterface)`, but the old client
  implementation was still kept around, until this MR which removes
  it permanently. No functional changes in this MR.
- `ExecutorInterface.get_experiment_configuration` signature changed.
  It returns now a plain `dict` instead of `ExperimentConfiguration`
  class to avoid cyclical dependency between `station-control-client`
  and `cpc`.

### Bug fixes

- Fix issue in rendering of progressbar in jupyter notebooks causing memory leak
  by replacing runtime widget with simple HTML.
- Restored elapsed time, ETA, and rate information in notebook progress bars.
- Fixed Station Control job progress reporting so notebook progress bars switch
  from queue status to sweep execution progress at the start of execution.

### Features

- `StorageInterface.get_dut_fields` is now deprecated. It scans every field
  ever observed for a DUT regardless of actual query need; prefer filtering
  observations directly (e.g. by tags or observation set).
- Register `surface_code_memory` as a `QONSystemMetric` method in
  `QONMetricRegistry`.
- Change `QONSystemMetric` parsing to correctly handle metric name suffixes.
- Add new `StationControlClient(Serializable)` class which will replace the old
  `StationControlClient` (still kept for backwards compatibility but
  shouldn't be used). This is a shared HTTP client implementation for
  `StationControlExecutor(ExecutorInterface)` and
  `StationControlStorage(StorageInterface)`, and there shouln't be a need
  to use this directly, unlike the old client implementation, but user should use
  executor and storage implementations instead.
- Add new `ExecutorInterface` interface.
- Add new `StorageInterface` interface.
- Add new `JobTracker(ABC, Generic[T_JobDefinition])` interface.
- Add new `StationControlExecutor(ExecutorInterface)` implementation.
- Add new `StationControlStorage(StorageInterface)` implementation.
- `StorageInterface.get_observation_set_observations`, `get_calibration_set`,
  and `get_calibration_set_quality_metric_set` now return `ObservationData`
  instead of the lighter-weight `ObservationLite`, exposing `dut_label`,
  `source`, `tags`, and `observation_set_ids` on every observation returned by
  these methods. `CalibrationSet` and `QualityMetricSet` are now
  `ObservationSetWithObservationData` (a list of `ObservationData`) rather
  than `ObservationSetWithObservations` (a list of `ObservationLite`). This is
  backward compatible: `ObservationData` is a superset of `ObservationLite`,
  so existing code that only reads the common fields keeps working unchanged.
- Added `ObservationData.from_observation_lite()`, a classmethod that
  upgrades an `ObservationLite` into an `ObservationData`, filling in
  placeholder values for `dut_label`, `source`, and `tags` when they can't be
  derived from the lite observation. Intended for `StorageInterface`
  implementations that only have `ObservationLite` data on hand and need to
  satisfy the interface's return type.
- Added suffix parsing to `QONCharacterization`.

## Version 13.0.0 (2026-07-07)

### Breaking changes

- `QONControllerSetting` attribute names changed. Now reflects better the observations.

### Bug fixes

- Prevented Core API artifact download premature EOS for the streaming job artifacts
- Switch from pinned `requests` dependency to range.
- Domain changed from meetiqm.com to iqm.tech
- Switch from pinned dependencies to ranges for the bare package installation.

### Features

- Added absolute timeout logic to the `StationControlClient.run()` method to
  prevent infinite polling. Defaults to 3 hours (10800 seconds), but can be
  configured using the `StationControlClient.timeout_secs` attribute.
- Improved security in StationControlClient by stripping authorization
  headers on plain HTTP calls and blocking automatic redirects for
  mutating requests. The client will now actively warn or raise errors
  instead of proceeding silently.
- Add optional dependency groups with pinned versions to `iqm-station-control-
  client`:
  - `pin-iqm`: pins inter-IQM package dependencies to the exact versions that
    are tested and released together.
  - `pin-all`: like `pin-iqm`, but additionally pins all transitive third-party
    dependencies to exact locked versions.
- Added SweepDefinitionLite as a lightweight alternative to SweepDefinition.
- Pin `pydantic` dependency minor version to `2.12` to avoid a breaking change
  in serialization logic.

## Version 12.1.0

### Bug fixes

- Fix `Internal Server Error` when running CUDAQ by changing how
  `iqm.pulse.CircuitOperation` is imported.

### Features

- Adds `QONGateCharacterization` for parsing
    `characterization.gate_properties.*` observations.
- Adds `QONGateDefinition` for parsing `gate_definitions.*` observations.

## Version 12.0.0 (2025-11-19)

### Breaking changes

- `IqmServerClient` was removed from the `iqm-station-control-client` package.
  Use the new REST-based `_IQMServerClient` in the `iqm-client` package.

### Features

- Add new circuit and job related models to station control interface,
  used in IQM client when serializing/deserializing data in IQMServer communication
- Deprecate `observation_ids` in `ObservationSetWithObservations`, use `observations` instead.
  This is to unify the data with IQMServer.
- `StationControlClient` now accepts the `token` and `tokens_file` parameters,
  and can use the `IQM_TOKEN` and `IQM_TOKENS_FILE` environment variables
  to get the authentication token.
- In case major versions differ, log warning instead of raising an error in the python package
  version compatibility check when connecting to station-control server with
  `iqm.station_control.client.station_control.StationControlClient`.
- `StationControlClient` now accepts the `token` and `tokens_file` parameters,
  and can use the `IQM_TOKEN` and `IQM_TOKENS_FILE` environment variables
  to get the authentication token.
- In case major versions differ, log warning instead of raising an error in the python package
  version compatibility check when connecting to station-control server with
  `iqm.station_control.client.station_control.StationControlClient`.

### Bug fixes

- Restrict RunDefinition fields to fix issues with serializing None and roundtrip resulting in empty dictionary.
- Fix python package compatibility version check when connecting to station-control server.

## Version 11.3.0 (2025-10-23)

### Bug fixes

- Fix issue with meth:`.IqmServerClient.get_job` which failed to convert the server status (int) correctly
  to `.JobExecutorStatus`.

## Version 11.2.0 (2025-10-06)

### Features

- Deprecate "application/octet-stream" for protobuf data, use "application/protobuf" instead.
- Deprecate "detail" in server errors, use "message" instead to be consistent with IQM Server.
- Update dependencies.

## Version 11.1.0 (2025-10-03)

### Bug fixes

- Skip following mypy imports to iqm-data-definitions until errors are fixed.

## Version 11.0.0 (2025-09-30)

### Breaking changes

- Change `QON.locus` to `QON.locus_str` to match the common nomenclature.

## Version 10.2.0 (2025-09-17)

### Bug fixes

- Abort pending jobs on SC restart

## Version 10.1.0 (2025-09-12)

### Features

- Update dependency on exa-common

## Version 10.0.0 (2025-09-12)

### Breaking changes

- ObservationSetType is now `StrEnum` instead of the old `Literal`.

## Version 9.18.0 (2025-09-03)

### Features

- Enable ruff rule for missing annotations and mark exemptions.

## Version 9.17.0 (2025-08-20)

### Features

- add `ObservationFinder.get_qubit_frequency` to retrieve qubit frequencies.

## Version 9.16.0 (2025-08-20)

### Bug fixes

- Add explicit cross-component requirements

## Version 9.15.0 (2025-08-18)

### Features

- Change the name of metric observations generated by `ReadoutRandomizedCorrelations` from "readout_rb" to "rrc".

## Version 9.14.0 (2025-08-14)

### Bug fixes

- Fixed an issue where the `IQMServerClient` was not correctly handling the retrieval of channel properties.

## Version 9.13.0 (2025-08-12)

### Features

- Fix Pydantic RootModel related mypy warnings.

## Version 9.12.0 (2025-08-08)

### Features

- QON subclasses are now pydantic dataclasses.
- Modifies typing of QON subclasses to validate some of the inputs using regex.
- Add `QONMetricRegistry` to register parsing of QON metric subclasses for different methods.
- Refactor `QONMetric` into a base class, with new subclasses `QONGateMetric` and `QONSystemMetric` to handle gate-related and gate-unrelated metric generation.
- Add more strict regex validation on QON subclasses.
- Update tests to reflect the new structure and validation rules.

## Version 9.11.0 (2025-08-07)

### Features

- Fix naming conventions related to Pulse level access as `Pulla`.

## Version 9.10.0 (2025-08-07)

### Features

- Small improvements to QON.

## Version 9.9.0 (2025-07-23)

### Bug fixes

- Relax PyYAML and opentelemetry-exporter-otlp dependencies

## Version 9.8.0 (2025-07-16)

### Features

- Unified parsing of observation names.

## Version 9.7.0 (2025-07-10)

### Bug fixes

- Better error handling when using IQM Server.

## Version 9.6.0 (2025-07-09)

### Features

- Enable mypy type checking in CI and add temporary type ignores to the source code.

## Version 9.5.0 (2025-07-07)

### Features

- Improve documentation.

## Version 9.4.0 (2025-06-26)

### Bug fixes

- Bump default timeout from 120 to 600

## Version 9.3.0 (2025-06-25)

### Bug fixes

- Fix DQA deserialization when `override_default_implementations` is not empty.

## Version 9.2.0 (2025-06-25)

### Bug fixes

- Fix failing type checks in mypy.

## Version 9.1.0 (2025-06-24)

### Bug fixes

- Requests now always have User-Agent header.

## Version 9.0.0 (2025-06-13)

### Features

- Reintroduce `.StationControlInterface` and make both `.StationControlClient` and `.IQMServerClient` inherit it
  to implement the same interface.
- Add new methods to `StationControlInterface`, implemented by `StationControlClient`. `IQMServerClient` doesn't
  implement these new methods yet, but raises `NotImplementedError` instead.

  - `get_default_calibration_set`
  - `get_default_calibration_set_observations`
  - `get_dynamic_quantum_architecture`
  - `get_default_dynamic_quantum_architecture`
  - `get_static_quantum_architecture`

- Support also string UUIDs in `StationControlClient` methods, instead of only `UUID` objects. This always worked in
  practice, since UUIDs were instantly serialized to strings anyway. However, it gave type warnings for the users
  when string given. No functional changes, but no more type warnings.

### Breaking changes

- Remove `StationControlClient.init`, `StationControlClient.get_calibration_set_values` and
  `StationControlClient.get_latest_calibration_set_id` methods. Those aren't REST API related
  and needed only by Pulla for now, and they don't belong to `StationControlInterface` since there is already
  `StationControlInterface.query_observation_sets`,
  `StationControlInterface.get_observation_set` and
  `StationControlInterface.get_observation_set_observations`
  which can be used for the same purpose. `IQMServerClient` still has the original methods
  and it should be later refactored to implement the same interface as `StationControlClient`.

## Version 8.1.0 (2025-06-13)

### Features

- Improve docstring for `interface.models.JobExecutorStatus`.

## Version 8.0.0 (2025-06-12)

### Breaking changes

- Rename `JobStatus` to `JobExecutorStatus` in order to reduce confusion with CoCos models.
- Rename some `JobExecutorStatus` statuses to be more descriptive.

## Version 7.1.0 (2025-06-10)

### Features

- Update dependency on exa-common

## Version 7.0.0 (2025-06-02)

### Features

- Revert some changes.

## Version 6.0.0 (2025-05-30)

### Features

- Rename JobStatus entries to be more descriptive.

## Version 5.0.0 (2025-05-28)

### Breaking changes

- `.JobData.job_error` now has separate fields for user error message and full error log, instead of only
  containing the full error log.

## Version 4.2.0 (2025-05-23)

### Bug fixes

- Use explicit UTF-8 encoding for JSON data in HTTP requests.

## Version 4.1.0 (2025-05-21)

### Features

- Fix cocos path in ruff isort to run isort for cocos correctly.

## Version 4.0.0 (2025-05-16)

### Breaking changes

- Renamed two methods in station_control.client.serializers.task_serializers:
  - `serialize_run_task_request` to `serialize_run_job_request`
  - `serialize_sweep_task_request` to `serialize_sweep_job_request`
- Removed `SweepStatus`

### Features

- Reworked client methods to work with new station-control endpoints for job management.
- Added `JobStatus` model (previously in station-control).

## Version 3.17.0 (2025-05-12)

### Features

- Update dependency on exa-common

## Version 3.16.1 (2025-05-12)

- Test patch versioning, no functional changes.

## Version 3.16.0 (2025-04-22)

### Features

- Update dependency on exa-common

## Version 3.15.0 (2025-04-11)

### Bug fixes

- Update license

## Version 3.14.0 (2025-04-10)

### Bug fixes

- Fix broken iqm-server-client initialization

## Version 3.13.0 (2025-04-07)

### Features

- Add partial IQM Server backend support to Station Control client to enable Pulla usage through IQM Server

## Version 3.12.0 (2025-04-07)

### Features

- Fix package version in published docs footers.

## Version 3.11.0 (2025-04-03)

Feature

- Enable PEP 604 in linting rules.

## Version 3.10.0 (2025-04-03)

### Features

- Add versioning for station control API.

## Version 3.9.0 (2025-04-02)

### Features

- Update the documentation footer to display the package version.

## Version 3.8.0 (2025-03-19)

### Bug fixes

- Update dependency on exa-common

## Version 3.7.0 (2025-03-11)

### Features

- Bump pulla

## Version 3.6.0 (2025-03-07)

### Bug fixes

- Fix error message formatting of server-side errors.

## Version 3.5.0 (2025-03-05)

- Bump station control dependencies

## Version 3.4.0 (2025-03-05)

### Features

- Remove general RequestError and use new specific error classes instead, and improve error handling in general.
- Start using new "DELETE sweeps/{sweep_id}" endpoint instead of the deprecated one.
- Use HTTPStatus code names instead of numbers for better clarity. No functional changes.
- The `/docs` endpoint shows relevant metadata, e.g. the package version.

## Version 3.3.0 (2025-02-28)

### Features

- Add `StationControlClient.get_exa_configuration` that returns the recommended EXA configuration from the server.

## Version 3.2.0 (2025-02-28)

### Bug fixes

- Bump exa-common

## Version 3.1.0 (2025-02-27)

### Features

- Bump EXA version.

## Version 3.0.0 (2025-02-27)

### Breaking changes

- It is no longer possible to submit sweeps in the legacy readout format (settings without readout instructions
  in the playlist).
- Removed deprecated `StationControlClient.get_chad` and `StationControlClient.get_qubit_design_properties`.
- Removed deprecated field `SweepDefinition.playlists` use `.playlist` instead.

## Version 2.20.0 (2025-02-19)

- Bump station-control dependencies.

## Version 2.19.0 (2025-02-18)

Bump exa-data, iqm-data-definitions versions.

## Version 2.18.0 (2025-02-04)

### Features

- Refactor codebase to new lint rules. No functional changes.

## Version 2.17.0 (2025-02-04)

### Features

- Refactor codebase to new lint rules. No functional changes.

## Version 2.16.0 (2025-01-30)

### Features

- Implement callback to display progress bars for task execution

## Version 2.15.0 (2025-01-28)

### Features

- Support broader range of `numpy` versions and verify compatibily with ruff, see migration guide `https://numpy.org/doc/stable/numpy_2_0_migration_guide.html`.

## Version 2.14.0 (2025-01-28)

### Features

- Bump exa-common.

## Version 2.13.0 (2025-01-27)

### Features

- Bump version for an updated repo organization. No functional changes.

## Version 2.12.0 (2025-01-24)

### Features

- Add serialisation and deserialisation for channel properties

## Version 2.11.0 (2025-01-10)

### Features

- Log meta.errors is station control responses automatically.

## Version 2.10.0 (2025-01-08)

### Features

- Remove gitlab links from public pages.

## Version 2.9.0 (2024-12-30)

### Features

- Minor typos fixed.

## Version 2.8.0 (2024-12-30)

### Features

- Change license info to Apache 2.0.

## Version 2.7.0 (2024-12-17)

### Features

- Remove hardcoded iqm-internal links from docstrings

## Version 2.6.0 (2024-12-12)

### Features

- Bump exa-experiments

## Version 2.5.0 (2024-12-10)

### Features

- Make `observation_ids` in `ObservationSetUpdate` optional. `SW-926`

## Version 2.4.0 (2024-12-09)

### Features

Fix extlinks to MRs and issues in sphinx docs config

## Version 2.3.0 (2024-12-05)

### Features

- Fix intersphinx reference paths in docs

## Version 2.2.0 (2024-12-05)

### Features

- Add `characterization-set` to observation set pydantic model. `SW-845`

## Version 2.1.0 (2024-12-04)

### Features

- Bump version for an updated repo organization. No functional changes.

## Version 2.0.0 (2024-11-22)

### Breaking changes

- This is only a bug fix MR, however it's technically a breaking change for station-control since the fix
  required us to change how list objects are serialized/deserialized and thus, station-control need to use
  different syntax for that from now on. exa-repo or other clients shouldn't be affected, so from their perspective
  this should be considered a minor release.

### Bug fixes

- Fix `NaN` and `Inf` serialization for float values, serializing them to `NaN` and `Inf` instead of `None`.
  This affected only when serializing list of objects at once (for example when saving multiple observations),
  endpoints dealing with single object were working as expected.

## Version 1.23.0 (2024-11-19)

### Features

- Bump version for an updated repo organization. No functional changes.

## Version 1.22.0 (2024-11-15)

### Bug fixes

- Remove iqm-internal web links in customer docs artifacts.

## Version 1.21.0 (2024-11-12)

### Features

- Allow extra attributes for ObservationDefinition 1.) to allow older server versions to accept newer versions
  with added attributes, and 2.) to make it possible to convert inheriting classes to ObservationDefinition without
  removing extra attributes. Part of.

## Version 1.20.0 (2024-11-11)

### Features

- Adds "gbc-set" observation set type.

## Version 1.19.0 (2024-11-08)

### Features

- New changelog workflow, no functional changes.

## Version 1.18 (2024-10-30)

- Bump Pydantic to version 2.9.2.
- Bump `iqm-exa-common` to version 25.14.

## Version 1.17 (2024-10-25)

- Update `iqm-exa-common` to version 25.13 and bump NumPy to version 1.25.2.

## Version 1.16 (2024-10-24)

- Update `iqm-exa-common` to 25.12
- Use function `convert_sweeps_to_list_of_tuples` from exa-common to sweep conversion

## Version 1.15 (2024-10-23)

### Features

- Add optional `wait_task_completion` boolean parameter (default `True`) to station control client's `run()`.
  If set to `False`, `run()` won't wait/poll for the task completion, but instead returns immediately after it
  receives the initial response. This feature can be used to implement async-like workflows which is not blocked
  by the task execution.

## Version 1.14 (2024-10-11)

- Update `iqm-exa-common` to version 25.11.

## Version 1.13 (2024-10-02)

- Update `iqm-data-definitions` to version 2.0.

## Version 1.12 (2024-09-26)

- Bugfix: JSON serialization error when saving array-valued observations that are non-contiguous memory. (in particular eg this happened from the IntegrationWeights experiment analysis).

## Version 1.11 (2024-09-23)

### Features

- Update `iqm-exa-common` to version 25.9.

## Version 1.10 (2024-09-20)

### Features

- Add optional client side fallback to fetch chip design records from QCM API.

## Version 1.9 (2024-09-11)

### Features

- Update exa-common.

## Version 1.8 (2024-08-26)

- Update `exa-common` to 25.7.

## Version 1.7 (2024-08-23)

### Features

- Support empty settings field in sweep serialization.

## Version 1.6 (2024-08-16)

### Features

- Update `iqm-exa-common` to 25.6.

## Version 1.5 (2024-08-15)

### Features

- Add method `get_chip_design_record` to `StationControlClient`

## Version 1.4 (2024-07-23)

### Features

- Field `feedback_signal_label` added to `ThresholdStateDiscrimination` (an acquisition
  method in programmable readout).
  The label is used to specify a signal that a `ConditionalInstruction` can act on.

## Version 1.3 (2024-07-12)

### Features

- Bump exa-common to 25.4

## Version 1.2 (2024-07-05)

### Features

- Bump exa-common to 25.3

## Version 1.1 (2024-07-04)

### Features

- Bump exa-common to 25.2.

## Version 1.0 (2024-07-02)

### Features

- Package `iqm-exa-backend-client` is renamed to `iqm-station-control-client`.
  No functional changes to `iqm-exa-backend-client` version 59.4.
