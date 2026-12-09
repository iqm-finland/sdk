# Changelog

## Version 16.1.1 (2026-12-08)

### Bug fixes

- Prepare package for the next release. No functional changes.

## Version 16.1.0 (2026-11-17)

### Features

- Add QuantumOp `cc_rz` that does a conditional RZ rotation
- Gate implementation `CCVirtualRZ_Composite` that implements `cc_rz`.
  - Registers `cc_prx` so we don't need to redefine the
    `control_delays` separately for `cc_rz` and `cc_prx`.
  - Implemented as a minimum duration zero-amplitude `IQPulse`
    with a `phase_increment` that is set to the desired rotation
    angle.
- `MeasureBoxes.multiplex` performance improved by staging
  the final MeasureBoxes and only finalizing at the end.
- Add `slepian_crf_crf` to `iqm.pulse.gates.default_gates`.

### Bug fixes

- Fix that short back-to-back mid circuit measurements were not scheduled
  properly in systems with Zurich Instruments SHFQA.

## Version 16.0.0 (2026-11-03)

### Breaking changes

- The implementation `DriveCrosstalk` renamed to
  `ScaledWaveformCancellation` and the QuantumOp to
  `drive_crosstalk_cancellation`.
- `drive_crosstalk_cancellation` is now a arity 2 `QuantumOp`, calibrated
  on all pairs of qubits that have drive.
- All GateImplementations that require routing must have the
  `"routing_locus"` parameter in their calibration data.
- Any calibration data for routed GateImplementations specific to a particular
  routing locus must be under the correspondingly named node.

### Bug fixes

- If the station does not advanced fast feedback, a default
  feedback key `"__FAST_FEEDBACK"` is used for routing
  all fast feedback signals. Before this, some schemes of fast
  feedback would fail unnecessarily.
- Fix `MeasureBoxes` multiplexing bug with multiple probes
  that could cause slightly inoptimal timings (especially
  with `measure.fast_constant`)
- Raised the minimum `python-rapidjson` version to 1.25. Older versions have no
  Python 3.14 wheels, forcing a slow source build (and occasional CI timeouts)
  when testing on 3.14.

### Features

- Attribute `GateImplementation.routing_locus_function` returns the
  possible routing loci (valid targets for routing) for a given
  gate locus. By default: a trivial function returning an empty
  set, corresponding to no routing needed.
- Attribute `GateImplementation.routed_parameters` defines which
  parameters should go under the routing locus in the gate
  calibration settings.
- Add the DDROP reset-and-measure gate that is applying simultaneous drives on
  the probe line and the qubit to unconditionally reset it to the
  ground state: `DDROP_Measure_Reset_Constant`,
  `DDROP_Measure_Reset_CustomWaveforms`.
- Add and expose the `Measure_CosineRiseFall` and
  `Measure_SuperGaussianRiseFall` implementations for the `measure` gate.
- Add the `SuperGaussianRiseFall` waveform.
- Add a locus mapping `three_qubit_cqc`, that obtains the possible
  three-qubit loci that can perform a CQC gate.
- Register the `measure_012` gate also for the composite gate implementation
  class `Move_Measure_Composite`.
- Add `fast_constant_bias` measure implementation, combining existing fast and
  biased measure.
- Add the locus mapping function `two_component_first_drive_flux_readout`.
- Change the `locus_mapping_function` of all gates inheriting
  from `MOVE_CustomWaveforms` from `two_component_one_flux_coupler_flux` to
  `two_component_first_drive_flux_readout`.
- Sets default value for `neighborhood` to `1` in `resolve_timebox`.
- Defines interface for IQM Pulse through `__init__.py`.

## Version 15.0.0 (2026-09-29)

### Breaking changes

- `ScheduleBuilder.timebox_to_schedule` no longer calls `ScheduleBuilder._finish_schedule`
  on the result.
- `iqm.pulse.validation.validate_instruction_and_wf_length` is now private.
- `iqm.pulse.validation.validate_channel` is now private.
- `iqm.pulse.validate.validate_awg_and_schedule_compatibility` is now called
  `validate_channel_and_instrument_compatibility`.

### Bug fixes

- Zero-duration `VirtualRZ` instructions are now commuted through
  `ConditionalInstruction`, since we currently cannot fuse the `VirtualRZ` to
  the `Wait` outcome.
- MultiplexedProbeTimeBoxes are padded to hard boxes in scheduling
  so that they are not scheduled ALAP if the parent box is.
- Fix bug in `ABC_Constant_smooth`, so that all three instructions
  use granularity properly to align them, avoiding errors.
- Fix MeasureCustomWaveforms integration stop dead time being too
  short if there are more than 8 qubits per probe line.
- block_neighbors = True logic fixed (could generate more than 2
  ReadoutTriggers).
- measure multiplexing function now works correctly with more
  than 2 groups (e.g. created by the aforementioned neighbor blocking).
- Fix `apply_move_gate_phase_corrections` calculating wrong
  detuning correction in case a single `MoveMarker` instance
  appears in multiple move sandwiches that have different
  durations.
- `fuse_iq_pulses` no longer sets `scale_i`/`scale_q` to 1.0 for a fused pulse
  component (I or Q) that is entirely silent (all-zero samples). It is now set
  to 0.0, because the component carries no signal. Previously this could cause
  a spurious "sum of squared amplitude scales must be ≤1" error, e.g. for
  `ConditionalReset` on loci where only one quadrature is actually driven.

### Features

- Standalone VirtualRZ instructions are now of duration 0, and are
  automatically fused into the next IQPulse instruction (or flushed
  if there is no next IQPulse instruction). This allows for more
  efficient pulse sequences, as the VirtualRZ instructions do not
  require any time to be executed on the hardware.
- Make CosineRiseFallDerivative, ModulatedCosineRiseFall,
  and Slepian canonical waveforms
- Add new readout operation for three state readout, `measure_012`
- Add DriveCrosstalk to exposed gate implementations.
- Measure_CustomWaveforms now has an optional calibration parameter
  `block_neighbors` (default: False). When set to True, the measure
  will block neighboring qubits.
- In `apply_move_gate_phase_corrections` allow for MOVE operations
  to be applied between two qubits, `QPUC-620`.
- Add the mapping `two_qubit_cxc`, which is used to register the
  composite Move-nCZ-Move gate between two qubits allowing for the case
  of the central component being a qubit or a computational resonator,
  `QPUC-620`.
- Bump iqm-data-definitions dependency to `>=3.0,<4`.
- Support for global fast feedback in ConditionalInstructions
  and measure implementations (note: if the station does not
  support global feedback, there is no change in the behavior of
  fast feedback).
- Correct scheduling in the case
  of a single drive line listening to multiple feedback sources.
- Virtual fast feedback channels are now generated dynamically
  for every unique (feedback label, target) pair.
- cc_prx control_delays can now be given as a single value
  (list of length 1) which corresponds to using the same
  delay for all feedback channels.
- Bumps minimum NumPy version to 2.2 after 2.1 has reached its EOL.
- Added locus mapping function `one_component_readout` for components
  with readout.
- Added measure implementation `Component_Measure_Constant` whose locus
  mapping function is `one_component_readout`.

## Version 14.0.0 (2026-07-07)

### Breaking changes

- ``QuantumOp`` now has an attribute ``aggregator_class`` that is populated
  for factorizable operations, instead of ``QuantumOp.factorizable`` (the
  latter is retained as a property that is derived from the former).
- `GateImplementation.special_implementation` removed as unnecessary.
- `ScheduleBuilder.__init__`  signature changed to use `StationProperties`.
- `StationProperties` contents changed.
- Removed `iqm.pulse.playlist.channel.get_channel_properties`.
- Removed `iqm.pulse.playlist.get_channel_properties_from_station_settings`.

- `GateImplementation.get_locus_mapping_name` and `GateImplementation.get_custom_locus_mapping`
  are removed. Instead the locus mapping is now always created by
  `GateImplementation.get_locus_mapping`. Locus mapping names do not exist anymore.

### Bug fixes

- CompositeGates that do not need calibration can no longer be instantiated for
  arbitrary loci.
- Domain changed from meetiqm.com to iqm.tech
- Switch from pinned dependencies to ranges for the bare package installation.

### Features

- Added class MeasureBoxes that allows uniform handling (including
  multiplexing) of measure implementation return types.
- All measure implementations now return MeasureBoxes with their
  call method.
- Measure implementations are refactored, reducing boilerplate and
  improving extendability.
- ProbePulse_CustomWaveForms_noIntegration renamed to
  NoAcqusition_Measure_CustomWaveForms for consistency.
- Add a subclass of `TripleFluxPulseGate` using the Slepian pulse shape
  for the coupler.
- Register and expose both CRF and Slepian triple fast flux implementations.
- Add new gate implementation class `TripleFluxPulseGate` for two-qubit
  gates with fast flux on both qubits and the coupler.
- Add `Move_Measure_Composite` implementation that allows measuring
  components without probe lines (such as computational resonators).
- Add `has_virtual_drive` attribute to `StationProperties`
  to be able to distinguish components that have a physical drive
  controller from components with a virtual drive channel,
  which can only apply virtual phase corrections but no PRX gates.
- Adds a new gate `coupler_move`
- Adds new implementations for this gate `CouplerMOVE_CRF` and `CouplerMOVE_CRF_CRF`
- Move_Measure_Composite implementation directly sets readout label for
  the correct component. We don't need to fix the label in the
  post-processing anymore.
- Expose `modulation_frequency` parameter of `IQPulse`
  in `PRX_CustomWaveforms` and `PRX_CustomWaveformsSX`
  classes to allow for the calibration of off-resonant DRAG
  pulses. The change is backwards compatible, and
  uses a default value of `0.0` for `modulation_frequency`.
- GateImplementations can now build station properties aware setting nodes
  via the method `build_setting_node`.
- Add a function to calculate the parameters of the U gate based on desired unitary.
- Add optional dependency groups with pinned versions to `iqm-pulse`:
  - `pin-iqm`: pins inter-IQM package dependencies to the exact versions that
    are tested and released together.
  - `pin-all`: like `pin-iqm`, but additionally pins all transitive third-party
    dependencies to exact locked versions.
- Add the experimental `drive_crosstalk` gate implementation
  `DriveCrossTalk`, a global-locus calibration container holding the drive
  crosstalk matrix in sparse form (`matrix_index`,
  `crosstalk_amplitudes`, `crosstalk_phases`).
  Calling it with a resolved schedule and a list of `<target>__<control>`
  loci returns a `TimeBox` with the drive crosstalk compensation pulses
  (the control's drive replayed on the target's `.aux0` channel, IQ-scaled
  by the crosstalk amplitude and phase-shifted via the `phase_increment` of
  the first replayed `IQPulse`), consumed by the `apply_drive_crosstalk`
  compiler pass.
  Registered as a default gate.
- Add new measure implementation `QBBias_Measure_Constant` with fast flux bias
  during readout.
- Only register a composite gate, if all required constituent gates
  are registered, otherwise throw an error.
- `iqm.pulse.locus_mappings.two_component_one_flux_coupler_flux` returns the
  loci in sorted order, for nicer presentation in the EXA settings tree.

## Version 13.0.0

### Breaking changes

- The implementation priority order in `.QuantumOp` is gone, replaced
  by `.QuantumOp.default_implementation` and `.QuantumOp.defaults_for_locus`.
- `.ScheduleBuilder.get_implementation` now uses the parameter
  `priority_calibration_factorizable` to override calibration for factorizable gates.

### Bug fixes

- Standalone `VirtualRZ` instruction durations now conform to the minimum
  allowed duration across all control channels.

### Features

- `PRX_CustomWaveForms` supports sampled (non-parametric) Waveforms.
- Added `PRX_Samples` that allows easily providing sampled waveforms as
  calibration data.
- In class `RZ_PRX_Composite`, change the decomposition of the RZ gate
  into PRX gates to enable calibrating the MOVE operation with the SX
  gate implementation.
- Add more examples to the documentation regarding `.ScheduleBuilder` usage.
- Commonly used classes now available in the top level module `iqm.pulse`.
- Add a virtual drive channel not only for computational resonators, but also
  for qubits in case they do not have a drive controller.
- Add new quantum operation, ``lru`` (leakage reduction unit),
  which removes population from the `|2\rangle` state.
- Add implementation ``lru_f0g1`` for the LRU operation,
  which works by driving the F0G1 transition.
- Add a composite gate implementation for the ``reset`` gate
  which works by (repeatedly) applying a ``prx_12(pi)`` gate
  followed by the F0G1 pulse.
- Add a ``reset`` gate implementation
  which uses multiplexed ``prx_12`` and F0G1 pulses

## Version 12.7.0 (2025-11-19)

### Features

- Playlist generation now does acq discovery
- Add `Fast_Measure_CustomWaveForms` and `Fast_Measure_Constant` measure implementations that block the locus qubit
  drive and flux channels only for the duration of the physical probe pulse (plus additional calibratable dead time to
  account for e.g. ring-down delay).
- The implementation `Fast_Measure_CustomWaveForms` is simplified such that it no longer requires additional virtual
  probe channels.

### Bug fixes

- Fix `Fast_Measure_CustomWaveForms` not being scheduled correctly in some cases involving deep TimeBox structures.
- Fix `Fast_Measure_CustomWaveForms.time_trace` which was broken.

## Version 12.6.0 (2025-10-23)

### Features

- `cc_prx` gate now supports `prx` gate implementations that consists of multiple drive IQ pulses,
  e.g. ones that use the `sx` gate. As a result, the `reset` operation now also works with them.

## Version 12.5.0 (2025-10-09)

### Bug fixes

- Fix TimeBox __radd__ returning the children in wrong order under some conditions

## Version 12.4.0 (2025-10-06)

### Features

- Update dependencies.

## Version 12.3.0 (2025-10-03)

### Bug fixes

- Skip following mypy imports to iqm-data-definitions until errors are fixed.

## Version 12.2.0 (2025-09-17)

### Features

- Improvements to Shelved_Measure_CustomWaveforms
  - Calibration parameter `second_prx_12_offset` that allows performing the last pre_12 operation during the ReadoutTrigger (defaults to 0s -- i.e. perform the pulse immediately after the ReadoutTrigger)
  - Shelved_Measure_CustomWaveforms.probe_timebox now allows multiplexing. The results from this method are multiplexable with the ones coming from the base class
  - Shelved_Measure_CustomWaveforms.time_trace works

## Version 12.1.0 (2025-09-12)

### Features

- Update dependency on exa-common

## Version 12.0.0 (2025-09-11)

### Breaking changes

- `.QuantumOp.params` is now a dictionary mapping parameter names to their allowed types instead of a tuple of
  parameter names.
- `.CircuitOperation.validate` is more strict about allowed values. For example, the types of
  `.CircuitOperation.args` are now checked.

### Features

- Add `.Circuit` and `.QuantumOp.optional_params`.

## Version 11.2.0 (2025-09-10)

### Features

- Add `PiecewiseConstant` waveform.

## Version 11.1.0 (2025-09-08)

### Features

- ScheduleBuilder.timeboxes_to_front_padded_playlist now returns also the used measure implementations per readout label

## Version 11.0.0 (2025-09-08)

### Features

- Split the measure QuantumOp into measure (QND mid-circuit-measure) and measure_fidelity (terminal measure that might not be QND)

## Version 10.5.0 (2025-09-03)

### Features

- Enable ruff rule for missing annotations and mark exemptions.

## Version 10.4.0 (2025-08-12)

### Features

- Allow deprecating quantum operations and/or their implementations while still preserving them in the quantum operation
  library (the names of deprecated canonical operations are still reserved).

## Version 10.3.0 (2025-08-11)

Feature

- Added `FluxPulse_SmoothConstant_SmoothConstant` which automatically splits pulses into three parts: rise, Constant, and fall.
- Changed Flux pulse argument `parameter` type to remove ignores all over the code.

## Version 10.2.0 (2025-08-08)

### Features

- Modifies typing of CircuitOperation to use Locus directly. No other functional changes.

## Version 10.1.0 (2025-07-18)

### Features

- Add a new "prx" implementation `PRX_Cosine`, using a cosine pulse for both I and Q components.
- Add a new waveform `PolynomialCosine`, which is a polynomial function of a cosine,
  `f(n) = \sum_{k=0}^m a_k \cos^k(2 \pi f n)`, where `n` is the sample index.

### Bug fixes

- In the waveform `Cosine` add `phase` to `non_timelike_attributes`.

## Version 10.0.0 (2025-07-16)

### Breaking changes

- `.CompositeGate` subclasses must now include all their member gates in `.CompositeGate.registered_gates`.
  The subclasses should apply the member gates using `.CompositeGate.build`.
- Removed the `.PRX_SinglePulse_GateImplementation.iq_pulse` alias, use `.pulse` instead.
- `.register_implementation` no longer can register or define a QuantumOp.
  `.register_operation` is introduced for that purpose.

## Version 9.21.0 (2025-07-10)

### Bug fixes

- Fix instructions with same field names being treated as equal in building the playlist

## Version 9.20.0 (2025-07-09)

### Features

- Enable mypy type checking in CI and add temporary type ignores to the source code.

## Version 9.19.0 (2025-07-08)

### Features

- Fix bug in playlist visualisation where ndarray samples were not converted for the visualizer in one particular case.

## Version 9.18.0 (2025-07-02)

### Features

- Add new MOVE implementation `MOVE_SLEPIAN_CRF`.

## Version 9.17.0 (2025-07-01)

### Features

- Faster playlist creation in ScheduleBuilder

## Version 9.16.0 (2025-07-01)

### Bug fixes

- Fix type errors raised by mypy.

## Version 9.15.0 (2025-06-17)

### Bug fixes

- Convert `numpy` types to Python's built-in types so that playlist inspector HTML is rendered correctly.

## Version 9.14.0 (2025-06-13)

### Features

- Bump iqm-data-definitions

## Version 9.13.0 (2025-06-11)

### Features

- Add a base class for shelved readout `Shelved_Measure_CustomWaveforms` and an implementation of shelved readout
  `Shelved_Measure_Constant`. This implementations consist of `prx_12` + `measure` + `prx_12` gates.

## Version 9.12.0 (2025-05-30)

### Features

- Bump NumPy to 1.26.4.

## Version 9.11.0 (2025-05-28)

### Features

Add information about raised exceptions to more docstrings.

## Version 9.10.0 (2025-05-21)

### Features

- Fix cocos path in ruff isort to run isort for cocos correctly.

## Version 9.9.0 (2025-05-19)

### Bug fixes

- Add rounding for reset wait gate

## Version 9.8.0 (2025-05-12)

### Features

- Update dependency on exa-common

## Version 9.7.1 (2025-05-12)

- Test patch versioning, no functional changes.

## Version 9.7.0 (2025-04-30)

### Features

- Change deprecated `exa.common.data.parameter.DataType.NUMBER` usage from to `FLOAT` or `INT`.

## Version 9.6.0 (2025-04-28)

### Features

- Added a new probe waveform `ProbePulse_CustomWaveforms_noIntegration` which doesn't integrate

## Version 9.5.0 (2025-04-25)

### Features

- Add the CompositeGate `RZ_PRX_Composite`, which is a physical Z rotation gate implemented as a sequence of
  PRX gates: RZ(theta) = RY(pi/2) - RX(theta) - RY(-pi/2).

## Version 9.4.0 (2025-04-22)

### Features

- Update dependency on exa-common

## Version 9.3.0 (2025-04-17)

### Bug fixes

- Fix broken inspect_playlist function. It was missing to add a closing IFRAME tag to the generated HTML code

## Version 9.2.0 (2025-04-11)

### Bug fixes

- Update license

## Version 9.1.0 (2025-04-10)

### Features

- Fix vulnerability issue with YAML loading, use safe_load to avoid potential harmful remote code execution.

## Version 9.0.0 (2025-04-09)

### Breaking changes

- Add `prx_12` gate in the initial `QuantumOpTable`, with one implementation `modulated_drag_crf`.
- Add Baseclass `PRX_ModulatedCustomWaveForms` for arbitrary IQ waveform modulated PRX gate.
- Add gate implementation `PRX_ModulatedDRAGCosineRiseFall` for cosine rise fall modulated PRX gate.

## Version 8.13.0 (2025-04-07)

### Features

- Fix package version in published docs footers.

## Version 8.12.0 (2025-04-03)

Feature

- Format code and enable PEP 604 in linting rules.

## Version 8.11.0 (2025-04-02)

### Features

- Added waveforms for I- and Q-envelopes of FAST DRAG and higher-derivative (HD) DRAG: `HdDragI`, `HdDragQ`, `FastDragI`, `FastDragQ`
- Added PRX implementations using FAST DRAG and HD DRAG: `PRX_HdDragSX`, `PRX_HdDrag`, `PRX_FastDragSX`, `PRX_FastDrag`

## Version 8.10.0 (2025-04-02)

### Features

- Update the documentation footer to display the package version.

## Version 8.9.0 (2025-03-28)

### Features

- Reworked the way default gates (operations) are defined so they are decoupled from their implementations. This separation allows for the deletion of default implementations without losing information about its designated name.
- The majority of the original functionality stays the same.
- The `register_implementation` function has been split into several different functions to improve readability and testing, as seen below:

    `register_implementation`
            |
            v
    `register_gate` --> `validate_operation` --> `compare_operations` --> `add_implementation`
                                                                                    |
                                                                                    v
                                                                          `validate_implementation` --> `set_default`

- The `build_quantum_ops` function in builder.py has been split into several functions as well.
- Trying to modify the implementation class of an existing or default gate implementation yields an error.

## Version 8.8.0 (2025-03-28)

### Features

- Fixing the rounding issue for rise and fall pulses in 'Constant_PRX_with_smooth_rise_fall'

## Version 8.7.0 (2025-03-27)

### Features

- `.CouplerFluxPulseQubitACStarkPulseGate` also now supports off-locus RZ corrections.

## Version 8.6.0 (2025-03-26)

### Features

- A "gate implementation" `FluxMultiplexer_SampleLinear` which can be used to multiplex several flux pulse gate
  TimeBoxes together to cancel flux crosstalk.
- Handle out of locus long-distance `VirtualRZ` corrections in CZ gates better
  (scheduling fuses the `VirtualRZ` corrections to the right `IQPulse`).

## Version 8.5.0 (2025-03-26)

### Bug fixes

- Fix that injecting a new calibration of an array-valued pulse parameter didn't work.

## Version 8.4.0 (2025-03-21)

### Features

- Rename QPU chip types, based on either "crystal" or "star" architecture and number of qubits. For example,
  "crystal_5" or "star_6". For "mini" chips, like "mini_crystal_20", the number is not based on the actual number
  of qubits but to the chip it's trying to "minimize" instead, like "crystal_20".

## Version 8.3.0 (2025-03-19)

### Bug fixes

- Update dependency on exa-common

## Version 8.2.0 (2025-03-13)

### Features

- added `Constant_PRX_with_smooth_rise_fall` and `RZ_ACStarkShift_smoothConstant` pulses, which create a 3-pulse
  schedule, consisting of rise, constant, and fall pulses. These pulses can have arbitrarily long duration, not limited
  by the electronics memory.

## Version 8.1.0 (2025-02-28)

### Bug fixes

- Bump exa-common

## Version 8.0.0 (2025-02-27)

### Features

- Settings refactoring major version
- Updates to documentation.
- Replace deprecated usages of `DataType.NUMBER` with either new `DataType.FLOAT` or `DataType.INT`.

## Version 7.24.0 (2025-02-20)

### Bug fixes

- When registering an already existing gate with iqm-pulse's register_gate_implementation, the unitary does not need
  to be equal with the previous unitary (it is impossible to check for this, as they are functions...). If no unitary is
  provided, the previous unitary is retained.

## Version 7.23.0 (2025-02-19)

### Features

- Bump `python-rapidjson` to version 1.20

## Version 7.22.0 (2025-02-10)

### Features

- Adds the delay operation `~iqm.pulse.gates.delay.Delay`.

## Version 7.21.0 (2025-02-07)

### Features

- Adds a new special case to `PRX_CustomWaveformsSX` for a PRX rotation angle of zero (i.e., identity), in
  which case a single zero-amplitude pulse with no phase increment is now played. Previously, this special case was not
  separately considered and two X90 pulses with phase increments were used even though this is unnecessary.

## Version 7.20.0 (2025-02-04)

### Features

- Refactor codebase to new lint rules. No functional changes.

## Version 7.19.0 (2025-02-04)

### Features

- Speed up the calculation of unitaries in `.CircuitOperationList` by caching the reshaping function.
- The method `map_loci` gets an optional argument `make_circuit`, by default True, which if False will cause the
  output to be a list of `.CircuitOperation` instead of `.CircuitOperationList`. This is faster and often
  the circuit with mapped locus is immediately appended to another circuit or converted to `.TimeBox`, neither
  of which requires the class structure.
- The method `.ScheduleBuilder.circuit_to_timebox` has an optional argument `locus_mapping`, defaulting to an
  empty dict. If any of the components in the locus of any `.CircuitOperation` is a key in that dict, it is
  replaced with the value at that key. This speeds up scheduling of identical circuits which only differ by locus.

### Bug fixes

- The `__add__`, `__mul__`, and `__getitem__` of `CircuitOperationList` correctly create the
  new object by assinging the `qubits` and `table` attributes at init, and not after, leading to significant
  speedup.

## Version 7.18.0 (2025-02-04)

### Features

- Refactor codebase to new lint rules. No functional changes.

## Version 7.17.0 (2025-02-03)

### Features

- `CompositeGates` now cache their TimeBoxes when possible (cache is flushed whenever
  `ScheduleBuilder.inject_calibration` is called)
- Add GateImplementation documentation.

## Version 7.16.0 (2025-02-03)

### Features

- Add two implementations of the classically conditioned prx gate, both subclasses of the existing `.CCPRX_Composite`,
  which fix the `prx` implementation. `.CCPRX_Composite_DRAGCosineRiseFall` fixes it to `drag_crf` and
  `.CCPRX_Composite_DRAGGaussian` fixes it to `drag_gaussian`.

### Bug fixes

- The calibration validation only compares the calibration data relating to the gate itself, and not any of its
  registered_gates - those are validated separately anyway whenever they are built. This enables
  `.CompositeGate` s,  which both have their own calibration and registered gates to pass validation.

## Version 7.15.0 (2025-01-28)

### Bug fixes

- Schedule probe pulses in seconds also when the channel granularity is diffrenet for probe vs. drive/flux.

## Version 7.14.0 (2025-01-28)

### Features

- Support broader range of Numpy versions and verify compatibily with Ruff, see the
  `Numpy 2.0 migration guide <https://numpy.org/doc/stable/numpy_2_0_migration_guide.html>`_.

## Version 7.13.0 (2025-01-28)

### Features

- For unitary operations, `QuantumOp.unitary` is a function which takes the operation's params and
  returns the unitary matrix the operation should implement.
- Add a convenience `CircuitOperationList` which is an extension of a builtin list, containing
  `CircuitOperation` objects. It can be used to easily construct IQM-compatible circuits through shortcuts of syntax
  similar to qiskit's QuantumCircuit, only defining qubits and other locus elements once, and using a consistent table
  of QuantumOps. It can map the locus to some other locus, and be directly used by the `ScheduleBuilder`
  to create a schedule.
- Add a function `validate_quantum_circuit` extracting the method `ScheduleBuilder.validate_quantum_circuit`
  so it can be used without the full builder, just using a `QuantumOpTable`.
- Add CZ implementations `crf_acstarkcrf` and `slepian_acstarkcrf` to the default `QuantumOpTable`.
- Bump exa-common.

## Version 7.12.0 (2025-01-27)

### Features

- Bump version for an updated repo organization. No functional changes.

## Version 7.11.0 (2025-01-24)

### Features

- Disable horizontal scroll from playlist visualisation by default.
- Add a toggle to enable/disable horizontal scroll.

## Version 7.10.0 (2025-01-17)

### Features

- Added a user guide covering basic concepts and Timebox usage.

## Version 7.9.0 (2025-01-08)

### Features

- Remove gitlab links from public pages.

## Version 7.8.0 (2025-01-02)

### Features

- Fix that using the measure gate on a system without drive lines didn't work.

## Version 7.7.0 (2024-12-30)

### Features

- Bump Station Control Client dependency.

## Version 7.6.0 (2024-12-30)

### Features

- Change license info to Apache 2.0.

## Version 7.5.0 (2024-12-12)

### Features

- Bump exa-experiments

## Version 7.4.0 (2024-12-10)

### Bug fixes

- Improve documentation structure.

## Version 7.3.0 (2024-12-09)

### Features

Fix extlinks to MRs and issues in sphinx docs config

## Version 7.2.0 (2024-12-05)

### Features

- Fix intersphinx reference paths in docs

## Version 7.1.0 (2024-12-04)

### Features

- Bump version for an updated repo organization. No functional changes.

## Version 7.0.0 (2024-11-29)

### Breaking changes

- The function `.apply_move_gate_phase_corrections` no longer uses a calibration set, because the value of the detuning
  needed for phase tracking of MOVE sandwiches is now a part of the MOVE gate calibration data proper.

### Features

- Add a parameter `detuning` to parent class of all MOVE implementations, `.MOVE_CustomWaveforms`. This
  parameter only affects the frame tracking, and must be set to the difference of the qubit and resonator frequencies.
- Add this parameter to the `.MoveMarker` instruction.

### Bug fixes

- Fix the behaviour of U gates: normalization of angle and phases, and pass the correct variable to the schedule
  in case the RY is realized with two or more phased SX pulses instead of one.

## Version 6.14.0 (2024-11-27)

### Features

- Add `CouplerFluxPulseQubitACStarkPulseGate` Pulse, which is a base class for AC Stark pulsed CZ gates.

## Version 6.13.0 (2024-11-20)

### Features

- `measure` and `reset_wait` operations now use explicit `.Block` instructions instead of
  `.Wait` s inserted by the scheduling algorithm to idle the qubits, since the former is more
  correct semantically, and will not be disturbed by dynamical decoupling.

## Version 6.12.0 (2024-11-19)

### Features

- Bump version for an updated repo organization. No functional changes.

## Version 6.11.0 (2024-11-18)

### Bug fixes

- Hard box scheduling no longer uses floats anywhere, and does not leak them into the finished schedule.

## Version 6.10.0 (2024-11-15)

### Bug fixes

- Remove iqm-internal web links in customer docs artifacts.

## Version 6.9.0 (2024-11-13)

### Bug fixes

- Fix ResetWait gate for computational resonators

## Version 6.8.0 (2024-11-12)

### Features

- New quantum operation `reset_wait` and its implementation `.Reset_Wait` which is used for resetting qubits
  by waiting a time comparable to the relaxation time.
- All reset implementations now block the common couplers of their locus components.
- Changes / fixes to playlist visualisation:
  - Wait duration common to all channels at the beginning and end of a segment is truncated and shown as its own
    block ("Wait at start/end"), making playlists long waits in the beginning / end more comfortable to view.
  - The timeline axis is no longer shown, as it was broken when instructions are truncated (this
    will be fixed and redisplayed in an upcoming release).

## Version 6.7.0 (2024-11-12)

### Bug fixes

- Prefer system fonts in schedule viewer.
- Fix typos in API docs.

## Version 6.6.0 (2024-11-08)

### Features

- New changelog workflow, no functional changes.

## Version 6.5 (2024-10-31)

### Bug fixes

- Fix scheduling neighborhoods in `.MultiplexedProbeTimeBox.__add__` (affected only Pulla scheduling)
- Fix probe lines not belonging to settings potentially crashing return parameter discovery

## Version 6.4 (2024-10-30)

- Update `iqm-exa-common` to version 25.14.

## Version 6.3 (2024-10-30)

### Bug fixes

- Measure_Constant now throws an error if the integration weights vector lengths do not match the integration_length.
  Previously it would propagate the wrong-length vectors to SC normally, where they would lead to nonsensical errors
  in MCMs & fast feedback
- cc_prx TimeBoxes now work correctly with Pulla's measurement multiplexing step (locus components & neighborhoods
  are adjusted)
- merge_dicts util did not work correctly with empty lists as the default values (e.g. with integration weights)

## Version 6.2 (2024-10-28)

### Features

- Add implementation `.MOVE_CRF_CRF` for implementing a move operation using cosine rise fall waveform for coupler
  and qubit.
- Add `crf_crf` implementation to the default operations both for cz and move.

## Version 6.1 (2024-10-28)

- Update `iqm-exa-common` to version 25.13 and bump NumPy to version 1.25.2.

## Version 6.0 (2024-10-25)

### Breaking changes

- Make fast feedback interface more consistent: feedback_label argument in measure and conditional prx renamed to
  feedback_key (similarly as the measurement key), and conditional_prx has now another argument feedback_qubit, which
  together form the feedback_label "<feedback_qubit>__<feedback_key>"

### Features

- In the feedback labels sent to the SC, the feedback key is replaced with a default `FEEDBACK_KEY`, since the drive
  AWGs do not yet support multiple different feedback labels. Otherwise using fast feedback and/or resets would be
  severely limited in circuits. This will be the HW is improved (hopefully soon).
- Users are no longer able to override default `QuantumOp` attributes in ymls, other than the implementations and
  default implementation info

## Version 5.9 (2024-10-24)

- Update `exa-common` to 25.12

## Version 5.8 (2024-10-21)

### Features

- Some cleanup of fast-feedback internals in e.g. `.ScheduleBuilder`, including a fix for the scheduling of
  the edge-case of many qubits listening to a single feedback bit in parallel.

## Version 5.7 (2024-10-16)

- Add a general quantum operation for reset and a gate implementation `.ConditionalReset`
  for feedback-based reset using on a mid-circuit measure gate followed by a classically-controlled PRX gate.

### Bug fixes

- More fixing of fast feedback in many-to-many target-source cases

## Version 5.6 (2024-10-16)

- Add a `measure` gate implementation named "constant_qnd" for mid-circuit measurement operation.
  This enables optimizing calibration for QNDness and will improve experiments which use many measure gates.

## Version 5.5 (2024-10-15)

### Features

Rename `phase_increment_before` parameter into PRX(SX) gate into `rz_before`.

### Bug fixes

- U gate phase transformation has a wrong sign.

## Version 5.4 (2024-10-15)

### Bug fixes

- The virtual channels used in fast feedback scheduling no longer block the entire component, allowing more optimal
  schedules.
- The conditional gate `.CCPRX_Composite` now schedules correctly when listening to fast feedback from another
  component to what the conditional flip acts on-

## Version 5.3 (2024-10-11)

### Features

- Update `exa-common` to version 25.11.

## Version 5.2 (2024-10-11)

- Add docs for the `.phase_transformation` function.

### Bug fixes

- Fixes wrong sign in phase increment calculation.

## Version 5.1 (2024-10-11)

- Bump `scipy` to 1.11.4.
- Bump `iqm-data-definitions` to 2.3 to include documentation of all waveforms.

## Version 5.0 (2024-10-08)

### Breaking changes

- A new gate implementation base class `.SinglePulseGate` added, and `.PRX_CustomWaveforms` now inherits
  from this class, which means the `_single_iq_pulse` method is renamed to `_get_pulse` (this must be done in all
  `.PRX_CustomWaveforms` classes). Otherwise the functionality of the method is the same.
- `.GateImplementation.construct` removed, and the `.GateImplementation.__init__` now fulfills the
  same purpose `construct` had before (all inits must have the same signature).

### Features

- `.GateImplementation.__call__` now handles `TimeBox` caching and the users do not have to
  implement it in every gate implementation separately. Instead you can now just override
  `.GateImplementation._call` if you are satisfied with caching based on the call arguments.

## Version 4.0 (2024-10-02)

### Breaking changes

- `.ConditionalPRX` renamed to `.CCPRX_Composite` which now requires calibration for signal delays.

### Features

- a GateImplementation can now return an list of timeboxes, to be used in cases where the relative timing of
  instructions is less strict.
- `.Measure_Constant` now accepts an empty array for the integration weights, signifying constant weigths.
  Use empty array instead of None.
- Canonical waveforms are no longer defined via inheritable class property, but instead by a static whitelist.
  Now you can inherit from a canonical waveform without issues.

## Version 3.5 (2024-09-25)

### Features

- Add a physical rz operation implemented as a AC Stark pulse.

## Version 3.4 (2024-09-23)

### Features

- Update `exa-common` to version 25.9.

## Version 3.3 (2024-09-19)

### Features

- `Slepian` waveform now supports squid asymmetry to be taken account of.

## Version 3.2 (2024-09-11)

### Features

- Added `GateImplementation.get_custom_locus_mapping` which allows the gate implementations to define their
  own locus mappings, making it possible to write the entire logic of an implementation inside its class definition,
- `GateImplementation` now has a `bool` attribute `special_implementation`, which can be set as `True`
  if the implementation is a special purpose implementation that should never get called in
  `ScheduleBuilder.get_implementation` unless explicitly requested via the `impl_name` argument.
  - Special implementations cannot be set as default implementations in `QuantumOp`.

## Version 3.1 (2024-09-11)

### Features

- Update exa-common.

## Version 3.0 (2024-09-06)

### Features

- New gate implementations in `PRX` using `\pi/2` pulse: `PRX_DRAGGaussianSX` and
  `PRX_DRAGCosineRiseFallSX`, which inherits from `PRX_CustomWaveformsSX`. The default implementation
  names are `drag_crf_sx` and `drag_gaussian_sx`.
- New U gate `UGate` using composition `Z(\phi)Y(\theta)Z(\lambda)`, with `PRX` gate
  `Y(\theta)`. This gate will use the same implementation as `PRX` gate. The default gate name is `u`, and
  implementation name `prx_u`
- New sqrt(X) gate `SXGate` using fixed pulse `X(\pi/2)`, from `PRX` gate. The default gate name is `sx`,
  and implementation name `prx_sx`.

### Breaking changes

- PRX gate attribute `x_pi` and classmethod `_x_pi_pulse` renamed to `iq_pulse` and `_single_iq_pulse`.

## Version 2.13 (2024-09-04)

### Features

- Add `register_implementation` from `exa-core`.
- Make CompositeGate calibration logic more consistent.

## Version 2.12 (2024-08-27)

### Features

- Add the waveforms `.Chirp` and `.ChirpImag`.

## Version 2.11 (2024-08-26)

### Features

- Add option to generate a measurement probe pulse without acquisitions.

## Version 2.10 (2024-08-26)

- Update `exa-common` to 25.7.

## Version 2.9 (2024-08-23)

### Features

- The `ScheduleBuilder`'s priority calibration feature is supported now also for factorizable `QuantumOp`s
  (such as the `measure` operation), when the locus contains more than one components.

## Version 2.8 (2024-08-22)

### Features

- `QuantumOp.get_default_implementation_for_locus` returns the locus-specific default for a permutation
  of a symmetric gate's locus, making the behaviour more consistent with other functionalities of `ScheduleBuilder`.

## Version 2.7 (2024-08-16)

### Features

- Add `FluxPulseGate_CRF_CRF` fast flux CZ implementation.

## Version 2.6 (2024-08-16)

### Features

- Update exa-common to 25.6.

## Version 2.5 (2024-08-15)

### Features

- Bump exa-common to 25.5

## Version 2.4 (2024-08-09)

### Features

- Added `QuantumOp.defaults_for_locus` which can be used to set per-locus default implementations of a quantum
  operation.
- If assigned, `ScheduleBuilder.get_implementation` prioritises the locus-specific defaults over any globally
  defined priorities,

## Version 2.3 (2024-08-05)

### Features

- `.ScheduleBuilder.validate_quantum_circuit` now accepts mid-circuit measurements

### Bug fixes

- `.ProbePulse_CustomWaveforms` call produces valid integration result labels that have `"__"` in them.

## Version 2.2 (2024-07-29)

- Automatic disabling of MOVE gate validation for sandwiches with different qubits when phase detuning correction is disabled (COMP-1468).

## Version 2.1 (2024-07-23)

### Features

- `feedback_signal_label` can be set when getting a TimeBox for a `measure` gate.
- Add composite GateImplementation `.CCPRX_Composite`, usable with programmable readout.

## Version 2.0 (2024-07-15)

### Features

- Add `.TimeBox.print` as a crude way of visualizing TimeBox contents.
- Add `.ScheduleBuilder.resolve_timebox`.

### Breaking changes

- Remove placeholder implementation `Measure_NOP`.

## Version 1.6 (2024-07-12)

### Features

- Bump exa-common to 25.4

## Version 1.5 (2024-07-05)

### Features

- Bump exa-common to 25.3

## Version 1.4 (2024-07-04)

- Small fix to `validate_move_instructions` function.

## Version 1.3 (2024-07-04)

- Bump exa-common to 25.2.

## Version 1.2 (2024-07-03)

- Trigger clean pipeline run, no functional changes.

## Version 1.1 (2024-07-02)

- Enabled the option to turn off PRX validation for MOVE gate sandwiches (COMP-1468).
- Enabled the option to turn off frame tracking from MOVE gates (COMP-1468).

## Version 1.0 (2024-07-01)

### Features

- Package `iqm-exa-pulse` is renamed to `iqm-pulse`. No functional changes to `iqm-exa-pulse` version 21.7.
