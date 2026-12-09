# Changelog

## Version 1.1.1 (2026-12-08)

### Bug fixes

- Prepare package for the next release. No functional changes.

## Version 1.1.0 (2026-11-17)

### Features

- `ThreeLevelSSRO` now saves the readout phase as an observation.

## Version 1.0.0 (2026-11-03)

### Breaking changes

- Move `Rabi` to iqm-public-experiments. It is no longer importable
  from `iqm-exa-core`. The new import path is
  `from iqm_public_experiments.rabi import Rabi`.
- Rabi is now written using the latest `Experiment` best practices:
  - Uses `ParallelGroup.SINGLES` and decomposition into
    circuit/sweep/analyze pure functions.
  - Rabi analyze function uses Model Selection Fitter instead of
    old-style fitting.
  - Dedicated plotting function instead of always using
    `generic_plot_definition`
  - overflowing amplitude observations (>= 1.0) are no longer saved.

### Features

- Move `CPMG`, `ParallelT2Ramsey`, and `ParallelT2Echo` from
  `iqm-exa-experiments` to `iqm-public-experiments`. They can still
  be imported from `iqm-exa-experiments` as before.
- The experiments are modernized to use the latest `Experiment` best practices:
  - Use `ParallelGroup.SINGLES` and decomposition into
    circuit/sweep/analyze pure functions.
- Added `ParallelT1`, measuring the relaxation time of a qubit, moved here
  from `iqm-exa-experiments`.
- Adds `SSRO` and `ThreeLevelSSRO` to iqm-public-experiments.
- Refactors `SSRO` and `ThreeLevelSSRO` using the latest `Experiment` best
  practices.
- Adds single shot readout interface to its `__init__.py`.
- Move IRBCZ, RBX, RBSX, and required utilities to iqm-public-experiments.
  They can still be imported from iqm-exa-experiments as before.
