# IQM QECS

QECS (QEC Software) is a client-side Python library which enables early
experimental realizations of quantum error correcting codes on an
[IQM](https://iqm.tech/) quantum computer.

## Quick start

Set the `IQM_TOKEN` environment variable to your Resonance API token before
running the example below.

```python
import exa.core as ec
from exa.core.provider import provider
from iqm.qecs.experiments import SurfaceCodeMemoryExperiment

provider.init_iqm_server_runtime(
    iqm_server_url="https://resonance.iqm.tech/",
    quantum_computer="garnet",
    # experiment_configuration_path="experiment.yml",  # optional
)

obs_stash = ec.set_global_observation_stash(
    [
        ec.GetCalibrationSet("default"),
        ec.GetQualityMetricSet("default"),
    ]
)

# Instantiate a Surface Code memory experiment
mem_exp = SurfaceCodeMemoryExperiment()
# Configure the experiment options
mem_exp.options.initial_state = '0'
mem_exp.options.cycle_count = 15
mem_exp.options.cycle_start = 2
mem_exp.options.repetitions = 2**12

# Run the experiment
mem_exp.run()
# Analyze and plot the results
mem_exp.analyze().render_report()
```

## Features

- **QEC codes.** `iqm.qecs.codes` defines repetition and surface codes.
  Surface-code experiments include memory and stability experiments.
- **End-to-end pipeline.** `iqm.qecs.experiments` takes a code from circuit
  and detector generation (utilizing [stim] and [stimflow]) through placement
  on the QPU and compilation to pulse-level timeboxes, to execution on
  hardware.
- **Simulation and error budgeting.** Simulate the same experiment you run on
  hardware with a noise model built from the QPU's calibration data, and
  compare the results with the hardware runs. Error budgeting, in
  `iqm.qecs.simulations`, shows how much each noise source contributes to the
  logical error rate.
- **Decoder support.** PyMatching, Chromobius, Tesseract and BP-LSD are
  supported out of the box. Any decoder implementing the `sinter.Decoder` API
  plugs in as a subclass of `iqm.qecs.decoders.Decoder`.
- **Analysis.** The analysis of each experiment extracts key QEC metrics, such
  as logical error rates and detection probabilities, and analyzes detector
  correlations in space and time. The results are plotted on the QPU layout and
  saved for tracking device performance over time.

## Documentation

The user guide, API reference and example notebooks are at
[docs.iqm.tech/iqm-qecs](https://docs.iqm.tech/iqm-qecs/).

[stim]: https://github.com/quantumlib/Stim
[stimflow]: https://github.com/quantumlib/Stim/tree/main/glue/stimflow
