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

"""Collection of error models and noise channels."""

from iqm.qecs.error_model.mechanisms import (
    ChannelScaleMechanism,
    IdlingRate,
    IdlingRateMechanism,
    Mechanism,
    is_coherence_channel,
    scale_noise_model_uniformly,
)
from iqm.qecs.error_model.noise_channel import (
    ActionRule,
    GateType,
    NoiseChannel,
    Placement,
)
from iqm.qecs.error_model.noise_channels import (
    IdlingNoiseChannel,
    InitializationNoiseChannel,
    MeasureResetNoiseChannel,
    QNDBitflipNoiseChannel,
    ReadoutFlipNoiseChannel,
    SQBDepolarizeNoiseChannel,
    TQBDepolarizeNoiseChannel,
)
from iqm.qecs.error_model.noise_model import NoiseModel
from iqm.qecs.error_model.noise_rates import (
    ComponentRate,
    ContextOverride,
    ErrorRateTable,
    FlipParams,
    IdlingErrorRateTable,
    IdlingParams,
    MeasurementFlipErrorRateTable,
    MomentSignature,
    OpContext,
    ThetaScaledErrorRateTable,
)
