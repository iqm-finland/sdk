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

"""The noise mechanisms, one per process a sensitivity analysis perturbs."""

from iqm.qecs.error_model.mechanisms.channel_scale import ChannelScaleMechanism
from iqm.qecs.error_model.mechanisms.idling_rate import (
    IdlingRate,
    IdlingRateMechanism,
    is_coherence_channel,
)
from iqm.qecs.error_model.mechanisms.mechanism import Mechanism, scale_noise_model_uniformly
