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

"""The default noise channels, each built from its own per-component calibration table."""

from iqm.qecs.error_model.noise_channels.idling import IdlingNoiseChannel
from iqm.qecs.error_model.noise_channels.initialization import InitializationNoiseChannel
from iqm.qecs.error_model.noise_channels.measure_reset import MeasureResetNoiseChannel
from iqm.qecs.error_model.noise_channels.qnd_bitflip import QNDBitflipNoiseChannel
from iqm.qecs.error_model.noise_channels.readout_flip import ReadoutFlipNoiseChannel
from iqm.qecs.error_model.noise_channels.sqb_depolarize import SQBDepolarizeNoiseChannel
from iqm.qecs.error_model.noise_channels.tqb_depolarize import TQBDepolarizeNoiseChannel
