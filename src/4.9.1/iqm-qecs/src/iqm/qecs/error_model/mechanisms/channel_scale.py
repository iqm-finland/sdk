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

"""Noise mechanism driven by one channel's scale factor.
A mechanism is one independently scalable noise parameter of a model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from iqm.qecs.error_model.mechanisms.mechanism import Mechanism
from iqm.qecs.error_model.noise_rates import FlipParams

if TYPE_CHECKING:
    from iqm.qecs.error_model.noise_model import NoiseModel

DISPLAY_NAMES = {
    "sqb_depolarize": "single-qubit gate",
    "tqb_depolarize": "two-qubit gate",
    "readout_flip": "readout assignment",
    "readout_qnd": "readout back-action",
}
"""Readable names for tables and plots. A channel absent from it keeps its own name."""


class ChannelScaleMechanism(Mechanism):
    """A mechanism stored as a probability, perturbed through its channel's scale factor.

    Covers every channel whose rate table already holds a probability: the single- and two-qubit
    gate depolarizing rates, the readout assignment error and the readout back-action.

    A channel added later needs no new class, only another instance of this one.
    """

    def values(self, model: NoiseModel) -> np.ndarray:
        """Read this mechanism's probabilities from the channel carrying its name.

        A component can hold several numbers rather than one: the readout flip keeps
        :class:`~iqm.qecs.error_model.noise_rates.FlipParams`, of which only ``e`` and ``g`` are
        read. The ``*_final`` pair belongs to the final measurement, a separate operation running
        once per shot; scaling still reaches it, since the factor goes on the channel.

        Args:
            model: The model to read.

        Returns:
            One probability per component, each scaled by the channel's scale factor.

        """
        channel = model.get_noise_channels(self.name)[0]
        values = []
        for entry in channel.rate_table.entries.values():
            value = entry.value
            # FlipParams is a NamedTuple, so it has to be tested before the generic tuple case,
            # which would otherwise average its four fields instead of the two wanted here.
            if isinstance(value, FlipParams):
                values.append(((value.e + value.g) / 2) * channel.scale)
            elif isinstance(value, (tuple, list)):
                values.append(float(np.mean(value)) * channel.scale)
            else:
                values.append(float(value) * channel.scale)
        return np.array(values)

    def scale_noise_model(self, model: NoiseModel, factor: float) -> NoiseModel:
        """Multiply the scale factor of this mechanism's channel by *factor*.

        Args:
            model: The model to perturb. It is read, never modified.
            factor: Multiplier applied to this mechanism's channel alone.

        Returns:
            A new model, leaving *model* unchanged.

        """
        perturbed = model.copy()
        perturbed.get_noise_channels(self.name)[0].scale *= factor
        return perturbed
