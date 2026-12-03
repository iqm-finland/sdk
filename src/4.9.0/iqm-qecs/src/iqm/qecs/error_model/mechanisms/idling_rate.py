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

"""Noise mechanism owning one of the two idling rates, relaxation ``Gamma_1`` or pure dephasing ``Gamma_phi``.

Separate from the probability-backed mechanisms because the tables store coherence times, and ``t2`` is set
by both rates at once.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

import numpy as np

from iqm.qecs.error_model.mechanisms.mechanism import Mechanism
from iqm.qecs.error_model.noise_channel import NoiseChannel
from iqm.qecs.error_model.noise_rates import IdlingErrorRateTable, IdlingParams
from iqm.qecs.error_model.physics import get_dephasing_rate, get_relaxation_rate, idling_times_from_rates

if TYPE_CHECKING:
    from iqm.qecs.error_model.noise_model import NoiseModel


class IdlingRate(StrEnum):
    """One of the two independent rates an idling component carries.

    They are independent as rates but not as times: both of them live inside ``t2`` through
    ``1 / T_2 = 1 / (2 T_1) + Gamma_phi``, which is why they are perturbed as rates.
    """

    RELAXATION = "relaxation"
    """Energy decay, the rate behind ``t1``."""
    DEPHASING = "dephasing"
    """Pure dephasing, ``Gamma_phi = 1 / T_2 - 1 / (2 T_1)``."""


def is_coherence_channel(channel: NoiseChannel) -> bool:
    """Tell whether an :class:`IdlingRateMechanism` reads and writes *channel*.

    Selected by the rate table it carries, not by its gate type: a channel firing while a qubit
    idles but storing something other than relaxation times is a different process.

    Args:
        channel: The channel to classify.

    Returns:
        Whether the coherence mechanisms own it.

    """
    return isinstance(channel.rate_table, IdlingErrorRateTable)


class IdlingRateMechanism(Mechanism):
    """A mechanism stored as a relaxation time, perturbed through the rate behind it.

    Both rates live inside ``t2`` through ``1 / T_2 = 1 / (2 T_1) + Gamma_phi``, so scaling the
    times directly would drag dephasing along with relaxation. The rates are scaled instead, then
    written back as times.
    """

    rate: IdlingRate
    """Which of the two rates this mechanism owns."""

    scale_echo: bool = True
    """Whether a dephasing perturbation also moves the echo dephasing rate.

    ``False`` perturbs the bare ``t2`` alone. No effect on a relaxation mechanism, which enters
    both times through ``Gamma_1 / 2``.
    """

    def values(self, model: NoiseModel) -> np.ndarray:
        """Read this rate, in 1/s, for every idling component.

        Args:
            model: The model to read.

        Returns:
            One rate per component, from the first coherence channel; all of them carry the same
            times. Empty when the model carries none.

        """
        channels = [channel for channel in model.channels if is_coherence_channel(channel)]
        if not channels:
            return np.array([])
        entries = channels[0].rate_table.entries.values()
        return np.array([self._rate_of(entry.value, model.use_dd_pulse) for entry in entries])

    def scale_noise_model(self, model: NoiseModel, factor: float) -> NoiseModel:
        """Multiply this rate by *factor* in every coherence channel, holding the other rate.

        Any other idling channel is left exactly as it was, so adding one is safe both ways.

        A component calibrated with ``t2`` above ``2 * t1`` is rewritten even at ``factor = 1``:
        :func:`get_dephasing_rate` reports zero there rather than a negative rate, so the times
        come back as ``t2 == 2 * t1``. No shipped calibration has such a component, but measurement
        noise can produce one.

        Args:
            model: The model to perturb. It is read, never modified.
            factor: Multiplier applied to this rate alone.

        Returns:
            A new model, leaving *model* unchanged.

        """
        perturbed = model.copy()
        for channel in (channel for channel in perturbed.channels if is_coherence_channel(channel)):
            for component, entry in channel.rate_table.entries.items():
                channel.rate_table.set_rate(component, self._scale_params(entry.value, factor))
        return perturbed

    def _rate_of(self, params: IdlingParams, use_dd_pulse: bool) -> float:
        """Read the rate this mechanism owns out of a component's relaxation times.

        Dephasing is read from the time the model actually idles with, so a model under dynamical
        decoupling reports the echo rate rather than the bare one. Relaxation is the same either way.
        """
        if self.rate is IdlingRate.RELAXATION:
            return get_relaxation_rate(params.t1)
        return get_dephasing_rate(params.t1, params.t2_echo if use_dd_pulse else params.t2)

    def _scale_params(self, params: IdlingParams, factor: float) -> IdlingParams:
        """Rebuild the relaxation times with this mechanism's rate scaled by *factor*, the other held."""
        relaxation = get_relaxation_rate(params.t1)
        dephasing = get_dephasing_rate(params.t1, params.t2)
        echo_dephasing = get_dephasing_rate(params.t1, params.t2_echo)

        if self.rate is IdlingRate.RELAXATION:
            relaxation *= factor
        else:
            dephasing *= factor
            if self.scale_echo:
                echo_dephasing *= factor

        t1, t2 = idling_times_from_rates(relaxation, dephasing)
        # The echo time carries the same relaxation share, so it is rebuilt from the same t1.
        _, t2_echo = idling_times_from_rates(relaxation, echo_dephasing)
        return IdlingParams(t1=t1, t2=t2, t2_echo=t2_echo)
