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

"""Noise mechanisms: the physical parameters a noise model is built from.

A :class:`~iqm.qecs.error_model.NoiseChannel` is where noise is applied to a circuit; a mechanism
is a physical parameter setting how much. The two do not match one to one: relaxation lives in
every idling channel, the readout flip keeps four numbers in one channel, and the idling channels
store times rather than probabilities. A mechanism finds its own value wherever it is kept, and
multiplies it by a factor while every other parameter stays put.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from iqm.qecs.error_model.noise_model import NoiseModel


class Mechanism(BaseModel):
    """One physical noise parameter of a model, readable and scalable on its own."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    """Identifier of the mechanism, used as a key in tables and results."""

    display: str
    """Name for tables and plots."""

    @abstractmethod
    def values(self, model: NoiseModel) -> np.ndarray:
        """Read this mechanism's values, in its own unit.

        Units differ by mechanism: a probability per operation for the channel scales, a rate in
        1/s for the idling ones.

        Args:
            model: The model to read.

        Returns:
            One value per component this mechanism touches, in the table's own order.

        """

    @abstractmethod
    def scale_noise_model(self, model: NoiseModel, factor: float) -> NoiseModel:
        """Multiply this mechanism by *factor*, leaving every other mechanism where it was.

        Args:
            model: The model to perturb. It is read, never modified.
            factor: Multiplier applied to this mechanism alone.

        Returns:
            A new model, leaving *model* unchanged.

        """

    def mean(self, model: NoiseModel) -> float:
        """Summarize this mechanism as one number, the mean of :meth:`values`.

        It usually tracks a uniform scaling exactly, moving with the factor applied. It does not when the
        scaled rate is not the one read, e.g. an ``IdlingRateMechanism`` with ``scale_echo=False`` on a
        model using dynamical decoupling reads the echo rate but scales only the bare one.

        Args:
            model: The model to read.

        Returns:
            The mean of the per-component values, or ``nan`` when the mechanism touches nothing.

        """
        values = self.values(model)
        return float(np.mean(values)) if values.size else float("nan")


def scale_noise_model_uniformly(model: NoiseModel, mechanisms: Iterable[Mechanism], factor: float) -> NoiseModel:
    """Multiply every mechanism of *mechanisms* by *factor*, leaving the others where they were.

    Scales the noise vector without turning it: one factor on every axis moves the operating point
    along the ray through it, leaving the mix of error sources unchanged.

    Args:
        model: The model to perturb. It is read, never modified.
        mechanisms: The mechanisms to scale, typically all of
            :attr:`~iqm.qecs.error_model.NoiseModel.mechanisms`.
        factor: Multiplier applied to every one of them.

    Returns:
        A new model, leaving *model* unchanged, even when *mechanisms* is empty.

    """
    perturbed = model
    for mechanism in mechanisms:
        perturbed = mechanism.scale_noise_model(perturbed, factor)
    # Each mechanism already copies, so this only fires when none of them ran.
    return perturbed if perturbed is not model else model.copy()
