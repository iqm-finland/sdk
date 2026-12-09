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

"""Implementation of the repetition code."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from iqm.qecs import core

from ..utils.stim_tools import pauli_map_from_xs, pauli_map_from_zs


class RepetitionCodeOptions(BaseModel):
    """Configuration options for :class:`RepetitionCode`."""

    model_config = ConfigDict(validate_assignment=True)

    distance: int = Field(default=3, description="Distance of the code, i.e. the number of data qubits.")
    """Distance of the code, i.e. the number of data qubits."""

    basis: Literal["X", "Z"] = Field(default="Z", description="Stabilizer basis: 'X' for phase-flip, 'Z' for bit-flip.")
    """Stabilizer basis, ``"X"`` for phase-flip and ``"Z"`` for bit-flip."""


class RepetitionCode(core.StabilizerCode):
    """Repetition code with data and ancilla qubits on a line."""

    options = RepetitionCodeOptions()

    def __init__(self, distance: int = 3, basis: Literal["X", "Z"] = "Z"):
        """Generates a repetition code in X/Z-basis with d + d-1 qubits on a line.

        Args:
            distance: The distance of the code, i.e. the number of data qubits.
            basis: The basis of the code, either "X" (phase-flip) or "Z" (bit-flip) determining the
                type of stabilizer checks.

        Returns: None.

        """
        self.options = self.options.model_validate({"distance": distance, "basis": basis})

        stabilizers = []

        for x in range(self.options.distance - 1):
            m = x + 0.5
            data = [x, x + 1]
            stabilizers.append(
                core.Tile(
                    measure_qubit=m,
                    data_qubits=data,
                    bases=self.options.basis,
                    flags={f"basis={self.options.basis}"},
                )
            )

        patch = core.Patch(stabilizers)
        if self.options.basis == "X":
            logical = pauli_map_from_xs([q for q in patch.data_set if q.real == 0], obs_name="LX")
        else:
            logical = pauli_map_from_zs([q for q in patch.data_set if q.real == 0], obs_name="LZ")

        super().__init__(stabilizers=patch, logicals=[(logical)], name="repetition_code")

    @property
    def distance(self) -> int:
        """Distance of the code, equal to the configured ``distance`` option."""
        return self.options.distance
