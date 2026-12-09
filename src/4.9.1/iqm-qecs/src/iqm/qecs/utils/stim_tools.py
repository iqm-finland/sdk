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

"""Utilities for working around incompatibilities in stim/stimflow dependencies."""

from collections.abc import Iterable
from inspect import getfullargspec
from typing import Any, Literal

import stim

from iqm.qecs.core import PauliMap, Tile

OBS_NAME_CLASS = "obs_name" if "obs_name" in getfullargspec(PauliMap).kwonlyargs else "name"
OBS_NAME_METHOD = "obs_name" if "obs_name" in getfullargspec(PauliMap.from_xs).kwonlyargs else "name"


def pauli_map_from_qubits(
    mapping: (
        dict[complex, Literal["X", "Y", "Z"] | str]
        | dict[Literal["X", "Y", "Z"] | str, complex | Iterable[complex]]
        | PauliMap
        | Tile
        | stim.PauliString
        | None
    ) = None,
    *,
    obs_name: Any = None,
) -> PauliMap:
    """Return a PauliMap using maps of Paulis to/from qubits."""
    return PauliMap(mapping, **{OBS_NAME_CLASS: obs_name})


def pauli_map_from_xs(xs: Iterable[complex], *, obs_name: Any = None) -> PauliMap:
    """Return a PauliMap mapping the given qubits to the X basis."""
    return PauliMap.from_xs(xs, **{OBS_NAME_METHOD: obs_name})


def pauli_map_from_ys(ys: Iterable[complex], *, obs_name: Any = None) -> PauliMap:
    """Return a PauliMap mapping the given qubits to the Y basis."""
    return PauliMap.from_ys(ys, **{OBS_NAME_METHOD: obs_name})


def pauli_map_from_zs(zs: Iterable[complex], *, obs_name: Any = None) -> PauliMap:
    """Return a PauliMap mapping the given qubits to the Z basis."""
    return PauliMap.from_zs(zs, **{OBS_NAME_METHOD: obs_name})
