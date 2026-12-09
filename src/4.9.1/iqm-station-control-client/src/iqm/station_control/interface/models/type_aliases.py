# Copyright 2025 IQM Quantum Computers Oyj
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

"""Type hint aliases used in the station control interface."""

from typing import Literal, TypeAlias
from uuid import UUID

import numpy as np

# Allow using string UUIDs in API calls directly for convenience.
# StrUUID works if UUIDs will be serialized to strings by the client anyway,
# and then deserialized back to UUID on the server side.
StrUUID: TypeAlias = str | UUID
StrUUIDOrDefault: TypeAlias = str | UUID | Literal["default"]

DutType: TypeAlias = Literal["chip", "twpa"]
GetObservationsMode: TypeAlias = Literal["all_latest", "tags_and", "tags_or", "sequence"]
SoftwareVersionSet: TypeAlias = dict[str, str]
SweepResults: TypeAlias = dict[str, list[np.ndarray]]
"""Raw results of a run job.

Maps readout labels to flattened arrays of measurement data. Interpretation requires metadata
stored in :class:`.RunDefinition`.
"""

# Keep 'str' for potential new sources
Source: TypeAlias = Literal["iqm-server", "iqm-station-control"] | str
"""Type indicating the source of a particular job-related object from the server."""
