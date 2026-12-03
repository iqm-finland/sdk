# Copyright 2026 IQM Quantum Computers Oyj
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
"""Models and schema of the EXA objects of IQM Server.

An EXA object is a generic record with string labels and named artifacts. EXA runs and sequences are
stored as EXA objects, see :class:`ExaObjectType`, :class:`ExaArtifact` and the ``*_LABEL`` constants
for the schema. A finalized EXA object cannot be changed anymore.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime
from enum import StrEnum
import json
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

from pydantic import Field
import requests

from iqm.station_control.interface.pydantic_base import PydanticBase

if TYPE_CHECKING:
    from iqm.iqm_server_client.iqm_server_client import IQMServerClient


class ExaObjectType(StrEnum):
    """Type of an EXA object, the value of its :data:`TYPE_LABEL` label."""

    RUN = "run"
    """The object is an EXA run."""
    SEQUENCE = "sequence"
    """The object is an EXA sequence."""
    SOFTWARE_VERSION_SET = "software_version_set"
    """The object is a software version set."""


class ExaArtifact(StrEnum):
    """Names of the artifacts of EXA run and sequence objects."""

    RUN = "run"
    """Artifact of a run object: the protobuf run definition (``station_control.v2.RunDefinition``) of the run,
    or the run in the JSON form of the station control API ``GET /runs/{run_id}``, by its content type."""
    RESULT = "result"
    """Artifact of a run object (protobuf sweep results) and of a sequence object (sequence result JSON)."""
    SOFTWARE_VERSION_SET = "software_version_set"
    """Artifact of a software version set object: the set as a JSON object of package names and versions."""


TYPE_LABEL = "type"
"""Label holding the :class:`ExaObjectType` of the object."""
RUN_ID_LABEL = "run_id"
"""Label holding the EXA run ID of a run object."""
USERNAME_LABEL = "username"
"""Label holding the username of a run object."""
EXPERIMENT_LABEL_LABEL = "experiment_label"
"""Label holding the experiment label of a run object."""
SOFTWARE_VERSION_SET_ID_LABEL = "sw_version_set_id"
"""Label holding the software version set ID of a run object. Shortened from the run field name
``software_version_set_id`` to fit the label key length limit of IQM Server."""
VERSION_INTEGER_HASH_LABEL = "version_integer_hash"
"""Label holding the hash of a software version set object, which is also its integer ID."""
SEQUENCE_ID_LABEL = "sequence_id"
"""Label holding the EXA sequence ID of a sequence object."""
ORIGIN_ID_LABEL = "origin_id"
"""Label holding the origin ID of a sequence object."""
ORIGIN_URI_LABEL = "origin_uri"
"""Label holding the origin URI of a sequence object."""

MAX_LABEL_FILTER_VALUES = 10
"""Most values IQM Server accepts in one label filter."""
MAX_BATCH_SIZE = 1000
"""Largest page size IQM Server accepts in a query."""


class ExaObjectArtifact(PydanticBase):
    """Metadata of a named file of an EXA object. The data is downloaded separately."""

    name: str
    """Name of the artifact, unique within the object."""
    content_type: str
    """Content type that the artifact was uploaded with."""
    size_bytes: int
    """Size of the artifact data in bytes."""
    created_timestamp: datetime
    """Time when the first artifact with this name was uploaded."""
    updated_timestamp: datetime
    """Time when the artifact data was last replaced."""


class ExaObject(PydanticBase):
    """An EXA object, such as a run or a sequence."""

    id: UUID
    """IQM Server ID of the object. Not the same as the EXA run or sequence ID."""
    created_timestamp: datetime
    """Time when the object was created."""
    updated_timestamp: datetime
    """Time when the labels or the artifacts of the object last changed."""
    finalized_timestamp: datetime | None = None
    """Time when the object was finalized, None if it is not. A finalized object cannot be changed anymore."""
    labels: dict[str, str] = Field(default_factory=dict)
    """Labels of the object."""
    artifacts: list[ExaObjectArtifact] = Field(default_factory=list)
    """Artifacts of the object, sorted by name."""

    def artifact(self, name: str) -> ExaObjectArtifact | None:
        """Return the artifact ``name``, or None if the object does not have it."""
        return next((artifact for artifact in self.artifacts if artifact.name == name), None)


class ExaObjectPage(PydanticBase):
    """One page of EXA objects."""

    items: list[ExaObject]
    """Objects of the page, newest first."""
    next_cursor: str | None = None
    """Cursor of the next page, None when there are no more pages. A page can hold fewer objects than
    the page size and still have more pages after it."""


class ExaObjectsApi:
    """Client of the EXA object routes of IQM Server.

    Args:
        client: Client used to send the requests.

    """

    def __init__(self, client: IQMServerClient):
        self.client = client

    def create(self, labels: Mapping[str, str]) -> ExaObject:
        """Create an EXA object with the given labels and no artifacts, and return it."""
        response = self.client.send_request(
            requests.post, "exa-objects", json_data=json.dumps({"labels": dict(labels)})
        )
        return ExaObject.model_validate_json(response.text)

    def query(
        self,
        labels: Mapping[str, Sequence[str]],
        *,
        created: tuple[datetime, datetime] | None = None,
        batch_size: int = 100,
        limit: int | None = None,
    ) -> Iterator[ExaObject]:
        """Iterate over the EXA objects that match every given filter, newest first.

        Args:
            labels: For each key, the object must have that key with one of the values. At most
                :data:`.MAX_LABEL_FILTER_VALUES` values per key.
            created: Creation time range, start included and end excluded.
            batch_size: Most objects fetched in one request.
            limit: Most objects to return. None, 0 or a negative number means no limit.

        """
        if limit is not None and limit > 0:
            batch_size = min(batch_size, limit)
        else:
            limit = None
        params: dict[str, Any] = {
            "label": [f"{key}:{value}" for key, values in labels.items() for value in values],
            "page_size": max(1, min(batch_size, MAX_BATCH_SIZE)),
        }
        if created is not None:
            params["created_start"], params["created_end"] = created[0].isoformat(), created[1].isoformat()
        returned = 0
        while True:
            response = self.client.send_request(requests.get, "exa-objects/query", params=params)
            page = ExaObjectPage.model_validate_json(response.text)
            for exa_object in page.items:
                yield exa_object
                returned += 1
                if limit is not None and returned >= limit:
                    return
            if page.next_cursor is None:
                return
            # The cursor keeps the filters and the page size of the query, and cannot be combined with them.
            params = {"cursor": page.next_cursor}

    def put_artifact(self, object_id: UUID, name: str, data: bytes, content_type: Literal["json", "protobuf"]) -> None:
        """Upload an artifact of an EXA object, replacing an artifact with the same name.

        Args:
            object_id: IQM Server ID of the object.
            name: Name of the artifact.
            data: The artifact data.
            content_type: Whether the data is JSON (UTF-8) or protobuf.

        """
        path = f"exa-objects/{object_id}/artifacts/{name}"
        if content_type == "json":
            self.client.send_request(requests.put, path, json_data=data.decode("utf-8"))
        else:
            self.client.send_request(requests.put, path, protobuf_data=data)

    def get_artifact(self, object_id: UUID, name: str) -> bytes:
        """Download the data of an artifact of an EXA object."""
        response = self.client.send_request(requests.get, f"exa-objects/{object_id}/artifacts/{name}")
        return response.content

    def finalize(self, object_id: UUID) -> ExaObject:
        """Finalize an EXA object, so that its labels and artifacts cannot be changed anymore, and return it.

        Finalizing an object that is already finalized changes nothing.
        """
        response = self.client.send_request(requests.post, f"exa-objects/{object_id}/finalize")
        return ExaObject.model_validate_json(response.text)
