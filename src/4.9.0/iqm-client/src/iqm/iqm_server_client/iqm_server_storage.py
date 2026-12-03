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

"""Implementation of the StorageInterface for remote IQM Server communication.

This module provides the :class:`IQMServerStorage` class, which implements the
standardized storage interface via the IQM Server's REST API.
"""

from collections.abc import Iterator, Sequence
from datetime import UTC, datetime, timedelta
from functools import cache
import heapq
from itertools import islice, product
import json
from typing import Any
from uuid import UUID
import warnings

from iqm.data_definitions.station_control.v2.run_definition_pb2 import RunDefinition as RunDefinitionProto
from iqm.iqm_server_client import IQMServerClient
from iqm.iqm_server_client.exa_objects import (
    EXPERIMENT_LABEL_LABEL,
    MAX_LABEL_FILTER_VALUES,
    ORIGIN_ID_LABEL,
    ORIGIN_URI_LABEL,
    RUN_ID_LABEL,
    SEQUENCE_ID_LABEL,
    SOFTWARE_VERSION_SET_ID_LABEL,
    TYPE_LABEL,
    USERNAME_LABEL,
    ExaArtifact,
    ExaObject,
    ExaObjectsApi,
    ExaObjectType,
)
from iqm.iqm_server_client.models import ObservationQueryResponse, ObservationSetQueryResponse
from iqm.iqm_server_client.observation_query import build_observation_query, build_observation_set_query
import requests

from exa.common.errors import ConflictError, NotFoundError
from iqm.station_control.client.list_models import (
    DutFieldDataList,
    ObservationDataList,
    ObservationDefinitionList,
    ObservationUpdateList,
)
from iqm.station_control.client.serializers import (
    deserialize_run_data,
    deserialize_run_definition,
    deserialize_sweep_results,
)
from iqm.station_control.interface.models import (
    DutFieldData,
    DynamicQuantumArchitecture,
    ObservationData,
    ObservationDefinition,
    ObservationLite,
    ObservationSetData,
    ObservationSetDefinition,
    ObservationSetUpdate,
    ObservationUpdate,
    RunData,
    RunDefinition,
    RunLite,
    SequenceMetadataData,
    SequenceMetadataDefinition,
    SequenceResultData,
    SequenceResultDefinition,
    StrUUID,
    SweepData,
    SweepResults,
)
from iqm.station_control.interface.models.jobs import JobExecutorStatus
from iqm.station_control.interface.models.observation_set import CalibrationSet, QualityMetricSet
from iqm.station_control.interface.models.type_aliases import StrUUIDOrDefault
from iqm.station_control.interface.pagination import paginate_with_cursor
from iqm.station_control.interface.storage_interface import StorageInterface


def _is_observation_data_payload(payload: dict[str, Any]) -> bool:
    """Detect whether a raw observation payload already carries full ObservationData fields."""
    return "dut_label" in payload


def _parse_observations(payloads: list[dict[str, Any]], dut_label: str | None) -> list[ObservationData]:
    """Parse raw observation payloads, upgrading legacy ObservationLite-shaped entries to ObservationData.

    NOTE: once IQM Server starts serving ObservationData format observations, this can be removed.
    """
    observations = []
    for payload in payloads:
        if _is_observation_data_payload(payload):
            observations.append(ObservationData.model_validate(payload))
        else:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=DeprecationWarning)
                observations.append(
                    ObservationData.from_observation_lite(ObservationLite.model_validate(payload), dut_label=dut_label)
                )
    return observations


# ruff: noqa: D102
class IQMServerStorage(StorageInterface):
    """Concrete implementation of the StorageInterface using an IQM Server backend."""

    def __init__(self, client: IQMServerClient):
        self.client = client
        self._exa_objects = ExaObjectsApi(client)

    def close(self) -> None:
        """Close the HTTP session of this storage's client, releasing its pooled connections."""
        self.client.close()

    @cache
    def get_chip_design_record(self, dut_label: str) -> dict[str, Any]:
        response = self.client.send_request(
            requests.get, f"quantum-computers/{self.client.quantum_computer}/artifacts/chip-design-records"
        )

        if response.json()[0]["cheddar"]["chip_label"] == dut_label:
            return response.json()[0]
        elif self.client._qcm_data_client is not None:
            return self.client._qcm_data_client.get_chip_design_record(dut_label)
        else:
            raise NotFoundError(f"Chip design record for DUT '{dut_label}' not found.")

    def get_run(self, run_id: StrUUID) -> RunData:
        run_object = self._get_object(ExaObjectType.RUN, run_id)
        return self._read_run_data(run_object)

    def get_sweep_results(self, run_id: StrUUID) -> SweepResults:
        run_object = self._get_object(ExaObjectType.RUN, run_id)
        if run_object.artifact(ExaArtifact.RESULT) is None:
            raise NotFoundError(f"Run {run_id} has no results.")
        return deserialize_sweep_results(self._exa_objects.get_artifact(run_object.id, ExaArtifact.RESULT))

    def query_runs(self, **kwargs: Any) -> Iterator[RunLite]:
        """Query runs, newest first.

        Supported query parameters:

        - ``run_id``
        - ``run_id__in``
        - ``username``
        - ``username__in``
        - ``experiment_label``
        - ``experiment_label__in``
        - ``software_version_set_id``
        - ``software_version_set_id__in``
        - ``limit``

        Other parameters raise :class:`NotImplementedError`.
        """
        params = self.client._clean_query_parameters(RunData, **kwargs)
        limit = params.pop("limit", None)
        labels: dict[str, list[str]] = {TYPE_LABEL: [ExaObjectType.RUN]}
        _add_values_filter(labels, params, RUN_ID_LABEL)
        _add_values_filter(labels, params, USERNAME_LABEL)
        _add_values_filter(labels, params, EXPERIMENT_LABEL_LABEL)
        _add_values_filter(labels, params, "software_version_set_id", SOFTWARE_VERSION_SET_ID_LABEL)
        _check_no_unsupported_filters("query_runs", params)

        run_objects = self._query_objects(labels, limit=limit)
        return (_to_run_lite(self._read_run_data(run_object)) for run_object in run_objects)

    def create_observations(self, observation_definitions: Sequence[ObservationDefinition]) -> list[ObservationData]:
        json_data = self.client.serialize_model(ObservationDefinitionList(list(observation_definitions)))
        response = self.client.send_request(requests.post, "observations", json_data=json_data)
        observations = self.client.deserialize_response(response, ObservationDataList)
        return list(observations)

    def query_observations(self, **kwargs: Any) -> Iterator[ObservationData]:
        # IQM Server's native /observations/query endpoint allows only one (field, lookup) pair
        # per request; build_observation_query() defines what it supports.
        #
        # It also no longer returns each observation's `observation_set_ids` (dropped for
        # performance), so every ObservationData this yields has that field as an empty list
        # regardless of real membership -- fine for filtering by set, but a gap if a caller reads
        # it off the result.
        params, limit = build_observation_query(**kwargs)
        return self._fetch_observations(params, limit=limit)

    def _fetch_observations(self, params: dict[str, Any], *, limit: int | None) -> Iterator[ObservationData]:
        """Run a native observation search, paging through results via "cursor"."""

        def fetch_page(page_size: int, cursor: str | None) -> tuple[list[ObservationData], str | None]:
            request_params: dict[str, Any] = (
                {"cursor": cursor} if cursor is not None else {**params, "page_size": page_size}
            )
            response = self.client.send_request(requests.get, "observations/query", params=request_params)
            result = self.client.deserialize_response(response, ObservationQueryResponse)
            return result.items, result.next_cursor  # type: ignore[union-attr]

        return paginate_with_cursor(fetch_page, limit=limit)

    def update_observations(self, observation_updates: Sequence[ObservationUpdate]) -> list[ObservationData]:
        json_data = self.client.serialize_model(ObservationUpdateList(list(observation_updates)))
        response = self.client.send_request(requests.patch, "observations", json_data=json_data)
        return self.client.deserialize_response(response, ObservationDataList)

    def query_observation_sets(self, **kwargs: Any) -> Iterator[ObservationSetData]:
        # Unlike observations, the native /observation-sets/query endpoint's filters all combine
        # (AND) in one request. build_observation_set_query() defines what this endpoint supports.
        params, limit = build_observation_set_query(**kwargs)

        def fetch_page(page_size: int, cursor: str | None) -> tuple[list[ObservationSetData], str | None]:
            request_params: dict[str, Any] = (
                {"cursor": cursor} if cursor is not None else {**params, "page_size": page_size}
            )
            response = self.client.send_request(requests.get, "observation-sets/query", params=request_params)
            result = self.client.deserialize_response(response, ObservationSetQueryResponse)
            return result.items, result.next_cursor  # type: ignore[union-attr]

        return paginate_with_cursor(fetch_page, limit=limit)

    def create_observation_set(self, observation_set_definition: ObservationSetDefinition) -> ObservationSetData:
        json_data = self.client.serialize_model(observation_set_definition)
        response = self.client.send_request(requests.post, "observation-sets", json_data=json_data)
        return self.client.deserialize_response(response, ObservationSetData)  # type: ignore[return-value]

    def get_observation_set(self, observation_set_id: StrUUID) -> ObservationSetData:
        response = self.client.send_request(requests.get, f"observation-sets/{observation_set_id}")
        return self.client.deserialize_response(response, ObservationSetData)  # type: ignore[return-value]

    def update_observation_set(self, observation_set_update: ObservationSetUpdate) -> ObservationSetData:
        json_data = self.client.serialize_model(observation_set_update)
        response = self.client.send_request(requests.patch, "observation-sets", json_data=json_data)
        return self.client.deserialize_response(response, ObservationSetData)  # type: ignore[return-value]

    def finalize_observation_set(self, observation_set_id: StrUUID) -> None:
        self.client.send_request(requests.post, f"observation-sets/{observation_set_id}/finalize")

    def get_observation_set_observations(self, observation_set_id: StrUUID) -> list[ObservationData]:
        self.get_observation_set(observation_set_id)  # raises NotFoundError if the set doesn't exist
        return list(self.query_observations(observation_set_ids__overlap=[observation_set_id]))

    def get_calibration_set(self, calibration_set_id: StrUUIDOrDefault) -> CalibrationSet:
        response = self.client.send_request(
            requests.get, f"calibration-sets/{self.client.quantum_computer}/{calibration_set_id}"
        )
        payload = response.json()
        observations = _parse_observations(payload.get("observations", []), dut_label=payload.get("dut_label"))
        return CalibrationSet.model_validate({**payload, "observations": observations})

    def get_dynamic_quantum_architecture(self, calibration_set_id: StrUUIDOrDefault) -> DynamicQuantumArchitecture:
        response = self.client.send_request(
            requests.get,
            f"calibration-sets/{self.client.quantum_computer}/{calibration_set_id}/dynamic-quantum-architecture",
        )
        return self.client.deserialize_response(response, DynamicQuantumArchitecture)  # type: ignore[return-value]

    def get_calibration_set_quality_metric_set(self, calibration_set_id: StrUUIDOrDefault) -> QualityMetricSet:
        response = self.client.send_request(
            requests.get,
            f"calibration-sets/{self.client.quantum_computer}/{calibration_set_id}/metrics",
        )
        payload = response.json()
        observations = _parse_observations(payload.get("observations", []), dut_label=payload.get("dut_label"))
        return QualityMetricSet.model_validate({**payload, "observations": observations})

    def get_dut_fields(self, dut_label: str) -> list[DutFieldData]:
        params = {"dut_label": dut_label}
        response = self.client.send_request(requests.get, f"{self.client.proxy_path}/dut-fields", params=params)
        return self.client.deserialize_response(response, DutFieldDataList)

    def query_sequence_metadatas(self, **kwargs: Any) -> Iterator[SequenceMetadataData]:
        """Query sequence metadatas, newest first.

        Supported query parameters:

        - ``origin_id``
        - ``origin_id__in``
        - ``origin_uri``
        - ``created_timestamp__range``
        - ``limit``

        Other parameters, such as ``origin_uri__icontains``, raise :class:`NotImplementedError`.
        """
        params = self.client._clean_query_parameters(SequenceMetadataData, **kwargs)
        limit = params.pop("limit", None)
        labels: dict[str, list[str]] = {TYPE_LABEL: [ExaObjectType.SEQUENCE]}
        _add_values_filter(labels, params, ORIGIN_ID_LABEL)
        if (origin_uri := params.pop(ORIGIN_URI_LABEL, None)) is not None:
            labels[ORIGIN_URI_LABEL] = [str(origin_uri)]
        created = None
        if (created_range := params.pop("created_timestamp__range", None)) is not None:
            start, end = created_range
            # Station control includes the end of the range, IQM Server excludes it.
            created = (start, end + timedelta(microseconds=1))
        _check_no_unsupported_filters("query_sequence_metadatas", params)

        sequence_objects = self._query_objects(labels, created=created, limit=limit)
        return (_to_sequence_metadata(sequence_object) for sequence_object in sequence_objects)

    def create_sequence_metadata(
        self, sequence_metadata_definition: SequenceMetadataDefinition
    ) -> SequenceMetadataData:
        """Create a sequence object without a result.

        Raises:
            ConflictError: If the sequence exists already.

        """
        sequence_id = sequence_metadata_definition.sequence_id
        if self._find_object(ExaObjectType.SEQUENCE, sequence_id) is not None:
            raise ConflictError(f"Sequence metadata {sequence_id} exists already.")
        sequence_object = self._exa_objects.create(
            {
                TYPE_LABEL: ExaObjectType.SEQUENCE,
                SEQUENCE_ID_LABEL: str(sequence_id),
                ORIGIN_ID_LABEL: sequence_metadata_definition.origin_id,
                ORIGIN_URI_LABEL: sequence_metadata_definition.origin_uri,
            },
        )
        return _to_sequence_metadata(sequence_object)

    def save_sequence_result(self, sequence_result_definition: SequenceResultDefinition) -> SequenceResultData:
        """Create or replace the result of a sequence, as the ``result`` artifact of its sequence object.

        A final result finalizes the sequence object, so that it cannot be changed anymore.

        Raises:
            NotFoundError: If the sequence has no metadata, see :meth:`create_sequence_metadata`.
            ConflictError: If the sequence has a final result already.

        """
        sequence_id = sequence_result_definition.sequence_id
        sequence_object = self._get_object(ExaObjectType.SEQUENCE, sequence_id, what="Sequence metadata")
        if sequence_object.finalized_timestamp is not None:
            raise ConflictError(f"The result of sequence {sequence_id} is final and cannot be replaced.")
        now = datetime.now(UTC)
        previous = self._read_sequence_result(sequence_object)
        result = SequenceResultData(
            sequence_id=sequence_id,
            data=sequence_result_definition.data,
            final=sequence_result_definition.final,
            created_timestamp=previous.created_timestamp if previous is not None else now,
            modified_timestamp=now if previous is not None else None,
        )
        self._exa_objects.put_artifact(
            sequence_object.id, ExaArtifact.RESULT, result.model_dump_json().encode("utf-8"), "json"
        )
        if result.final:
            self._exa_objects.finalize(sequence_object.id)
        return result

    def get_sequence_result(self, sequence_id: StrUUID) -> SequenceResultData:
        sequence_object = self._get_object(ExaObjectType.SEQUENCE, sequence_id, what="Sequence result")
        result = self._read_sequence_result(sequence_object)
        if result is None:
            raise NotFoundError(f"Sequence result {sequence_id} does not exist.")
        return result

    def _find_object(self, object_type: ExaObjectType, exa_id: StrUUID) -> ExaObject | None:
        """Find the EXA object of a run or sequence by its EXA ID, or return None."""
        id_label = RUN_ID_LABEL if object_type == ExaObjectType.RUN else SEQUENCE_ID_LABEL
        # The newest object wins, should the same ID ever be stored twice.
        return next(self._query_objects({TYPE_LABEL: [object_type], id_label: [str(exa_id)]}, limit=1), None)

    def _get_object(self, object_type: ExaObjectType, exa_id: StrUUID, *, what: str | None = None) -> ExaObject:
        """Get the EXA object of a run or sequence by its EXA ID.

        Raises:
            NotFoundError: If there is no such object.

        """
        exa_object = self._find_object(object_type, exa_id)
        if exa_object is None:
            raise NotFoundError(f"{what or object_type.capitalize()} {exa_id} does not exist.")
        return exa_object

    def _query_objects(
        self,
        labels: dict[str, list[str]],
        *,
        created: tuple[datetime, datetime] | None = None,
        limit: int | None,
    ) -> Iterator[ExaObject]:
        """Iterate over the objects that have, for each key of ``labels``, one of the given values.

        IQM Server limits the number of values in a label filter, so long lists of values are queried
        in chunks. Each chunk is returned newest first, and the chunks are merged so that all the objects
        are returned newest first. ``limit`` applies to the merged objects.
        """
        chunked_labels = [
            [
                (key, values[start : start + MAX_LABEL_FILTER_VALUES])
                for start in range(0, len(values), MAX_LABEL_FILTER_VALUES)
            ]
            for key, values in labels.items()
        ]
        if limit is not None and limit <= 0:
            limit = None
        # No chunk can contribute more than ``limit`` objects to the newest ``limit`` objects.
        chunks = [
            self._exa_objects.query(dict(chunk), created=created, limit=limit) for chunk in product(*chunked_labels)
        ]
        merged = heapq.merge(*chunks, key=lambda exa_object: exa_object.created_timestamp, reverse=True)
        return islice(merged, limit)

    def _read_run_data(self, run_object: ExaObject) -> RunData:
        """Download and parse the ``run`` artifact of a run object.

        A JSON artifact is the run in the JSON form of the station control API. Any other artifact is the
        protobuf run definition, and the timestamps of the run come from the run object.
        """
        artifact = run_object.artifact(ExaArtifact.RUN)
        if artifact is None:
            raise NotFoundError(f"Run {run_object.labels.get(RUN_ID_LABEL)} has no run data.")
        data = self._exa_objects.get_artifact(run_object.id, ExaArtifact.RUN)
        if artifact.content_type.split(";")[0].strip() == "application/json":
            return deserialize_run_data(json.loads(data))
        proto = RunDefinitionProto()
        proto.ParseFromString(data)
        return _to_run_data(deserialize_run_definition(proto), run_object)

    def _read_sequence_result(self, sequence_object: ExaObject) -> SequenceResultData | None:
        """Download and parse the ``result`` artifact of a sequence object, or return None if it has none."""
        if sequence_object.artifact(ExaArtifact.RESULT) is None:
            return None
        return SequenceResultData.model_validate_json(
            self._exa_objects.get_artifact(sequence_object.id, ExaArtifact.RESULT)
        )

    def serialize(self) -> dict[str, Any]:
        return {
            "client": self.client.serialize(),
        }

    @classmethod
    def deserialize(cls, data: dict[str, Any]) -> "IQMServerStorage":
        return cls(
            client=IQMServerClient.deserialize(data["client"]),
        )


def _add_values_filter(
    labels: dict[str, list[str]], params: dict[str, Any], param: str, label: str | None = None
) -> None:
    """Pop the ``param`` and ``param__in`` filters, and add the allowed values as the filter of ``label``.

    ``label`` defaults to ``param``. Nothing is added if neither filter is given.
    """
    values: list[str] | None = None
    if (value := params.pop(param, None)) is not None:
        values = [str(value)]
    if (in_values := params.pop(f"{param}__in", None)) is not None:
        in_set = [str(item) for item in in_values]
        values = in_set if values is None else [item for item in values if item in in_set]
    if values is not None:
        labels[label or param] = values


def _check_no_unsupported_filters(method: str, params: dict[str, Any]) -> None:
    """Raise if any query parameter is left that the EXA object API cannot filter by."""
    if params:
        raise NotImplementedError(
            f"IQMServerStorage doesn't support these '{method}' query parameters: {', '.join(sorted(params))}."
        )


def _to_run_data(run_definition: RunDefinition, run_object: ExaObject) -> RunData:
    """Build run data from the run definition of a run object and the timestamps of the object.

    The run begins when the object is created, and ends when the object is finalized.
    """
    sweep_definition = run_definition.sweep_definition
    timestamps: dict[str, Any] = {
        "created_timestamp": run_object.created_timestamp,
        "modified_timestamp": run_object.updated_timestamp,
        "begin_timestamp": run_object.created_timestamp,
        "end_timestamp": run_object.finalized_timestamp,
    }
    finalized = run_object.finalized_timestamp is not None
    return RunData(
        run_id=run_definition.run_id,
        username=run_definition.username,
        experiment_name=run_definition.experiment_name,
        experiment_label=run_definition.experiment_label,
        options=run_definition.options,
        software_version_set_id=run_definition.software_version_set_id,
        additional_run_properties=run_definition.additional_run_properties,
        hard_sweeps=run_definition.hard_sweeps,
        components=run_definition.components,
        default_data_parameters=run_definition.default_data_parameters,
        default_sweep_parameters=run_definition.default_sweep_parameters,
        sweep_data=SweepData(
            sweep_id=sweep_definition.sweep_id,
            dut_label=sweep_definition.dut_label,
            settings=sweep_definition.settings,
            sweeps=sweep_definition.sweeps,
            return_parameters=sweep_definition.return_parameters,
            job_status=JobExecutorStatus.READY if finalized else JobExecutorStatus.EXECUTION_STARTED,
            **timestamps,
        ),
        **timestamps,
    )


def _to_run_lite(run_data: RunData) -> RunLite:
    """Drop the run configuration from run data."""
    return RunLite(
        run_id=run_data.run_id,
        username=run_data.username,
        experiment_name=run_data.experiment_name,
        experiment_label=run_data.experiment_label,
        options=run_data.options,
        software_version_set_id=run_data.software_version_set_id,
        created_timestamp=run_data.created_timestamp,
        modified_timestamp=run_data.modified_timestamp,
        begin_timestamp=run_data.begin_timestamp,
        end_timestamp=run_data.end_timestamp,
        sweep_id=run_data.sweep_data.sweep_id,
    )


def _to_sequence_metadata(sequence_object: ExaObject) -> SequenceMetadataData:
    """Build sequence metadata from the labels of a sequence object."""
    labels = sequence_object.labels
    return SequenceMetadataData(
        sequence_id=UUID(labels[SEQUENCE_ID_LABEL]),
        origin_id=labels.get(ORIGIN_ID_LABEL, ""),
        origin_uri=labels.get(ORIGIN_URI_LABEL, ""),
        created_timestamp=sequence_object.created_timestamp,
    )
