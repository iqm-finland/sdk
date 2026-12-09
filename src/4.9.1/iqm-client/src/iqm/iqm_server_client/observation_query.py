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
"""Builds IQM Server's native observation(-set) query parameters from StorageInterface kwargs.

Internal to ``IQMServerStorage``; not part of the StorageInterface/ExecutorInterface contract.
"""

from __future__ import annotations

from typing import Any

from iqm.station_control.interface.pagination import pop_deprecated_offset

# Each key is a StorageInterface.query_observations kwarg; the value is the native (field, lookup)
# pair IQM Server's /observations/query endpoint expects for it.
_FIELD_AND_LOOKUP = {
    "observation_id__in": ("observation_id", "in"),
    "tags__overlap": ("tags", "overlap"),
    "tags__contains": ("tags", "contain"),
    "observation_set_ids__overlap": ("observation_set", "overlap"),
    "source__run_id__in": ("run_id", "in"),
    "source__sequence_id__in": ("sequence_id", "in"),
}


def build_observation_query(**kwargs: Any) -> tuple[dict[str, Any], int | None]:
    """Validate ``query_observations`` kwargs and build the native request params for them.

    Args:
        **kwargs: The kwargs a caller gave to ``StorageInterface.query_observations``.

    Returns:
        ``(params, limit)``.

    Raises:
        NotImplementedError: If kwargs don't match one of the shapes IQM Server supports natively.

    """
    given_kwargs = dict(kwargs)
    dut_label = kwargs.pop("dut_label", None)
    latest = kwargs.pop("latest", None)
    limit = kwargs.pop("limit", None)
    pop_deprecated_offset(kwargs)
    dut_field_single = kwargs.pop("dut_field", None)
    dut_field_in = kwargs.pop("dut_field__in", None)
    if dut_field_in is not None:
        dut_field = dut_field_in
    elif dut_field_single is not None:
        dut_field = [dut_field_single]
    else:
        dut_field = None

    def unsupported() -> NotImplementedError:
        return NotImplementedError(
            "query_observations only supports one query dimension per call on IQM Server: "
            "'observation_id__in' alone, 'observation_set_ids__overlap' alone, or 'dut_label' "
            "together with exactly one of 'tags__overlap', 'tags__contains', "
            "'observation_set_ids__overlap', 'source__run_id__in', or 'source__sequence_id__in' "
            "-- optionally with 'limit', 'dut_field'/'dut_field__in' (not for "
            "'observation_set_ids__overlap' without 'dut_label'), and with latest='dut_field' "
            "(any of the above) or latest='tags' (tags filters only). "
            f"Got: {given_kwargs!r}"
        )

    given = {name: value for name, value in kwargs.items() if value is not None}
    if len(given) != 1 or next(iter(given)) not in _FIELD_AND_LOOKUP:
        raise unsupported()
    ((filter_name, value),) = given.items()
    field, lookup = _FIELD_AND_LOOKUP[filter_name]

    if filter_name == "observation_id__in":
        if dut_label is not None or latest is not None or dut_field is not None:
            raise unsupported()
        return {"field": field, "lookup": lookup, "value": [str(v) for v in value]}, limit

    # "observation_set with lookup=id" is the one (field, lookup) pair that needs no "dut_label":
    # it returns the contents of the given sets regardless of DUT, and takes no "mode" or
    # "dut_field" either.
    if filter_name == "observation_set_ids__overlap" and dut_label is None:
        if latest is not None or dut_field is not None:
            raise unsupported()
        return {"field": field, "lookup": "id", "value": [str(v) for v in value]}, limit

    if dut_label is None:
        raise unsupported()

    supports_any_mode = filter_name in ("tags__overlap", "tags__contains", "observation_set_ids__overlap")
    supports_tag_set_mode = filter_name in ("tags__overlap", "tags__contains")
    mode = None
    if latest == "dut_field":
        if not supports_any_mode:
            raise unsupported()
        mode = "latest_by_dut_field"
    elif latest == "tags":
        if not supports_tag_set_mode:
            raise unsupported()
        mode = "latest_by_dut_field_and_tag_set"
    elif latest is not None:
        raise unsupported()

    params: dict[str, Any] = {
        "field": field,
        "lookup": lookup,
        "value": [str(v) for v in value],
        "dut_label": dut_label,
    }
    if dut_field is not None:
        params["dut_field"] = [str(v) for v in dut_field]
    if mode is not None:
        params["mode"] = mode
    return params, limit


# Each entry is (field name, lookups it supports). Lookups for the same field are mutually
# exclusive -- at most one may be given. "__in" always means the value is (or becomes) a list on
# the wire, even for a field whose other lookup is a single bare value -- e.g. "dut_label" sends
# a one-element list, just like "dut_label__in" would. A field with only the bare lookup
# (observation_set_type) has no list form at all.
_SET_FILTERS = (
    ("observation_set_id", ("", "__in")),
    ("dut_label", ("", "__in")),
    ("describes_id", ("", "__in")),
    ("observation_set_type", ("",)),
)


def build_observation_set_query(**kwargs: Any) -> tuple[dict[str, Any], int | None]:
    """Validate ``query_observation_sets`` kwargs and build the native request params for them.

    Args:
        **kwargs: The kwargs a caller gave to ``StorageInterface.query_observation_sets``.

    Returns:
        ``(params, limit)``.

    Raises:
        NotImplementedError: If kwargs don't match the filters IQM Server supports natively, or
            give none of them.

    """
    given_kwargs = dict(kwargs)
    limit = kwargs.pop("limit", None)
    pop_deprecated_offset(kwargs)
    end_timestamp_isnull = kwargs.pop("end_timestamp__isnull", None)

    def unsupported() -> NotImplementedError:
        return NotImplementedError(
            "query_observation_sets only supports combining 'observation_set_id'/'observation_set_id__in', "
            "'dut_label'/'dut_label__in', 'observation_set_type', 'describes_id'/'describes_id__in', "
            f"and 'end_timestamp__isnull' on IQM Server (optionally with 'limit'). Got: {given_kwargs!r}"
        )

    params: dict[str, Any] = {}
    if end_timestamp_isnull is not None:
        # IQM Server's native "finalized" is end_timestamp__isnull's negation: a set with no
        # end_timestamp (isnull=true) is the one that is *not* finalized yet.
        params["finalized"] = "false" if end_timestamp_isnull else "true"
    for field, lookups in _SET_FILTERS:
        given = {lookup: kwargs.pop(field + lookup, None) for lookup in lookups}
        given = {lookup: value for lookup, value in given.items() if value is not None}
        if len(given) > 1:
            raise unsupported()
        if not given:
            continue
        ((lookup, value),) = given.items()
        if "__in" in lookups:
            params[field] = [str(v) for v in (value if lookup == "__in" else [value])]
        else:
            params[field] = str(value)

    # A query with no filters at all returns an empty page on the native endpoint, rather than
    # every set, so forwarding it would silently return the wrong thing instead of erroring.
    if kwargs or not params:
        raise unsupported()

    return params, limit
