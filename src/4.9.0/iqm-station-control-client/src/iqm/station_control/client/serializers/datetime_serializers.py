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

"""Serializers and deserializers for datetime related models."""

from datetime import datetime
from typing import overload


@overload
def serialize_datetime(timestamp: None) -> None: ...


@overload
def serialize_datetime(timestamp: datetime) -> str: ...


def serialize_datetime(timestamp: datetime | None) -> str | None:
    """Convert a datetime object to a string formatted according to ISO."""
    if not timestamp:
        return None
    return timestamp.isoformat(sep=" ")


@overload
def deserialize_datetime(timestamp: None) -> None: ...


@overload
def deserialize_datetime(timestamp: str) -> datetime: ...


def deserialize_datetime(timestamp: str | None) -> datetime | None:
    """Convert a string formatted according to ISO to a datetime object."""
    if not timestamp:
        return None
    return datetime.fromisoformat(timestamp)
