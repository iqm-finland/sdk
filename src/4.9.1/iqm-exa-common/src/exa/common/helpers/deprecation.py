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

from datetime import date
from typing import LiteralString, cast

from exa.common.errors.iqm_error import ValidationError


def _assert_iso_8601_format(since: str) -> None:
    try:
        # This is strict about the ISO calendar date form.
        # '2025-9-3' will fail; '2025-09-03' passes.
        date.fromisoformat(since)
    except ValueError:
        raise ValidationError("Invalid date format. Use 'YYYY-MM-DD'.")


def format_deprecated(old: str, new: str | None, since: str) -> LiteralString:  # noqa: D103
    _assert_iso_8601_format(since)
    message: str = f"{old} is deprecated since {since}, it may be removed from the codebase in the next major release."
    if new:
        message += f" Use {new} instead."
    return cast(LiteralString, message)
