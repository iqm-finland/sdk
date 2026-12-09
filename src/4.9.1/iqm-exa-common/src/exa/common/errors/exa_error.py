# Copyright 2019 IQM Quantum Computers Oyj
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

"""EXA errors."""

import warnings

from typing_extensions import deprecated

from exa.common.errors.iqm_error import ValidationError
from exa.common.helpers.deprecation import format_deprecated

DEPRECATION_MSG = (
    format_deprecated(old="`ExaError`", new=None, since="2026-03-10")
    + " Please use the most relevant subclass of `IQMError` (e.g., `NotFoundError`, `ConflictError`) "
    "instead of the base `ValidationError` where possible."
)


@deprecated(DEPRECATION_MSG)
class ExaError(ValidationError):
    """Deprecated alias for ValidationError.

    This class remains for backward compatibility but will be removed in
    a future major release. Users should migrate to a specific subclass
    of the abstract `IQMError` to ensure correct error mapping.
    """

    def __init__(self, *args, **kwargs):
        warnings.warn(DEPRECATION_MSG, category=DeprecationWarning, stacklevel=2)
        super().__init__(*args, **kwargs)
