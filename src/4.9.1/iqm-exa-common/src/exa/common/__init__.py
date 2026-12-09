# Copyright 2024 IQM Quantum Computers Oyj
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

"""Shared errors, helpers, control structures, settings, API models etc."""

from importlib.metadata import PackageNotFoundError, version
import warnings

from exa.common.logger import register_levels

# Register the extra level name before any message can use it. This only fills in the name tables of the
# logging module. It adds no handler and sets no level, so it is not logging setup, which stays with the
# application. A clash with another library must never break the import, so it only warns here. init_loggers()
# still raises.
try:
    register_levels()
except RuntimeError as error:
    warnings.warn(f"The logging level USER was not registered: {error}", stacklevel=2)

try:
    # Change here if project is renamed and does not equal the package name
    DIST_NAME = "iqm-exa-common"
    __version__ = version(DIST_NAME)
except PackageNotFoundError:
    __version__ = "unknown"
finally:
    del version, PackageNotFoundError
