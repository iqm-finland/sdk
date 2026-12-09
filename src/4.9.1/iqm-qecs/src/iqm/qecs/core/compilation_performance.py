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

"""Warn when stim or stimflow are older than the versions with faster circuit compilation."""

from functools import cache
from importlib.metadata import PackageNotFoundError, version
import logging

from packaging.version import InvalidVersion
from packaging.version import parse as parse_version

_logger = logging.getLogger(__name__)

RECOMMENDED_VERSIONS = [("stim", "1.17.dev1784161823"), ("stimflow", "1.17.dev1784161823")]
"""Packages with the oldest version of each that has the improvements."""


def _older_installed_version(package: str, recommended_version: str) -> str | None:
    """Return the installed version if it is older than the recommended one, else None."""
    try:
        installed = version(package)
        is_older = parse_version(installed) < parse_version(recommended_version)
    except PackageNotFoundError:
        _logger.debug("Skipping version check: %s is not installed.", package)
        return None
    except InvalidVersion:
        _logger.debug("Skipping version check: could not parse the version of %s.", package)
        return None
    return installed if is_older else None


@cache
def warn_if_compilation_is_slow() -> None:
    """Emit a warning if stim or stimflow lack the compilation performance improvements."""
    try:
        for package, recommended_version in RECOMMENDED_VERSIONS:
            installed = _older_installed_version(package, recommended_version)
            if installed is not None:
                _logger.warning(
                    "Installed %s %s is older than %s. "
                    'For faster compilation, install a newer version: pip install --pre "%s>=%s"',
                    package,
                    installed,
                    recommended_version,
                    package,
                    recommended_version,
                )
    except Exception:
        _logger.debug("Could not check stim and stimflow versions.", exc_info=True)
