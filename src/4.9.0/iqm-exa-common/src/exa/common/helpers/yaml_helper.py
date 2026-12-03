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

"""YAML utilities."""

import logging
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML, YAMLError

from exa.common.errors.iqm_error import InvalidOperationError

logger = logging.getLogger(__name__)


def load_yaml(path: Path | str) -> dict[str, Any]:
    """Load a YAML file from the given path and raise error if the file can't be loaded."""
    yaml = YAML(typ="safe", pure=True)
    path = path if isinstance(path, Path) else Path(path)
    with path.open(encoding="utf-8") as file:
        try:
            data = yaml.load(file)
        except YAMLError as err:
            raise InvalidOperationError(f"Failed to load YAML file from {path}.") from err
    logger.debug("Loaded a YAML file from %s.", path)
    return data


def dump_yaml(data: dict[str, Any], path: Path | str) -> None:
    """Dump a YAML data to the given path. Create missing directories if necessary."""
    yaml = YAML(typ="safe", pure=True)
    path = path if isinstance(path, Path) else Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.dump(data, file)
    logger.debug("Saved a YAML file to %s.", path)
