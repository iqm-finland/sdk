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

"""An extra logging level used by all IQM packages.

Python offers five levels by default, but a level such as ``INFO`` ends up serving two different users at once:
the person running an experiment, and the developer looking into a problem. We introduce an extra level to
keep them apart::

    CRITICAL   50
    ERROR      40
    WARNING    30   something unexpected happened and may need fixing, the work continues
    USER       28   messages meant for the person running the experiment (moves down if 28 is taken)
    INFO       20   progress and status details about the execution, for developers and support
    DEBUG      10   detailed debugging information for developers

Use it with :meth:`logging.Logger.log`::

    from exa.common.logger import USER

    logger.log(USER, "Executing %s", sequence)
"""

import logging
from typing import Final
import warnings

__all__ = ["USER", "register_levels"]

_PREFERRED_USER: Final = 28
"""Preferred numeric value of the USER logging level."""
_USER_NAME: Final = "USER"
"""Name registered for the USER logging level."""
_LOWEST_USER: Final = 21
"""Lowest numeric value that keeps USER above INFO."""


def _is_free_or_ours(number: int) -> bool:
    # getLevelName returns a "Level N" placeholder when the number has no registered name.
    name = logging.getLevelName(number)
    return name.startswith("Level ") or name == _USER_NAME


def _choose_user_level() -> int:
    # Done at import, before anyone imports USER, so the value is final for every importer.
    for number in range(_PREFERRED_USER, _LOWEST_USER - 1, -1):
        if _is_free_or_ours(number):
            return number
    return _PREFERRED_USER


USER: Final = _choose_user_level()
"""Messages for the person running the experiment.

Normally 28. If another library already uses 28, the first free number below it is used instead.
"""

_registered = False
"""Whether the USER level has been successfully registered in this process."""


def register_levels() -> None:
    """Define the name of the extra level, and warn if the level number had to move.

    This only adds the name to the tables :mod:`logging` uses to turn a level number into a name. It has to run
    before the first message is written, or the level shows up as ``Level 28``.

    If another library already uses level 28, :const:`USER` was moved to a free level at import time, and a
    :class:`UserWarning` tells the user which level is used instead.

    If another library renames the level after it was registered, later calls emit a :class:`UserWarning` and
    continue.

    Raises:
        RuntimeError: If the name is already used for a different level number, or the level number is already
            used for a different name.

    """
    global _registered  # noqa: PLW0603
    if _registered:
        # Another library can rename the level after we registered it, and logging keeps one name per number.
        name = logging.getLevelName(USER)
        if name != _USER_NAME:
            warnings.warn(
                f"Logging level {USER} was renamed to '{name}' by another library. Messages at the {_USER_NAME} "
                f"level are shown as '{name}'.",
                UserWarning,
                stacklevel=2,
            )
        return

    registered_level = logging.getLevelNamesMapping().get(_USER_NAME)
    registered_name = logging.getLevelName(USER)
    if registered_level is not None and registered_level != USER:
        raise RuntimeError(
            f"Logging level name '{_USER_NAME}' is already used for level {registered_level}, but {USER} was expected."
        )
    if registered_level is None:
        if not registered_name.startswith("Level "):
            raise RuntimeError(
                f"Logging level {USER} is already used for the name '{registered_name}', but '{_USER_NAME}' was "
                "expected."
            )
        logging.addLevelName(USER, _USER_NAME)

    if USER != _PREFERRED_USER:
        warnings.warn(
            f"Logging level {_PREFERRED_USER} is already used for '{logging.getLevelName(_PREFERRED_USER)}'. "
            f"The logging level {_USER_NAME} uses level {USER} instead.",
            UserWarning,
            stacklevel=2,
        )

    _registered = True
