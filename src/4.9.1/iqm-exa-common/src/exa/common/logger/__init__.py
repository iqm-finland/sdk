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

"""Helper to initialize loggers to the specified logging level."""

__all__ = ["USER", "LoggerSettings", "clear_logger_settings", "get_logger_settings", "init_loggers", "register_levels"]

from .levels import USER, register_levels
from .logger import LoggerSettings, clear_logger_settings, get_logger_settings, init_loggers
