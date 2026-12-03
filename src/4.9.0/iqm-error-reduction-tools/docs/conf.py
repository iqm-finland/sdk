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

# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html
"""Sphinx configuration."""

import os
import sys

import sphinx_book_theme

# -- Path setup --------------------------------------------------------------

# Find the path to the source files we want to document, relative to the location
# of this file, convert it to an absolute path.
py_path = os.path.join(os.getcwd(), os.path.dirname(__file__), "../src")
sys.path.insert(0, os.path.abspath(py_path))

# -- Project information -----------------------------------------------------

project = "IQM Error Reduction Tools"
author = "IQM Quantum Computers Oyj"

# The short X.Y version.
version = ""
# The full version, including alpha/beta/rc tags.
release = ""
try:
    from iqm.error_reduction_tools import __version__ as version
except ImportError:
    pass
else:
    release = version

copyright = f"2024, IQM Quantum Computers Oyj, Release {release}"

# -- General configuration ---------------------------------------------------

# require a recent version of Sphinx
needs_sphinx = "7.2"

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.mathjax",
    "sphinx.ext.inheritance_diagram",
    "sphinx.ext.todo",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
    "sphinx_copybutton",
    "sphinxcontrib.bibtex",
    "myst_nb",
]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# Include extra files in the HTML docs.
html_extra_path = []

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", ".*"]

# There are two options for replacing |today|: either, you set today to some
# non-false value, then it is used:
# today = ''
# Else, today_fmt is used as the format for a strftime call.
today_fmt = "%Y-%m-%d"


# -- Autodoc ------------------------------------------------------------

# member ordering in autodoc output (default: 'alphabetical')
autodoc_member_order = "bysource"

# where should signature annotations appear in the docs, function signature or parameter description?
autodoc_typehints = "description"
# autodoc_typehints = 'description' puts the __init__ annotations into its docstring,
# which we thus have to include in the class documentation.
autoclass_content = "class"


# -- Autosummary ------------------------------------------------------------

# use autosummary to generate stub pages for API docs
autosummary_generate = True


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
html_theme = "sphinx_book_theme"

# Add any paths that contain custom themes here, relative to this directory.
html_theme_path = [sphinx_book_theme.get_html_theme_path()]

# Theme options are theme-specific and customize the look and feel of a theme
# further.  For a list of options available for each theme, see the
# documentation.
html_theme_options = {}

# A shorter title for the navigation bar.  Default is the same as html_title.
# html_short_title = None

# The name of an image file (relative to this directory) to place at the top
# of the sidebar.
html_logo = "_static/images/logo.png"

# The name of an image file (within the static path) to use as favicon of the
# docs.  This file should be a Windows icon file (.ico) being 16x16 or 32x32
# pixels large.
html_favicon = "_static/images/favicon.ico"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]

# If not '', a 'Last updated on:' timestamp is inserted at every page bottom,
# using the given strftime format.
html_last_updated_fmt = "%Y-%m-%d"

# Output file base name for HTML help builder.
htmlhelp_basename = "iqm_error_reduction_tools-doc"


# -- MathJax options ----------------------------------------------------------

# Here we configure MathJax, mostly to define LaTeX macros.
mathjax3_config = {
    "tex": {
        "macros": {
            "vr": r"\vec{r}",  # no arguments
            "ket": [r"\left| #1 \right\rangle", 1],  # one argument
            "iprod": [r"\left\langle #1 | #2 \right\rangle", 2],  # two arguments
        }
    }
}


# -- External mapping ---------------------------------------------------------


def _path_to_local_objects_inv(component_name: str) -> str:
    # Build path defined in Makefile
    return f"../../build/docs/{component_name}/objects.inv"


python_version = ".".join(map(str, sys.version_info[0:2]))
intersphinx_mapping = {
    "python": ("https://docs.python.org/" + python_version, f"../../.intersphinx/objects-python-{python_version}.inv"),
    "matplotlib": ("https://matplotlib.org/stable", "../../.intersphinx/objects-matplotlib-3.10.8.inv"),
    "networkx": ("https://networkx.org/documentation/stable/", "../../.intersphinx/objects-networkx-3.3.inv"),
    "numpy": ("https://numpy.org/doc/stable", "../../.intersphinx/objects-numpy-2.3.inv"),
    # iqm-station-control-client contains the iqm.station_control.client and iqm.station_control.interface packages.
    # The keys in this dict are just labels for reference. Sphinx will resolve symbols
    # from both packages using the single inventory file.
    "iqm-station-control-client": (
        "../iqm-station-control-client",
        _path_to_local_objects_inv("iqm-station-control-client"),
    ),
    "iqm.pulse": ("../iqm-pulse", _path_to_local_objects_inv("iqm-pulse")),
    "exa.common": ("../iqm-exa-common", _path_to_local_objects_inv("iqm-exa-common")),
    # iqm-client contains iqm.iqm_client, iqm.qiskit_iqm, and iqm.cirq_iqm packages.
    # The keys in this dict are just labels for reference. Sphinx will resolve symbols
    # from all of these packages using the single inventory file.
    "iqm-client": ("../iqm-client", _path_to_local_objects_inv("iqm-client")),
    "iqm-pulla": ("../iqm-pulla", _path_to_local_objects_inv("iqm-pulla")),
}

# -- Options for sphinxcontrib.bibtex -------------------------------------------------

# List of all bibliography files used
bibtex_bibfiles = ["references.bib"]


# -- Options for MyST-NB ------------------------------------------------------
nb_execution_mode = "off"
