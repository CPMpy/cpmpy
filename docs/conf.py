# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

# -- Path setup --------------------------------------------------------------

# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import os
import sys
sys.path.insert(0, os.path.abspath('..'))
sys.path.insert(0, os.path.abspath('../..'))
import cpmpy
from cpmpy.solvers.utils import SolverLookup

# Capabilities column of the solver table in index.rst.
rst_prolog = "\n".join(
    f".. |caps-{name}| replace:: {solver.capability_string()}"
    for name, solver in SolverLookup.base_solvers()
) + "\n"


# -- Project information -----------------------------------------------------

project = 'CPMpy'
copyright = '2026, Tias Guns'
author = 'Tias Guns'

# The full version, including alpha/beta/rc tags
release = '0.9.24'

# variables to be accessed from html
html_context = {
    'release': release,
    'webpage':  f'https://{project}.readthedocs.io/'
}

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.mathjax',
    'sphinx.ext.viewcode',
    'myst_parser',
    'sphinx_rtd_theme',
    'sphinx_automodapi.automodapi',
    'sphinx_automodapi.smart_resolver',
    'sphinx.ext.napoleon',
    'sphinx.ext.todo',
    'sphinx.ext.autosectionlabel'
]

myst_enable_extensions = [
    "amsmath",
    "attrs_inline",
    "colon_fence",
    "deflist",
    "dollarmath",
    "fieldlist",
    "html_admonition",
    "html_image",
    "replacements",
    "smartquotes",
    "strikethrough",
    "substitution",
    "tasklist",
]

numpydoc_show_class_members = False
numpydoc_show_inherited_class_members = False
napoleon_use_param = True
napoleon_use_rtype = True


todo_include_todos = True

source_suffix =  ['.rst', '.md']
# source_suffix =  '.rst'

# The master toctree document.
master_doc = 'index'

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ['_build', 'Thumbs.db', '.DS_Store']


# Autodoc settings
autodoc_default_flags = ['members', 'special-members']

# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"
html_logo = "CPMpy_Logo__Vertical_White.png"
html_theme_options = {
    "logo_only": True,  # logo already includes the CPMpy wordmark
}

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

# man_pages = [
#     (master_doc, 'pysat', u'PySAT Documentation',
#      [author], 1)
# ]

# -- Options for HTMLHelp output ---------------------------------------------

# Output file base name for HTML help builder.
htmlhelp_basename = 'cpmpy'