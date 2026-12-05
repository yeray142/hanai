# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from importlib.metadata import PackageNotFoundError, version as _version

# -- Project information -----------------------------------------------------

project = "Hanai"
copyright = "2025-2026, yeray142"
author = "yeray142"
try:
    release = _version("hanai")
except PackageNotFoundError:  # docs built without installing the package
    release = "0.0.2"
version = ".".join(release.split(".")[:2])

# -- General configuration ---------------------------------------------------

extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_rtd_theme",
    "myst_parser",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

# Document classes under their public import path (hanai.encoders.FRQIEncoder),
# keep source order, and show signatures without type-hint noise.
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_class_signature = "separated"
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_google_docstring = True
napoleon_numpy_docstring = True

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

# -- Options for HTML output -------------------------------------------------

html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_logo = "_static/logo-mark.svg"
html_favicon = "_static/logo-mark.svg"
html_css_files = ["custom.css"]
html_title = f"Hanai {release}"
html_theme_options = {"navigation_depth": 3, "collapse_navigation": False}
