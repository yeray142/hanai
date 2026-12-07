# Configuration file for the Sphinx documentation builder.
# https://www.sphinx-doc.org/en/master/usage/configuration.html

import os
import sys
from importlib.metadata import PackageNotFoundError, version as _version
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "_ext"))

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
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx.ext.intersphinx",
    "myst_nb",  # MyST Markdown pages and Jupyter notebooks (includes myst_parser)
    "sphinx_design",
    "sphinx_copybutton",
    "hanai_gallery",  # docs/_ext: the tutorial gallery
]

templates_path = ["_templates"]
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "**/.ipynb_checkpoints"]

# Document classes under their public import path (hanai.encoders.FRQIEncoder),
# keep source order, and show signatures without type-hint noise.
autodoc_member_order = "bysource"
autodoc_typehints = "description"
autodoc_typehints_description_target = "documented"
autodoc_class_signature = "mixed"
autodoc_default_options = {"show-inheritance": True}
autodoc_preserve_defaults = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_rtype = False
napoleon_custom_sections = [("Shape", "notes_style")]

# One page per class and function under api/generated/ (not committed), from the
# templates in _templates/autosummary/.
autosummary_generate = True
autosummary_generate_overwrite = True
add_module_names = False

myst_enable_extensions = ["dollarmath", "colon_fence"]
myst_heading_anchors = 3

# -- Tutorials (myst-nb) -----------------------------------------------------
# Tutorials are notebooks in docs/tutorials/ committed with their outputs, so the docs
# build renders them without running them (fast, no GPU or network needed). The test
# suite executes every tutorial, so a notebook that stops running fails CI.
nb_execution_mode = "off"
nb_merge_streams = True
nb_render_markdown_format = "myst"

# -- Cross-references to other projects --------------------------------------
# Set HANAI_DOCS_OFFLINE=1 to build without network access (no links to these sites).
intersphinx_mapping = {} if os.environ.get("HANAI_DOCS_OFFLINE") else {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
    "pennylane": ("https://docs.pennylane.ai/en/stable", None),
}

# -- Options for HTML output -------------------------------------------------
# https://pydata-sphinx-theme.readthedocs.io/en/stable/user_guide/index.html

html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_favicon = "_static/logo-mark.svg"
html_css_files = ["custom.css"]
html_title = f"Hanai {release}"
html_short_title = "Hanai"

html_theme_options = {
    "logo": {
        "text": "Hanai",
        "image_light": "_static/logo-mark.svg",
        "image_dark": "_static/logo-mark.svg",
        "alt_text": "Hanai: quantum computer vision",
    },
    "header_links_before_dropdown": 6,
    "navbar_align": "left",
    "navbar_end": ["theme-switcher", "navbar-icon-links"],
    "icon_links": [
        {
            "name": "GitHub",
            "url": "https://github.com/yeray142/hanai",
            "icon": "fa-brands fa-github",
        },
        {
            "name": "PyPI",
            "url": "https://pypi.org/project/hanai/",
            "icon": "fa-brands fa-python",
        },
    ],
    "use_edit_page_button": True,
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version", "theme-version"],
    "pygments_light_style": "friendly",
    "pygments_dark_style": "monokai",
}
html_context = {
    "github_user": "yeray142",
    "github_repo": "hanai",
    "github_version": "master",
    "doc_path": "docs",
    "default_mode": "auto",
}
# The landing page has no left sidebar.
html_sidebars = {"index": [], "tutorials/index": []}

# Copy buttons skip prompts such as ">>> " and "$ ".
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
