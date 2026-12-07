"""Tutorial gallery for the Hanai docs.

Every ``*.ipynb`` file in ``docs/tutorials/`` is a tutorial. Its first Markdown
heading is the title, and an optional ``"hanai"`` block in the notebook metadata
describes the gallery card::

    "metadata": {
      "hanai": {
        "description": "One sentence shown on the card.",
        "level": "beginner",            # beginner | intermediate | advanced
        "tags": ["encoders", "readout"],
        "order": 10,                     # position in the gallery (lower first)
        "runtime": "1 min"               # optional: how long the notebook takes to run
      }
    }

The card image is the last PNG output of the code cell tagged ``thumbnail``, or the
last PNG output of the notebook when no cell carries that tag.

This extension

* writes the thumbnails to ``_static/gallery/`` (generated, not committed),
* adds the ``tutorial-gallery`` directive, which renders the filterable card grid
  and a hidden toctree of all tutorials in gallery order,
* adds a row of buttons (level, run time, Colab, download, GitHub) under the title
  of every tutorial page, and
* copies each notebook next to its page, so "Download" serves the ``.ipynb`` itself.
"""

from __future__ import annotations

import base64
import html
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from docutils import nodes
from sphinx import addnodes
from sphinx.application import Sphinx
from sphinx.util import logging
from sphinx.util.docutils import SphinxDirective

logger = logging.getLogger(__name__)

TUTORIALS_DIR = "tutorials"
THUMBS_DIR = Path("_static") / "gallery"
LEVELS = ("beginner", "intermediate", "advanced")
GITHUB = "https://github.com/yeray142/hanai/blob/master/docs"
COLAB = "https://colab.research.google.com/github/yeray142/hanai/blob/master/docs"


@dataclass
class Tutorial:
    docname: str
    path: Path
    title: str
    description: str = ""
    level: str = "beginner"
    tags: list[str] = field(default_factory=list)
    order: int = 1000
    runtime: str = ""
    thumbnail: str | None = None  # file name inside THUMBS_DIR
    wide: bool = False  # thumbnail much wider than the card: crop it to fill

    @property
    def stem(self) -> str:
        return self.path.stem


def _title(cells: list[dict]) -> str | None:
    for cell in cells:
        if cell["cell_type"] != "markdown":
            continue
        for line in "".join(cell["source"]).splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return None


def _thumbnail_png(cells: list[dict]) -> str | None:
    """Base64 PNG of the tagged ``thumbnail`` cell, else the notebook's last PNG."""

    def last_png(cell):
        pngs = [o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]
        return pngs[-1] if pngs else None

    code = [c for c in cells if c["cell_type"] == "code"]
    for cell in code:
        if "thumbnail" in cell.get("metadata", {}).get("tags", []):
            return last_png(cell)
    for cell in reversed(code):
        png = last_png(cell)
        if png:
            return png
    return None


def collect_tutorials(srcdir: Path) -> list[Tutorial]:
    """Read every tutorial notebook's title and gallery metadata, in gallery order."""
    tutorials = []
    for path in sorted((srcdir / TUTORIALS_DIR).glob("*.ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        meta = nb.get("metadata", {}).get("hanai", {})
        title = _title(nb["cells"])
        if title is None:
            logger.warning("tutorial %s has no '# Title' heading", path.name, location=str(path))
            title = path.stem.replace("_", " ").capitalize()
        level = meta.get("level", "beginner").lower()
        if level not in LEVELS:
            logger.warning("tutorial %s: level must be one of %s, got %r", path.name, LEVELS, level)
            level = "beginner"
        tut = Tutorial(
            docname=f"{TUTORIALS_DIR}/{path.stem}",
            path=path,
            title=title,
            description=meta.get("description", ""),
            level=level,
            tags=list(meta.get("tags", [])),
            order=int(meta.get("order", 1000)),
            runtime=meta.get("runtime", ""),
        )
        png = _thumbnail_png(nb["cells"])
        if png:
            out = srcdir / THUMBS_DIR / f"{path.stem}.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(png if isinstance(png, str) else "".join(png))
            if not out.is_file() or out.read_bytes() != data:
                out.write_bytes(data)
            tut.thumbnail = out.name
            width, height = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
            tut.wide = height > 0 and width / height > 2.2
        tutorials.append(tut)
    tutorials.sort(key=lambda t: (t.order, t.title))
    return tutorials


# ---------------------------------------------------------------- directive


def _card(tut: Tutorial, href: str, static: str) -> str:
    esc = html.escape
    tags = " ".join(tut.tags)
    if tut.thumbnail:
        cls = ' class="is-wide"' if tut.wide else ""
        image = f'<img{cls} src="{static}/gallery/{esc(tut.thumbnail)}" alt="" loading="lazy">'
    else:
        image = f'<img class="hn-tut-card__placeholder" src="{static}/logo-mark.svg" alt="">'
    chips = "".join(f'<span class="hn-chip">{esc(t)}</span>' for t in tut.tags)
    runtime = f'<span class="hn-tut-card__runtime">{esc(tut.runtime)}</span>' if tut.runtime else ""
    return (
        f'<a class="hn-tut-card" href="{esc(href)}" data-level="{tut.level}" data-tags="{esc(tags)}">'
        f'<div class="hn-tut-card__thumb">{image}</div>'
        f'<div class="hn-tut-card__body">'
        f'<div class="hn-tut-card__meta"><span class="hn-level hn-level--{tut.level}">{tut.level.capitalize()}</span>{runtime}</div>'
        f'<h3 class="hn-tut-card__title">{esc(tut.title)}</h3>'
        f'<p class="hn-tut-card__text">{esc(tut.description)}</p>'
        f'<div class="hn-tut-card__tags">{chips}</div>'
        f"</div></a>"
    )


class TutorialGallery(SphinxDirective):
    """Render the tutorial cards with level and topic filters, plus a hidden toctree."""

    has_content = False

    def run(self):
        env = self.env
        tutorials = env.app.hanai_tutorials
        docname = env.docname
        static = "../" * docname.count("/") + "_static"
        builder = env.app.builder

        tags = sorted({t for tut in tutorials for t in tut.tags})
        levels = ['<button class="hn-filter is-active" data-filter="all">All</button>']
        levels += [
            f'<button class="hn-filter" data-filter="level:{lv}">{lv.capitalize()}</button>'
            for lv in LEVELS
            if any(t.level == lv for t in tutorials)
        ]
        topics = [
            f'<button class="hn-filter" data-filter="tag:{html.escape(tag)}">{html.escape(tag)}</button>'
            for tag in tags
        ]
        filters = [
            f'<div class="hn-filters__row"><span class="hn-filters__label">Level</span>{"".join(levels)}</div>',
            f'<div class="hn-filters__row"><span class="hn-filters__label">Topic</span>{"".join(topics)}</div>',
        ]
        cards = []
        for tut in tutorials:
            try:
                href = builder.get_relative_uri(docname, tut.docname)
            except Exception:  # non-HTML builders
                href = tut.stem + ".html"
            cards.append(_card(tut, href, static))
        markup = (
            '<div class="hn-gallery">'
            f'<div class="hn-filters" role="toolbar" aria-label="Filter tutorials">{"".join(filters)}</div>'
            f'<div class="hn-tut-grid">{"".join(cards)}</div>'
            '<p class="hn-gallery__empty" hidden>No tutorial matches this filter yet.</p>'
            "</div>"
        )
        raw = nodes.raw("", markup, format="html")

        toctree = addnodes.toctree()
        toctree["parent"] = docname
        toctree["entries"] = [(None, t.docname) for t in tutorials]
        toctree["includefiles"] = [t.docname for t in tutorials]
        toctree["maxdepth"] = 1
        toctree["caption"] = None
        toctree["glob"] = False
        toctree["hidden"] = True
        toctree["includehidden"] = False
        toctree["numbered"] = 0
        toctree["titlesonly"] = False
        wrapper = nodes.compound(classes=["toctree-wrapper"])
        wrapper.append(toctree)
        for tut in tutorials:
            env.note_dependency(str(tut.path))
        return [raw, wrapper]


# ---------------------------------------------------------- page header


def _header(tut: Tutorial) -> str:
    rel = f"{TUTORIALS_DIR}/{tut.path.name}"
    runtime = (
        f'<span class="hn-tut-header__item"><i class="fa-regular fa-clock"></i> {html.escape(tut.runtime)}</span>'
        if tut.runtime
        else ""
    )
    return (
        '\n\n<div class="hn-tut-header">'
        f'<span class="hn-level hn-level--{tut.level}">{tut.level.capitalize()}</span>'
        f"{runtime}"
        '<span class="hn-tut-header__spacer"></span>'
        f'<a class="hn-tut-btn" href="{COLAB}/{rel}" target="_blank" rel="noopener">'
        '<i class="fa-solid fa-rocket"></i> Run in Colab</a>'
        f'<a class="hn-tut-btn" href="{tut.path.name}" download>'
        '<i class="fa-solid fa-download"></i> Download notebook</a>'
        f'<a class="hn-tut-btn" href="{GITHUB}/{rel}" target="_blank" rel="noopener">'
        '<i class="fa-brands fa-github"></i> View on GitHub</a>'
        "</div>\n\n"
    )


def add_header(app: Sphinx, docname: str, source: list[str]) -> None:
    """Insert the tutorial button row right under the notebook's title."""
    tut = next((t for t in app.hanai_tutorials if t.docname == docname), None)
    if tut is None:
        return
    nb = json.loads(source[0])
    for cell in nb["cells"]:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        lines = text.splitlines(keepends=True)
        for i, line in enumerate(lines):
            if line.startswith("# "):
                lines.insert(i + 1, _header(tut))
                cell["source"] = "".join(lines)
                source[0] = json.dumps(nb)
                return
        break


def collect(app: Sphinx) -> None:
    app.hanai_tutorials = collect_tutorials(Path(app.srcdir))


def copy_notebooks(app: Sphinx, exception) -> None:
    if exception or app.builder.format != "html":
        return
    out = Path(app.outdir) / TUTORIALS_DIR
    out.mkdir(parents=True, exist_ok=True)
    for tut in app.hanai_tutorials:
        shutil.copyfile(tut.path, out / tut.path.name)


def setup(app: Sphinx):
    app.connect("builder-inited", collect)
    app.connect("source-read", add_header)
    app.connect("build-finished", copy_notebooks)
    app.add_directive("tutorial-gallery", TutorialGallery)
    app.add_js_file("gallery.js")
    return {"version": "1.0", "parallel_read_safe": True, "parallel_write_safe": True}
