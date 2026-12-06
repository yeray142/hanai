# Adding a tutorial

Every Jupyter notebook in
[`docs/tutorials/`](https://github.com/yeray142/hanai/tree/master/docs/tutorials) is a
tutorial: it gets its own page and a card in the {doc}`gallery <index>`, with no change to
any other file. Adding one takes four steps.

## 1. Write the notebook

Create `docs/tutorials/<short_name>.ipynb`. The file name becomes the page URL, so use
lowercase words joined by underscores (`edge_detection.ipynb`).

- The **first Markdown cell starts with a `# Title`**. That is the page title and the
  card title. Use one `#` heading per notebook and `##` for sections.
- Follow the title with two or three sentences on what the reader will build and what
  they should know first.
- Keep it fast: every tutorial runs in the test suite on a CPU, so aim for under a
  minute and use small images (4x4 to 16x16) and small datasets you can generate in
  the notebook. Do not download data.
- Write Markdown cells in [MyST](https://myst-parser.readthedocs.io/): `$...$` maths,
  and cross-references such as ``{class}`~hanai.encoders.FRQIEncoder` `` or
  ``{doc}`/guide/encoders` `` all work.
- End with a short **Summary** and a pointer to the next tutorial or guide page.

Start the notebook with the install cell that the other tutorials use, tagged
`remove-cell` (it is hidden on the website, and lets the notebook run on Colab):

```python
# On Colab or a fresh environment, install Hanai first (skipped when it is already installed).
import importlib.util

if importlib.util.find_spec("hanai") is None:
    get_ipython().run_line_magic("pip", "install -q 'hanai[examples] @ git+https://github.com/yeray142/hanai'")
```

## 2. Describe the card

Add a `"hanai"` block to the notebook metadata (in Jupyter: *Edit > Edit Notebook
Metadata*; in VS Code, open the `.ipynb` as JSON):

```json
"metadata": {
  "hanai": {
    "description": "One sentence shown on the gallery card.",
    "level": "beginner",
    "tags": ["encoders", "readout"],
    "order": 60,
    "runtime": "1 min"
  }
}
```

| Key           | Meaning                                                                                   |
|---------------|-------------------------------------------------------------------------------------------|
| `description` | One sentence on what the reader will do.                                                  |
| `level`       | `beginner`, `intermediate` or `advanced`; the gallery filters on it.                      |
| `tags`        | Topics; each tag becomes a filter button. Reuse existing tags where you can.               |
| `order`       | Position in the gallery, lowest first. Existing tutorials use multiples of 10.            |
| `runtime`     | Optional: roughly how long the notebook takes to run.                                     |

The card image is the last plot of the code cell tagged `thumbnail` (*View > Cell
Toolbar > Tags* in Jupyter), or the last plot in the notebook if no cell has that tag.
Pick a plot that shows the result at a glance.

## 3. Run it and save the outputs

The website shows the outputs stored in the notebook; it does not run notebooks while it
builds. So run the notebook from top to bottom and save it with its outputs:

```bash
pip install -e ".[dev,examples]"
cd docs
make tutorials        # re-runs every notebook in docs/tutorials/ and saves its outputs
```

or *Restart Kernel and Run All Cells* in Jupyter, then save.

## 4. Check and open a pull request

```bash
pytest tests/docs                            # runs every tutorial's code and checks its metadata
cd docs && make html SPHINXOPTS="-W"         # then open docs/_build/html/tutorials/index.html
```

The test suite runs every tutorial's code cells, so a notebook that stops working after
an API change fails CI and gets fixed with the change.
