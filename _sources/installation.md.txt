# Installation

Hanai needs Python 3.11 or newer. Its core dependencies are `numpy>=2.0`,
`torch>=2.8` and `pennylane>=0.43`.

## From PyPI

Releases from 0.1.0 are on [PyPI](https://pypi.org/project/hanai/):

```bash
pip install hanai
```

## From TestPyPI (pre-releases)

Every tag, including release candidates, is also uploaded to
[TestPyPI](https://test.pypi.org/project/hanai/). TestPyPI does not host Hanai's
dependencies, so point pip at PyPI for those:

```bash
pip install --index-url https://test.pypi.org/simple/ \
            --extra-index-url https://pypi.org/simple/ hanai
```

## From source

```bash
git clone https://github.com/yeray142/hanai.git
cd hanai
pip install .
```

This installs the latest release from `master`. The next version is built on its
`release/vX.Y` branch: when one is open, check it out before installing to get the newest
code.

To get a smaller, CPU-only PyTorch build, install it before Hanai:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Optional extras

| Extra       | Adds                                          | Install with                  |
|-------------|-----------------------------------------------|-------------------------------|
| `lightning` | `pennylane-lightning` (faster C++ simulator)  | `pip install "hanai[lightning]"` |
| `examples`  | `torchvision`, `matplotlib`, for the examples | `pip install "hanai[examples]"`  |
| `test`      | `pytest`, `pytest-cov`, `pennylane-lightning`, `matplotlib` | `pip install "hanai[test]"`      |
| `docs`      | `sphinx`, `pydata-sphinx-theme`, `myst-parser`, `myst-nb` | `pip install "hanai[docs]"`      |
| `dev`       | `test`, `docs`, `lightning`, `build`, `twine` | `pip install -e ".[dev]"`        |

`pennylane-lightning` must have the same minor version as `pennylane` (for example
0.45 with 0.45).

## Development setup

```bash
git clone https://github.com/yeray142/hanai.git
cd hanai
pip install -e ".[dev]"
pytest --cov            # tests with a coverage report (90% minimum)
make -C docs html       # docs in docs/_build/html
```

To contribute a change, see {ref}`branch-names` for how to name your branch and where to
open the pull request.

`requirements.txt` pins a known-good environment (PennyLane 0.45.1, PyTorch 2.15):
`pip install -r requirements.txt -e .`

## Check the install

```python
import hanai
print(hanai.__version__)
```
