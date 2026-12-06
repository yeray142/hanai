---
html_theme.sidebar_secondary.remove: true
---

# Tutorials

Hands-on notebooks that take you from your first encoded image to training quantum
models. Each one runs top to bottom on a laptop CPU in a few minutes at most, and you
can open any of them in Colab or download the notebook from its page.

New to quantum computing? Start with the **Beginner** tutorials in order. Already
comfortable? Filter by topic.

```{tutorial-gallery}
```

## Example scripts

Longer experiments live as plain scripts in the repository's
[`examples/`](https://github.com/yeray142/hanai/tree/master/examples) folder.

**Quanvolutional MNIST classifier.**
[`examples/quanvolution_mnist.py`](https://github.com/yeray142/hanai/blob/master/examples/quanvolution_mnist.py)
trains an MNIST classifier with a {class}`~hanai.layers.QuanvolutionalLayer` front end
(`28x28 -> 14x14 pooled -> 4 x 7 x 7 quantum features -> linear head`). It needs the
`examples` extra for `torchvision`:

```bash
pip install "hanai[examples]"

python examples/quanvolution_mnist.py               # frozen random circuit (Henderson et al.)
python examples/quanvolution_mnist.py --trainable   # train the circuit end to end
python examples/quanvolution_mnist.py --classical   # same linear head on raw 14x14 pixels
```

`--n-train`, `--n-test`, `--epochs`, `--batch-size`, `--lr`, `--n-layers` and `--seed`
control the run (`--help` lists the defaults). In the frozen mode the quantum features
are computed once, so a run takes seconds; with the defaults, test accuracy reaches
about 0.6 after three epochs on the 300-image test subset. Always compare against
`--classical`: on a subset this small the classical head on raw pixels is a strong
baseline (Bowles, Ahmed and Schuld, 2024, arXiv:2403.07059). The release workflow runs
this script against the package installed from TestPyPI.

## Write a tutorial

Have a notebook that would help someone else? {doc}`contributing` explains how to add
it to this gallery: it takes one file and a few lines of metadata.

```{toctree}
:hidden:

contributing
```
