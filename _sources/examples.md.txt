# Examples

The scripts live in the repository's
[`examples/`](https://github.com/yeray142/hanai/tree/master/examples) folder.

## Encoder gallery

[`examples/encoder_gallery.ipynb`](https://github.com/yeray142/hanai/blob/master/examples/encoder_gallery.ipynb)
compares every encoder on one 4x4 grey-scale and one 4x4 RGB image: qubits and
two-qubit gates (from {doc}`guide/resources`), and the decoding error exactly and from
100, 1,000 and 10,000 shots, with the decoded images side by side. It runs in about a
minute on a CPU (`pip install "hanai[examples]"`).

## Quanvolutional MNIST classifier

[`examples/quanvolution_mnist.py`](https://github.com/yeray142/hanai/blob/master/examples/quanvolution_mnist.py)
trains a small MNIST classifier with a quanvolutional front end:

```text
28x28 MNIST -> 14x14 (2x2 average pooling)
            -> QuanvolutionalLayer (2x2 kernel, stride 2, 4 qubits)
            -> 4 x 7 x 7 feature maps -> linear classifier
```

Install the `examples` extra (for `torchvision`), then run one of three modes:

```bash
pip install "hanai[examples]"

python examples/quanvolution_mnist.py               # frozen random circuit (Henderson et al.)
python examples/quanvolution_mnist.py --trainable   # train the circuit end to end
python examples/quanvolution_mnist.py --classical   # same linear head on raw 14x14 pixels
```

| Option         | Default  | Meaning                                         |
|----------------|----------|-------------------------------------------------|
| `--data`       | `./data` | where MNIST is downloaded                       |
| `--n-train`    | `1000`   | training images                                 |
| `--n-test`     | `300`    | test images                                     |
| `--epochs`     | `10`     |                                                 |
| `--batch-size` | `32`     |                                                 |
| `--lr`         | `0.01`   | Adam learning rate                              |
| `--n-layers`   | `1`      | variational layers in the quantum kernel        |
| `--trainable`  | off      | train the circuit as well as the head           |
| `--classical`  | off      | classical baseline                              |
| `--seed`       | `0`      |                                                 |

In the frozen mode the quantum features are computed once (63,700 circuit evaluations
for the default subset, in one broadcast call) and only the linear head trains, so a
run takes seconds on a CPU. With the defaults, test accuracy reaches about 0.6 after
three epochs on the 300-image test subset (measured with PennyLane 0.45.1 and PyTorch
2.15 on CPU, seed 0). Always compare against `--classical`: on a subset this small, the
classical head on raw pixels is a strong baseline (Bowles, Ahmed, Schuld, 2024,
arXiv:2403.07059, explain why this comparison matters).

This script is also the release check for v0.0.2: the release workflow installs
`hanai` from TestPyPI and runs it on a small subset.
