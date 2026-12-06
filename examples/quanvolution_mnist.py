"""Small MNIST classifier with a quanvolutional front end.

Pipeline: 28x28 MNIST -> 14x14 (2x2 average pooling) -> QuanvolutionalLayer
(2x2 kernel, stride 2, 4 qubits) -> 4 x 7 x 7 feature maps -> linear classifier.

Each run takes a few seconds on a CPU with the default subset sizes.

    python examples/quanvolution_mnist.py                  # frozen random circuit (Henderson et al.)
    python examples/quanvolution_mnist.py --trainable      # train the circuit end to end
    python examples/quanvolution_mnist.py --classical      # same head on raw 14x14 pixels, for comparison
"""
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision import datasets, transforms

from hanai.layers import QuanvolutionalLayer


def load_mnist(root: str, n_train: int, n_test: int):
    tf = transforms.ToTensor()  # values in [0, 1], as the layer expects
    train = datasets.MNIST(root, train=True, download=True, transform=tf)
    test = datasets.MNIST(root, train=False, download=True, transform=tf)

    def to_tensors(ds, n):
        xs, ys = zip(*(ds[i] for i in range(n)))
        x = F.avg_pool2d(torch.stack(xs), 2)  # (n, 1, 14, 14)
        return x, torch.tensor(ys)

    return to_tensors(train, n_train), to_tensors(test, n_test)


class QuanvNet(nn.Module):
    def __init__(self, trainable: bool, n_layers: int):
        super().__init__()
        self.quanv = QuanvolutionalLayer(kernel_size=2, n_layers=n_layers, trainable=trainable)
        self.head = nn.Linear(self.quanv.out_channels * 7 * 7, 10)

    def forward(self, x):
        return self.head(self.quanv(x).flatten(1))


def train_and_eval(model, train_ds, test_ds, epochs, lr, batch_size):
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    for epoch in range(epochs):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in loader:
            opt.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            total += len(y)
        test_acc = evaluate(model, test_ds)
        print(f"epoch {epoch + 1:2d}  loss {loss_sum / total:.3f}  "
              f"train acc {correct / total:.3f}  test acc {test_acc:.3f}")


@torch.no_grad()
def evaluate(model, ds):
    model.eval()
    x, y = ds.tensors
    return (model(x).argmax(1) == y).float().mean().item()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="./data")
    p.add_argument("--n-train", type=int, default=1000)
    p.add_argument("--n-test", type=int, default=300)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--n-layers", type=int, default=1, help="variational layers in the quantum kernel")
    p.add_argument("--trainable", action="store_true", help="train the quantum circuit too")
    p.add_argument("--classical", action="store_true", help="baseline: linear head on raw pixels")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    (x_tr, y_tr), (x_te, y_te) = load_mnist(args.data, args.n_train, args.n_test)

    if args.classical:
        model = nn.Sequential(nn.Flatten(), nn.Linear(14 * 14, 10))
        train_ds, test_ds = TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te)
    elif args.trainable:
        model = QuanvNet(trainable=True, n_layers=args.n_layers)
        train_ds, test_ds = TensorDataset(x_tr, y_tr), TensorDataset(x_te, y_te)
    else:
        # Frozen circuit: the quantum features never change, so compute them once.
        quanv = QuanvolutionalLayer(kernel_size=2, n_layers=args.n_layers, trainable=False)
        t0 = time.time()
        with torch.no_grad():
            f_tr, f_te = quanv(x_tr), quanv(x_te)
        n_circuits = (len(x_tr) + len(x_te)) * 49
        print(f"quantum features: {n_circuits} circuit evaluations in {time.time() - t0:.1f}s")
        model = nn.Sequential(nn.Flatten(), nn.Linear(quanv.out_channels * 7 * 7, 10))
        train_ds, test_ds = TensorDataset(f_tr, y_tr), TensorDataset(f_te, y_te)

    print(model)
    train_and_eval(model, train_ds, test_ds, args.epochs, args.lr, args.batch_size)


if __name__ == "__main__":
    main()
