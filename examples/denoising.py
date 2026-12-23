"""Reproduce the experiments of Lü and Wu with Hanai and the benchmarks extra.

Run with an output directory, e.g. python examples/denoising.py results.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg
from skimage import data, restoration
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from hanai.encoders import NEQREncoder
from hanai.operations import quantum_median3
from hanai.resources import encoder_resources, median_resources, solver_costs


def encoding():
    image = np.random.default_rng(2024).integers(256, size=(4, 4)) / 255
    for bits in (4, 8):
        encoder = NEQREncoder(bits)
        wires = range(encoder.num_wires(image.shape))

        @qml.qnode(qml.device("default.qubit", wires=wires, seed=2024))
        def circuit(sample=False):
            encoder(image, wires)
            return qml.sample(wires=wires) if sample else qml.state()

        fidelity = abs(np.vdot(encoder.target_state(image), circuit())) ** 2
        shots = qml.set_shots(circuit, shots=8192)(True)
        address = shots[:, bits:] @ (2 ** np.arange(3, -1, -1))
        values = shots[:, :bits] @ (2 ** np.arange(bits - 1, -1, -1))
        exact = len(np.unique(address)) == image.size and np.array_equal(
            values, np.rint(image.ravel()[address] * (2**bits - 1)))
        print(bits, fidelity, exact, encoder_resources(encoder, image, decompose=False))
    print(median_resources(image))


def linear_system(n, weight):
    """Five-point Dirichlet stencil with analytic extreme eigenvalues."""
    line = sparse.diags([-1, 2, -1], [-1, 0, 1], shape=(n, n), dtype=float)
    matrix = sparse.eye(n*n) + weight * sparse.kronsum(line, line)
    radius = 4 * np.cos(np.pi / (n + 1))
    kappa = (1 + weight * (4 + radius)) / (1 + weight * (4 - radius))
    rhs = np.random.default_rng(2024).random(n*n)
    iterations = 0

    def count(_):
        nonlocal iterations
        iterations += 1

    solution, info = cg(matrix, rhs, rtol=1e-10, callback=count)
    if info:
        raise RuntimeError(f"CG failed with status {info}")
    return kappa, iterations, np.linalg.norm(matrix @ solution - rhs) / np.linalg.norm(rhs)


def filters(noisy, sigma):
    yield "Noisy", noisy
    yield "Mean 3x3", ndimage.uniform_filter(noisy, 3)
    yield "Gaussian", ndimage.gaussian_filter(noisy, 1)
    for size in (3, 5):
        yield f"Median {size}x{size}", ndimage.median_filter(noisy, size)
    yield "BayesShrink", restoration.denoise_wavelet(
        noisy, sigma=sigma, wavelet="haar", wavelet_levels=3, method="BayesShrink", mode="soft")
    yield "Non-local means", restoration.denoise_nl_means(
        noisy, h=0.8*sigma, sigma=sigma, patch_size=5, patch_distance=5)
    yield "Total variation", restoration.denoise_tv_chambolle(noisy, weight=0.08)


def baselines(output):
    # The packaged camera is 512 square. Centre crop without interpolation.
    camera = data.camera()
    y, x = (np.array(camera.shape) - 256) // 2
    clean = camera[y:y+256, x:x+256] / 255
    rng = np.random.default_rng(2024)
    fig, grid = plt.subplots(3, 3, figsize=(9, 9), layout="constrained")
    scores = {}
    with (output / "baseline_stats.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sigma", "trial", "method", "psnr_db", "ssim", "gain_db"])
        for sigma in (0.05, 0.1, 0.2):
            for trial in range(3):
                noisy = np.clip(clean + rng.normal(0, sigma, clean.shape), 0, 1)
                initial = peak_signal_noise_ratio(clean, noisy, data_range=1)
                for i, (name, image) in enumerate(filters(noisy, sigma), 1):
                    image = np.clip(image, 0, 1)
                    psnr = peak_signal_noise_ratio(clean, image, data_range=1)
                    ssim = structural_similarity(clean, image, data_range=1)
                    writer.writerow([sigma, trial, name, psnr, ssim, psnr - initial])
                    scores.setdefault((name, sigma), []).append((psnr, ssim, psnr - initial))
                    if sigma == 0.1 and trial == 0:
                        grid.flat[i].imshow(image, cmap="gray", vmin=0, vmax=1)
                        grid.flat[i].set_title(f"{name} · {psnr:.2f} dB")
    grid.flat[0].imshow(clean, cmap="gray", vmin=0, vmax=1)
    grid.flat[0].set_title("Original")
    for ax in grid.flat:
        ax.axis("off")
    fig.savefig(output / "comparison.png")
    plt.close(fig)
    fig, ax = plt.subplots(layout="constrained")
    for name in dict.fromkeys(key[0] for key in scores):
        levels = [0.05, 0.1, 0.2]
        runs = np.array([scores[name, s] for s in levels])
        print(name, "PSNR, SSIM, gain at sigma=0.1", runs[1].mean(0), "+/-", runs[1].std(0))
        ax.errorbar(levels, runs.mean(1)[:, 0], yerr=runs.std(1)[:, 0], label=name, marker="o")
    ax.set(xlabel="Noise standard deviation", ylabel="PSNR (dB)")
    ax.legend(ncol=2)
    fig.savefig(output / "psnr.png")
    plt.close(fig)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    encoding()
    fig, _ = qml.draw_mpl(quantum_median3, wire_order=range(10))(
        [0, 1], [2, 3], [4, 5], [6, 7, 8, 9])
    fig.savefig(output / "median.png", bbox_inches="tight")
    plt.close(fig)
    for n, weight in [(8, 0.1), (16, 0.1), (16, 0.5), (32, 0.5), (32, 2)]:
        print(n, weight, "condition, iterations, residual", *linear_system(n, weight))
    for power in (8, 12, 14, 16, 20, 24, 28):
        print(2**power, solver_costs(2**power))
    for model in ("hhl_without_sparsity", "hhl_improved", "hhl_original"):
        for power in range(1, 30):
            costs = solver_costs(2**power)
            if costs["cg"] > costs[model]:
                print(model, "first power-of-two crossing (algorithm only)", 2**power)
                break
    baselines(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
