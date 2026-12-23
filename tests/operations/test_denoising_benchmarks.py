"""Companion experiment checks for installations with the benchmarks extra."""

import csv
import runpy
from pathlib import Path

import numpy as np
import pytest


def test_benchmarks(tmp_path):
	pytest.importorskip("skimage")
	pytest.importorskip("pywt")
	script = Path(__file__).resolve().parents[2] / "examples" / "denoising.py"
	experiment = runpy.run_path(str(script))
	kappa, iterations, residual = experiment["linear_system"](8, 0.1)
	assert kappa == pytest.approx(1.73, abs=0.005)
	assert iterations > 0 and residual <= 1e-10
	experiment["baselines"](tmp_path)
	with (tmp_path / "baseline_stats.csv").open() as file:
		rows = list(csv.DictReader(file))
	assert len(rows) == 3 * 3 * 8
	for row in rows:
		assert np.isfinite(float(row["psnr_db"]))
		assert -1 <= float(row["ssim"]) <= 1
		if row["method"] == "Noisy":
			assert float(row["gain_db"]) == 0
