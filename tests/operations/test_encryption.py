"""Check address transfers and adjoints against independent NumPy indexing."""

import itertools

import numpy as np
import pennylane as qml
import pytest
import torch

from hanai.operations import scramble, unscramble, geometric_encrypt, geometric_decrypt
from hanai.operations.encryption import _geometry, _permutation
from hanai.resources import circuit_resources


@pytest.mark.parametrize("shape", [(1, 1), (2, 1), (3, 5), (4, 4), (8, 8), (9, 8)])
@pytest.mark.parametrize("seed", [0, 7, 42])
def test_gather_and_inverse(shape, seed):
	rng = np.random.default_rng(seed)
	image = rng.random(shape).astype(np.float32)
	before = image.copy()
	order = rng.permutation(image.size)
	forward = scramble(image, order)
	assert forward.dtype == image.dtype
	np.testing.assert_array_equal(forward, image.ravel()[order].reshape(shape))
	np.testing.assert_array_equal(unscramble(forward, order), before)
	np.testing.assert_array_equal(unscramble(image, order), image.ravel()[np.argsort(order)].reshape(shape))
	np.testing.assert_array_equal(image, before)


def test_all_four_pixel_permutations():
	image = [[0.0, 0.1], [0.2, 0.3]]
	for order in itertools.permutations(range(4)):
		result = scramble(image, order)
		np.testing.assert_array_equal(result.ravel(), np.take(image, order))
		np.testing.assert_array_equal(unscramble(result, order), image)


def test_swap_two_addresses_and_preserve_padding():
	tensor = torch.tensor([[0.5, 0.1]], requires_grad=True)
	np.testing.assert_array_equal(scramble(tensor, [1, 0]), tensor.detach().numpy()[:, ::-1])
	# Path from 0 to 7 touches two intermediate basis states.
	unitary = qml.matrix(_permutation, wire_order=range(3))([0, 1, 2], [7, 1, 2, 3, 4, 5, 6, 0])
	np.testing.assert_allclose(unitary, np.eye(8)[[7, 1, 2, 3, 4, 5, 6, 0]])
	short = qml.matrix(_permutation, wire_order=range(3))([0, 1, 2], [4, 0, 2, 3, 1])
	np.testing.assert_allclose(short, np.eye(8)[[4, 0, 2, 3, 1, 5, 6, 7]])


@pytest.mark.parametrize("order", [[0, 1, 2], [[0, 1], [2, 3]], [1, 2, 0, 0],
								 [0, -1, 2, 3], [0, 1, 2, 4], [0.0, 1.0, 2.0, 3.0]])
def test_require_bijection(order):
	for operation in (scramble, unscramble):
		with pytest.raises(ValueError, match="permutation"):
			operation(np.eye(2), order)


@pytest.mark.parametrize("shape,key", [
	((2, 2), (0, False, 0, 0)),
	((4, 4), (1, True, 2, -1)),
	((4, 4), (2, False, 0, 3)),
	((4, 4), (-1, False, -3, 0)),
	((8, 8), (5, True, 11, -9)),
	((4, 8), (2, True, -2, 5)),
	((8, 2), (0, False, 4, -1)),
	((8, 16), (-2, True, 7, 1)),
])
def test_geometric_matches_rotate_mirror_roll(shape, key):
	image = np.random.default_rng(42).random(shape)
	before = image.copy()
	turns, mirror, rows, cols = key
	expected = np.rot90(image, turns)
	if mirror:
		expected = np.fliplr(expected)
	expected = np.roll(expected, (rows, cols), axis=(0, 1))
	transformed = geometric_encrypt(image, key)
	assert np.array_equal(transformed, expected)
	assert np.array_equal(geometric_decrypt(transformed, key), before)
	assert np.array_equal(image, before)


def test_default_key_and_bool_dtype():
	image = np.eye(4, dtype=bool)
	moved = geometric_encrypt(image)
	assert moved.dtype == bool
	np.testing.assert_array_equal(moved, np.roll(image[:, ::-1], (1, -1), axis=(0, 1)))
	np.testing.assert_array_equal(geometric_decrypt(moved), image)


@pytest.mark.parametrize("shape,key", [
	((4, 3), (0, True, 1, 2)), ((1, 2), (0, False, 0, 0)),
	((4, 2), (1, False, 0, 0)), ((2, 2), (1, 0, 0, 0)),
	((2, 2), (1, True, 0.5, 0)), ((2, 2), (1, True)), ((2, 2), None),
])
def test_invalid_geometry(shape, key):
	for operation in (geometric_encrypt, geometric_decrypt):
		with pytest.raises(ValueError):
			operation(np.ones(shape), key)


@pytest.mark.parametrize("operation,args", [
	(_permutation, ([0, 1, 2], [5, 3, 2, 4, 1, 0, 6, 7])),
	(_geometry, ([0, 1, 2, 3], 2, (1, True, -1, 1))),
])
def test_resources(operation, args):
	raw = circuit_resources(operation, *args, decompose=False)
	basis = circuit_resources(operation, *args)
	assert raw.num_wires == basis.num_wires == len(args[0])
	assert basis.two_qubit_gates > 0
	assert basis.multi_qubit_gates == 0
