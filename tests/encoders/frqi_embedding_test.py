import torch

import numpy as np
import pennylane as qml
import pandas as pd
import matplotlib.pyplot as plt

from hanai.encoders.frqi_embedding import frqi_embedding


def read_image():
	"""Read an image from a file and convert it to grayscale."""
	dataset = pd.read_csv('mnist-resized.csv')
	images = dataset.to_numpy()[:, 1:].reshape(42000, 8, 8)
	pixel_values = images.reshape(42000, 64)
	plt.imshow(images[0, :], cmap='gray')
	plt.savefig("original_image.png")
	normalized_pixels = pixel_values / 255.0
	return torch.tensor(normalized_pixels[0, :])


if __name__ == "__main__":
	# Initialize quantum device with measurement capability
	dev = qml.device('default.qubit', wires=7, shots=100000)

	# Create quantum circuit with measurements
	@qml.qnode(dev)
	def frqi_circuit(image):
		frqi_embedding(image, wires=[0, 1, 2, 3, 4, 5, 6])
		return qml.counts(all_outcomes=True)


	# Create sample image (8x8 pixels)
	image = read_image()

	# Execute circuit
	results = frqi_circuit(image)

	print(format(1, '06b'))
	retrieve_image = np.array([])
	results_python = {
		str(k): int(v) for k, v in results.items()
	}
	print(results_python)
	for i in range(64):
		try:
			s = format(i, '06b')
			new_s = '1' + s
			retrieve_image = np.append(retrieve_image, np.sqrt(results_python[new_s] / 100000))
		except KeyError:
			retrieve_image = np.append(retrieve_image, [0.0])
	retrieve_image *= 8.0*255.0
	retrieve_image = retrieve_image.astype(int)
	retrieve_image = retrieve_image.reshape(8, 8)
	# Plot the retrieved image to see if it is the same as the one encoded
	plt.imshow(retrieve_image, cmap='gray', vmin=0, vmax=255)
	plt.savefig("retrieved_image.png")

	# Print original and recovered images
	print("\nRecovered Image:")
	print(np.array(retrieve_image))

	# Compute MSE between recovered and original images
	mse = np.mean(((retrieve_image / 255.0).flatten() - image.numpy())**2)
	print(f"\nMean Squared Error: {mse}")

	# Print circuit
	print("\nQuantum Circuit:")
	fig, ax = qml.draw_mpl(frqi_circuit, decimals=3)(image)
	fig.savefig("frqi_circuit.png")


