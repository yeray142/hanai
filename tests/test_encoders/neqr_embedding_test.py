import math

import numpy as np
import pandas as pd
import pennylane as qml

import torch
from matplotlib import pyplot as plt

from hanai.encoders.neqr_embedding import neqr_embedding


dataset = pd.read_csv('mnist-resized.csv')
images = dataset.to_numpy()[:, 1:].reshape(42000, 8, 8)
print(f'Shape of images {images.shape}')
pixel_values = images.reshape(42000, 64)
plt.imshow(images[5, :], cmap='gray')
plt.savefig("mnist_image.png")
print(images[5].shape)

# Create test image
test_image = images[5].astype(np.int64)
print(test_image)


# Example usage
image_size = test_image.shape[0]  # 4x4 image
print(image_size)
n = int(math.log2(image_size))
q = 8
total_qubits = 2 * n + q

dev = qml.device('default.qubit', wires=total_qubits, shots=5000)

@qml.qnode(dev)
def circuit(image):
    neqr_embedding(image, wires=list(range(total_qubits)))
    return qml.counts()


print("\nQuantum Circuit:")
fig, ax = qml.draw_mpl(circuit, decimals=3)(test_image)
plt.savefig("neqr_circuit.png")
plt.close()

result = circuit(test_image)
results_python = {
    str(k): int(v) for k, v in result.items()
}
print(results_python)

restored_image = np.random.randint(0, 256, size=(2**n, 2**n))
for value in results_python:
    a = value[:n]
    b = value[:n][::-1]

    intensity = int(value[:-(2 * n)][::-1], 2)
    y_coordinate = int(value[-(2 * n):-n], 2)
    x_coordinate = int(value[-n:], 2)
    restored_image[x_coordinate, y_coordinate] = 255 - intensity if intensity > 0 else 0

print("\nRestored Image:")
print(restored_image.shape, n)
print(restored_image)
plt.imshow(restored_image, cmap='gray')
plt.axis('off')
plt.savefig("restored_image.png")
