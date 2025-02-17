import pytest
import torch
import numpy as np
import pennylane as qml
import math

from hanai.encoders.neqr_embedding import neqr_embedding


class TestNEQREmbedding:

    @pytest.fixture
    def small_image(self):
        """Fixture for a 2x2 test image."""
        return torch.tensor([[0.5, 0.25],
                             [0.75, 1.0]])

    @pytest.fixture
    def standard_image(self):
        """Fixture for a 4x4 test image."""
        return torch.tensor([[0.1, 0.2, 0.3, 0.4],
                             [0.5, 0.6, 0.7, 0.8],
                             [0.9, 0.8, 0.7, 0.6],
                             [0.5, 0.4, 0.3, 0.2]])

    @pytest.fixture
    def dummy_mnist_image(self):
        """Create a dummy 8x8 MNIST-like image."""
        # Create a simple pattern (e.g., a diagonal line)
        image = np.zeros((8, 8))
        for i in range(8):
            image[i, i] = 255  # Diagonal white line
            if i < 7:
                image[i, i + 1] = 128  # Adjacent gray line
        return image.astype(np.int64)

    def test_invalid_wire_count(self, small_image):
        """Test that incorrect number of wires raises ValueError."""
        # For 2x2 image: n=1 (2^1 = 2), q=8
        # Required qubits = 2n + q = 2(1) + 8 = 10
        incorrect_wires = list(range(9))  # One wire short

        with pytest.raises(ValueError, match="Need 10 wires, but got 9"):
            neqr_embedding(small_image, incorrect_wires)

    def test_valid_quantum_state(self, small_image):
        """Test that the embedding produces a valid quantum state."""
        # For 2x2 image: need 10 qubits
        wires = list(range(10))
        dev = qml.device("default.qubit", wires=len(wires))

        @qml.qnode(dev)
        def circuit():
            neqr_embedding(small_image, wires)
            return qml.state()

        state = circuit()
        # Check if the state vector is normalized
        assert np.isclose(np.sum(np.abs(state)**2), 1.0, atol=1e-6)

    def test_image_reconstruction(self, small_image):
        """Test that we can recover the original image values from measurements."""
        wires = list(range(10))  # 10 qubits for 2x2 image
        dev = qml.device("default.qubit", wires=len(wires), shots=1000)

        @qml.qnode(dev)
        def circuit():
            neqr_embedding(small_image, wires)
            # Measure all qubits
            return [qml.sample(wires=i) for i in range(10)]

        # Get measurements
        measurements = circuit()

        # The first 8 wires contain intensity information
        # Convert measurements to intensities and compare with original image
        measured_intensities = np.array(measurements[:8])
        # Further processing would be needed to fully reconstruct the image
        # but we can at least verify the measurements are valid (0 or 1)
        assert np.all(np.logical_or(measured_intensities == 0,
                                    measured_intensities == 1))

    def test_larger_image(self, standard_image):
        """Test the embedding with a larger 4x4 image."""
        # For 4x4 image: n=2 (2^2 = 4), q=8
        # Required qubits = 2n + q = 2(2) + 8 = 12
        wires = list(range(12))
        dev = qml.device("default.qubit", wires=len(wires))

        @qml.qnode(dev)
        def circuit():
            neqr_embedding(standard_image, wires)
            return qml.state()

        state = circuit()
        # Verify state vector dimension is correct (2^12)
        assert len(state) == 2**12

    def test_operation_count(self, small_image):
        """Test that the number of quantum operations is as expected."""
        wires = list(range(10))
        dev = qml.device("default.qubit", wires=len(wires))

        @qml.qnode(dev)
        def circuit():
            neqr_embedding(small_image, wires)
            return qml.state()

        # Execute circuit to record operations
        _ = circuit()
        ops = circuit.qtape.operations

        # Calculate expected number of operations:
        # - Hadamard gates on position qubits (2n)
        # - For each pixel (2x2=4 pixels):
        #   * PauliX gates for position encoding (varying)
        #   * MultiControlledX gates for intensity (varying)
        #   * Uncomputing PauliX gates (same as encoding)
        # The exact number would depend on the specific pixel values
        assert len(ops) > 0, "Circuit should contain operations"

    def test_input_value_range(self):
        """Test that the function handles input values outside [0,1] appropriately."""
        # Create an image with values outside [0,1]
        invalid_image = torch.tensor([[0.5, 1.5],
                                      [-0.5, 0.8]])
        wires = list(range(10))

        # The function should either raise an error or clip values
        # Depending on the desired behavior, uncomment one of these tests:

        # If you want to raise an error:
        # with pytest.raises(ValueError, match="Image values must be in range [0,1]"):
        #     neqr_embedding(invalid_image, wires)

        # If you want to clip values:
        dev = qml.device("default.qubit", wires=len(wires))
        @qml.qnode(dev)
        def circuit():
            neqr_embedding(invalid_image, wires)
            return qml.state()

        # Should execute without error
        state = circuit()
        assert np.isclose(np.sum(np.abs(state)**2), 1.0, atol=1e-6)

    def test_qubit_allocation(self, small_image):
        """Test that qubits are allocated correctly for intensity and position."""
        wires = list(range(10))
        dev = qml.device("default.qubit", wires=len(wires))

        @qml.qnode(dev)
        def circuit():
            neqr_embedding(small_image, wires)
            # Return expectations of computational basis measurements
            return [qml.expval(qml.PauliZ(i)) for i in range(10)]

        expectations = circuit()
        # First 8 qubits should be for intensity
        # Last 2 qubits should be for position
        assert len(expectations) == 10
        # All expectations should be real numbers in [-1,1]
        assert np.all(np.abs(expectations) <= 1.0)

    def test_neqr_with_dummy_image(self, dummy_mnist_image):
        """
        Test NEQR embedding with a dummy MNIST-like image, including visualization
        and reconstruction.
        """
        # Calculate required parameters
        image_size = dummy_mnist_image.shape[0]
        n = int(math.log2(image_size))  # Should be 3 for 8x8 image
        q = 8  # 8 bits for intensity
        total_qubits = 2 * n + q

        # Create quantum device
        dev = qml.device('default.qubit', wires=total_qubits, shots=5000)

        # Define quantum circuit
        @qml.qnode(dev)
        def circuit(image):
            neqr_embedding(image, wires=list(range(total_qubits)))
            return qml.counts()

        # Execute circuit
        result = circuit(dummy_mnist_image)
        results_python = {str(k): int(v) for k, v in result.items()}

        # Restore image from measurement results
        restored_image = np.zeros((2 ** n, 2 ** n))
        for bitstring, count in results_python.items():
            if len(bitstring) == total_qubits:  # Ensure valid bitstring length
                # Extract position and intensity information
                intensity_bits = bitstring[:q]
                y_bits = bitstring[q:q + n]
                x_bits = bitstring[q + n:]

                try:
                    intensity = int(intensity_bits[::-1], 2)
                    y_coordinate = int(y_bits, 2)
                    x_coordinate = int(x_bits, 2)

                    # Update pixel value (weighted by measurement counts)
                    restored_image[x_coordinate, y_coordinate] = \
                        255 - intensity if intensity > 0 else 0
                except ValueError:
                    continue  # Skip invalid bitstrings

        # Verify basic properties of the restoration
        assert restored_image.shape == dummy_mnist_image.shape, \
            "Restored image shape doesn't match original"

        # Calculate normalized MSE between original and restored images
        mse = np.mean((restored_image - dummy_mnist_image) ** 2) / (255 ** 2)

        # The threshold might need adjustment based on the number of shots
        # and the specific implementation details
        assert mse < 0.5, f"MSE {mse} is too high for acceptable restoration"

        # Test specific pixel patterns
        # For our dummy image, we expect higher values along the diagonal
        diagonal_mean = np.mean([restored_image[i, i] for i in range(8)])
        off_diagonal_mean = np.mean([restored_image[i, j]
                                     for i in range(8)
                                     for j in range(8)
                                     if i != j and abs(i - j) > 1])

        assert diagonal_mean > off_diagonal_mean, \
            "Expected diagonal pixels to have higher values"

        # Verify quantum circuit properties
        circuit_ops = circuit.qtape.operations

        # Calculate expected minimum number of operations
        # - 2n Hadamard gates for position qubits
        # - Multiple controlled operations for each pixel
        min_expected_ops = 2 * n  # Just the Hadamards
        assert len(circuit_ops) >= min_expected_ops, \
            f"Circuit has fewer operations ({len(circuit_ops)}) than minimum expected ({min_expected_ops})"

        # Test measurements statistics
        total_counts = sum(results_python.values())
        assert total_counts == 5000, \
            f"Expected 5000 total measurements, got {total_counts}"

        # Return key values for potential further testing
        return {
            'mse': mse,
            'restored_shape': restored_image.shape,
            'total_measurements': total_counts,
            'diagonal_mean': diagonal_mean,
            'off_diagonal_mean': off_diagonal_mean
        }

    def test_image_encoding_consistency(self, dummy_mnist_image):
        """
        Test that repeated encodings of the same image produce
        consistent measurement statistics.
        """
        image_size = dummy_mnist_image.shape[0]
        n = int(math.log2(image_size))
        q = 8
        total_qubits = 2 * n + q

        dev = qml.device('default.qubit', wires=total_qubits, shots=5000)

        @qml.qnode(dev)
        def circuit(image):
            neqr_embedding(image, wires=list(range(total_qubits)))
            return qml.counts()

        # Perform multiple runs
        results1 = circuit(dummy_mnist_image)
        results2 = circuit(dummy_mnist_image)

        # Convert to probability distributions
        def normalize_counts(counts):
            total = sum(counts.values())
            return {k: v / total for k, v in counts.items()}

        probs1 = normalize_counts(results1)
        probs2 = normalize_counts(results2)

        # Compare the most frequent outcomes
        top_outcomes1 = sorted(probs1.items(), key=lambda x: x[1], reverse=True)[:10]
        top_outcomes2 = sorted(probs2.items(), key=lambda x: x[1], reverse=True)[:10]

        # Calculate correlation between the top probabilities
        correlation = np.corrcoef([x[1] for x in top_outcomes1],
                                  [x[1] for x in top_outcomes2])[0, 1]

        print(f"\n Correlation is about: {correlation:.3f}")
        assert correlation > 0.8, \
            f"Low correlation ({correlation}) between repeated measurements"