"""
TDD Tests for Activation Functions - Neural Network from Scratch
Tests written FIRST before implementation (RED phase)
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestReLU:
    """Tests for ReLU activation function."""

    def test_relu_forward_positive(self):
        """Test ReLU returns positive values unchanged."""
        from activations import ReLU

        relu = ReLU()
        x = np.array([[1.0, 2.0, 3.0]])
        output = relu.forward(x)

        np.testing.assert_array_equal(output, x)

    def test_relu_forward_negative(self):
        """Test ReLU zeros out negative values."""
        from activations import ReLU

        relu = ReLU()
        x = np.array([[-1.0, -2.0, -3.0]])
        output = relu.forward(x)

        np.testing.assert_array_equal(output, np.zeros_like(x))

    def test_relu_forward_mixed(self):
        """Test ReLU with mixed positive/negative values."""
        from activations import ReLU

        relu = ReLU()
        x = np.array([[-1.0, 0.0, 1.0, 2.0, -0.5]])
        output = relu.forward(x)

        expected = np.array([[0.0, 0.0, 1.0, 2.0, 0.0]])
        np.testing.assert_array_equal(output, expected)

    def test_relu_backward(self):
        """Test ReLU backward pass (gradient)."""
        from activations import ReLU

        relu = ReLU()
        x = np.array([[-1.0, 0.0, 1.0, 2.0]])
        relu.forward(x)  # Must call forward first to cache input

        grad_output = np.ones_like(x)
        grad_input = relu.backward(grad_output)

        expected = np.array([[0.0, 0.0, 1.0, 1.0]])
        np.testing.assert_array_equal(grad_input, expected)

    def test_relu_batch(self):
        """Test ReLU with batch input."""
        from activations import ReLU

        relu = ReLU()
        x = np.array([
            [-1.0, 2.0],
            [3.0, -4.0],
            [0.0, 1.0]
        ])
        output = relu.forward(x)

        expected = np.array([
            [0.0, 2.0],
            [3.0, 0.0],
            [0.0, 1.0]
        ])
        np.testing.assert_array_equal(output, expected)


class TestLeakyReLU:
    """Tests for Leaky ReLU activation function."""

    def test_leaky_relu_forward_positive(self):
        """Test Leaky ReLU returns positive values unchanged."""
        from activations import LeakyReLU

        lrelu = LeakyReLU(alpha=0.01)
        x = np.array([[1.0, 2.0, 3.0]])
        output = lrelu.forward(x)

        np.testing.assert_array_equal(output, x)

    def test_leaky_relu_forward_negative(self):
        """Test Leaky ReLU scales negative values by alpha."""
        from activations import LeakyReLU

        alpha = 0.01
        lrelu = LeakyReLU(alpha=alpha)
        x = np.array([[-1.0, -2.0, -3.0]])
        output = lrelu.forward(x)

        expected = alpha * x
        np.testing.assert_array_almost_equal(output, expected)

    def test_leaky_relu_backward(self):
        """Test Leaky ReLU backward pass."""
        from activations import LeakyReLU

        alpha = 0.01
        lrelu = LeakyReLU(alpha=alpha)
        x = np.array([[-1.0, 0.0, 1.0, 2.0]])
        lrelu.forward(x)

        grad_output = np.ones_like(x)
        grad_input = lrelu.backward(grad_output)

        expected = np.array([[alpha, alpha, 1.0, 1.0]])
        np.testing.assert_array_almost_equal(grad_input, expected)


class TestSigmoid:
    """Tests for Sigmoid activation function."""

    def test_sigmoid_forward_zero(self):
        """Test Sigmoid(0) = 0.5."""
        from activations import Sigmoid

        sigmoid = Sigmoid()
        x = np.array([[0.0]])
        output = sigmoid.forward(x)

        assert output[0, 0] == pytest.approx(0.5, rel=1e-6)

    def test_sigmoid_forward_large_positive(self):
        """Test Sigmoid approaches 1 for large positive values."""
        from activations import Sigmoid

        sigmoid = Sigmoid()
        x = np.array([[10.0]])
        output = sigmoid.forward(x)

        assert output[0, 0] > 0.999

    def test_sigmoid_forward_large_negative(self):
        """Test Sigmoid approaches 0 for large negative values."""
        from activations import Sigmoid

        sigmoid = Sigmoid()
        x = np.array([[-10.0]])
        output = sigmoid.forward(x)

        assert output[0, 0] < 0.001

    def test_sigmoid_output_range(self):
        """Test Sigmoid output is always in (0, 1)."""
        from activations import Sigmoid

        sigmoid = Sigmoid()
        x = np.random.randn(100, 10)
        output = sigmoid.forward(x)

        assert np.all(output > 0)
        assert np.all(output < 1)

    def test_sigmoid_backward(self):
        """Test Sigmoid backward pass: sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x))."""
        from activations import Sigmoid

        sigmoid = Sigmoid()
        x = np.array([[0.0]])  # sigmoid(0) = 0.5
        output = sigmoid.forward(x)

        grad_output = np.array([[1.0]])
        grad_input = sigmoid.backward(grad_output)

        # sigmoid'(0) = 0.5 * 0.5 = 0.25
        assert grad_input[0, 0] == pytest.approx(0.25, rel=1e-6)

    def test_sigmoid_numerical_stability(self):
        """Test Sigmoid doesn't overflow with extreme values."""
        from activations import Sigmoid

        sigmoid = Sigmoid()
        x = np.array([[1000.0, -1000.0]])
        output = sigmoid.forward(x)

        assert not np.any(np.isnan(output))
        assert not np.any(np.isinf(output))


class TestTanh:
    """Tests for Tanh activation function."""

    def test_tanh_forward_zero(self):
        """Test Tanh(0) = 0."""
        from activations import Tanh

        tanh = Tanh()
        x = np.array([[0.0]])
        output = tanh.forward(x)

        assert output[0, 0] == pytest.approx(0.0, abs=1e-6)

    def test_tanh_output_range(self):
        """Test Tanh output is always in (-1, 1)."""
        from activations import Tanh

        tanh = Tanh()
        x = np.random.randn(100, 10)
        output = tanh.forward(x)

        assert np.all(output > -1)
        assert np.all(output < 1)

    def test_tanh_backward(self):
        """Test Tanh backward pass: tanh'(x) = 1 - tanh(x)^2."""
        from activations import Tanh

        tanh = Tanh()
        x = np.array([[0.0]])  # tanh(0) = 0
        tanh.forward(x)

        grad_output = np.array([[1.0]])
        grad_input = tanh.backward(grad_output)

        # tanh'(0) = 1 - 0^2 = 1
        assert grad_input[0, 0] == pytest.approx(1.0, rel=1e-6)

    def test_tanh_symmetry(self):
        """Test Tanh is an odd function: tanh(-x) = -tanh(x)."""
        from activations import Tanh

        tanh = Tanh()
        x = np.array([[1.5, -1.5]])
        output = tanh.forward(x)

        assert output[0, 0] == pytest.approx(-output[0, 1], rel=1e-6)


class TestSoftmax:
    """Tests for Softmax activation function."""

    def test_softmax_sums_to_one(self):
        """Test Softmax outputs sum to 1."""
        from activations import Softmax

        softmax = Softmax()
        x = np.array([[1.0, 2.0, 3.0]])
        output = softmax.forward(x)

        assert np.sum(output) == pytest.approx(1.0, rel=1e-6)

    def test_softmax_all_positive(self):
        """Test Softmax outputs are all positive."""
        from activations import Softmax

        softmax = Softmax()
        x = np.array([[-1.0, 0.0, 1.0]])
        output = softmax.forward(x)

        assert np.all(output > 0)

    def test_softmax_batch(self):
        """Test Softmax with batch input - each row sums to 1."""
        from activations import Softmax

        softmax = Softmax()
        x = np.array([
            [1.0, 2.0, 3.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 1.0]
        ])
        output = softmax.forward(x)

        # Each row should sum to 1
        row_sums = np.sum(output, axis=1)
        np.testing.assert_array_almost_equal(row_sums, np.ones(3))

    def test_softmax_equal_inputs(self):
        """Test Softmax with equal inputs produces uniform distribution."""
        from activations import Softmax

        softmax = Softmax()
        x = np.array([[1.0, 1.0, 1.0, 1.0]])
        output = softmax.forward(x)

        expected = np.array([[0.25, 0.25, 0.25, 0.25]])
        np.testing.assert_array_almost_equal(output, expected)

    def test_softmax_numerical_stability(self):
        """Test Softmax doesn't overflow with large values."""
        from activations import Softmax

        softmax = Softmax()
        x = np.array([[1000.0, 1001.0, 1002.0]])
        output = softmax.forward(x)

        assert not np.any(np.isnan(output))
        assert not np.any(np.isinf(output))
        assert np.sum(output) == pytest.approx(1.0, rel=1e-6)

    def test_softmax_backward(self):
        """Test Softmax backward pass."""
        from activations import Softmax

        softmax = Softmax()
        x = np.array([[1.0, 2.0, 3.0]])
        softmax.forward(x)

        grad_output = np.array([[1.0, 0.0, 0.0]])
        grad_input = softmax.backward(grad_output)

        # Should have valid gradients
        assert grad_input.shape == x.shape
        assert not np.any(np.isnan(grad_input))


class TestActivationFactory:
    """Tests for activation function factory."""

    def test_get_activation_relu(self):
        """Test getting ReLU by name."""
        from activations import get_activation

        activation = get_activation('relu')
        assert activation is not None

    def test_get_activation_sigmoid(self):
        """Test getting Sigmoid by name."""
        from activations import get_activation

        activation = get_activation('sigmoid')
        assert activation is not None

    def test_get_activation_tanh(self):
        """Test getting Tanh by name."""
        from activations import get_activation

        activation = get_activation('tanh')
        assert activation is not None

    def test_get_activation_softmax(self):
        """Test getting Softmax by name."""
        from activations import get_activation

        activation = get_activation('softmax')
        assert activation is not None

    def test_get_activation_case_insensitive(self):
        """Test activation names are case insensitive."""
        from activations import get_activation

        relu1 = get_activation('relu')
        relu2 = get_activation('ReLU')
        relu3 = get_activation('RELU')

        assert type(relu1) == type(relu2) == type(relu3)

    def test_get_available_activations(self):
        """Test getting list of available activations."""
        from activations import get_available_activations

        activations = get_available_activations()

        assert 'relu' in activations
        assert 'sigmoid' in activations
        assert 'tanh' in activations
        assert 'softmax' in activations
